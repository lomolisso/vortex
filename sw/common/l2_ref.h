// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

// Golden model of one L2 slice's memory: what every request packet reads,
// writes and returns once the order of the requests is known. It has no
// notion of time, ways or misses. The benches of the RTL slice and of the SimX
// slice both run against it.

#include <VX_types.h>
#include <amo_ref.h>
#include <packet_ref.h>

#include <cassert>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>

namespace l2_ref {

using packet_ref::ByteMask;
using packet_ref::Line;
using packet_ref::ReqHdr;

constexpr uint32_t LINE   = packet_ref::LINE_SIZE;
constexpr uint32_t SECTOR = packet_ref::SECTOR_SIZE;

// VX_gpu_pkg::amo_op_e below the float forms, which amo_ref.h lists.
enum IntOp : uint32_t {
  OP_LR = 0, OP_SC = 1, OP_ADD = 2, OP_SWAP = 3, OP_XOR = 4, OP_OR = 5, OP_AND = 6, OP_MIN = 7, OP_MAX = 8
};

// As VX_noc_pkg::noc_is_io, on the first sector asked for.
inline bool is_io(uint64_t line, uint32_t smask) {
  uint64_t addr = line * LINE + packet_ref::kth_sector(smask, 0) * SECTOR;
  return addr >= VX_MEM_IO_BASE_ADDR && addr < VX_MEM_IO_END_ADDR;
}

inline bool in_sectors(uint32_t byte, uint32_t smask) {
  return (smask >> (byte / SECTOR)) & 1;
}

// Every line has its own contents before anybody writes it.
inline Line initial(uint64_t line) {
  Line out;
  uint64_t x = line * 0x9e3779b97f4a7c15ull + 0x1234567;
  for (uint32_t b = 0; b < LINE; b += 8) {
    x ^= x >> 29;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 32;
    std::memcpy(&out[b], &x, 8);
  }
  return out;
}

class Memory {
public:
  Line& at(uint64_t line) {
    auto it = lines_.find(line);
    if (it == lines_.end())
      it = lines_.emplace(line, initial(line)).first;
    return it->second;
  }

  const Line* find(uint64_t line) const {
    auto it = lines_.find(line);
    return it == lines_.end() ? nullptr : &it->second;
  }

  template <typename F>
  void each(F f) const {
    for (auto& l : lines_)
      f(l.first, l.second);
  }

private:
  std::unordered_map<uint64_t, Line> lines_;
};

// What an atomic stores over `old`, right-aligned at the element's size.
inline uint64_t atomic(uint32_t aop, uint32_t bytes, bool is_unsigned, uint64_t old, uint64_t rhs, uint64_t cmp) {
  using namespace vortex;
  uint32_t width = packet_ref::clog2(bytes);
  uint64_t mask = amo_ref::width_mask(width);
  old &= mask;
  rhs &= mask;
  uint32_t sh = 64 - 8 * bytes;
  int64_t so = int64_t(old << sh) >> sh, sr = int64_t(rhs << sh) >> sh;
  switch (aop) {
  case OP_LR:   return old;
  case OP_SC:
  case OP_SWAP: return rhs;
  case OP_ADD:  return (old + rhs) & mask;
  case OP_XOR:  return old ^ rhs;
  case OP_OR:   return old | rhs;
  case OP_AND:  return old & rhs;
  case OP_MIN:  return (is_unsigned ? old < rhs : so < sr) ? old : rhs;
  case OP_MAX:  return (is_unsigned ? old > rhs : so > sr) ? old : rhs;
  case amo_ref::OP_CAS: return amo_ref::cas(width, old, cmp, rhs);
  default:
    assert(amo_ref::legal(aop, width));
    return amo_ref::apply(aop, width, old, rhs, amo_ref::SITE_LLC);
  }
}

// One request, as its packet carries it.
struct Access {
  ReqHdr   hdr;
  ByteMask mask;   // bytes written, or bytes of the atomic's elements
  Line     data{};

  bool is_atomic() const { return hdr.op == packet_ref::AT || hdr.op == packet_ref::AT_RET; }
  uint64_t hart() const {
    uint64_t sm = (uint64_t(hdr.rqst.part) << 16) | hdr.rqst.index;
    return (sm << 11) | (hdr.aux.warp << 5) | hdr.aux.thread;
  }
};

class Golden {
public:
  Memory mem;

  // Runs the part of `a` that lies in `smask` and gives back what these
  // sectors held, or an atomic's return values at their elements. A failed
  // store-conditional is the slice's decision: RISC-V lets one fail for no
  // reason. One that succeeds without a reservation clears `legal`.
  Line run(const Access& a, uint32_t smask, bool sc_fail, bool& legal) {
    Line& line = mem.at(a.hdr.addr);
    Line out = line;
    legal = true;
    if (a.hdr.op == packet_ref::WR) {
      for (uint32_t b = 0; b < LINE; ++b) {
        if (a.mask[b] && in_sectors(b, smask))
          line[b] = a.data[b];
      }
      holders_.erase(a.hdr.addr);
    } else if (a.is_atomic()) {
      this->run_atomic(a, smask, sc_fail, legal, line, out);
    }
    return out;
  }

private:
  void run_atomic(const Access& a, uint32_t smask, bool sc_fail, bool& legal, Line& line, Line& out) {
    const auto& x = a.hdr.aux;
    uint32_t bytes = 2u << x.esize;
    bool store = (x.aop != OP_LR);
    if (x.aop == OP_LR) {
      holders_[a.hdr.addr].insert(a.hart());
    } else if (x.aop == OP_SC) {
      auto h = holders_.find(a.hdr.addr);
      legal = sc_fail || (h != holders_.end() && h->second.count(a.hart()));
      if (sc_fail) {
        store = false;
        if (h != holders_.end())
          h->second.erase(a.hart());
      }
    }
    for (uint32_t b = 0; b < LINE; b += bytes) {
      if (!a.mask[b] || !in_sectors(b, smask))
        continue;
      uint64_t old = 0, rhs = 0, cmp = 0;
      std::memcpy(&old, &line[b], bytes);
      std::memcpy(&rhs, &a.data[b], bytes);
      std::memcpy(&cmp, &a.data[b ^ (SECTOR / 2)], bytes);
      uint64_t now = atomic(x.aop, bytes, x.ekind == packet_ref::ELEM_UNSIGNED, old, rhs, cmp);
      uint64_t ret = (x.aop == OP_SC) ? uint64_t(sc_fail) : old;
      if (store)
        std::memcpy(&line[b], &now, bytes);
      std::memcpy(&out[b], &ret, bytes);
    }
    // Any store to a line ends its reservations, the holder's own one too.
    if (store)
      holders_.erase(a.hdr.addr);
  }

  // Everyone who may hold a line's reservation: a slice keeps one holder and
  // may refuse a load-reserved while another has it.
  std::unordered_map<uint64_t, std::set<uint64_t>> holders_;
};

} // namespace l2_ref
