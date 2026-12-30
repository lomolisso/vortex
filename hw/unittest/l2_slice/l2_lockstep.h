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

// What a bench of the RTL slice beside SimX's needs: the ports, the counters
// by name and the comparison of two sets of outputs.

#include <verilated.h>
#include "vl_simulator.h"

#include <l2_bench.h>

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace l2_bench {

constexpr uint32_t REQ_WORDS = 5;
constexpr uint32_t RSP_WORDS = 5;

///////////////////////////////////////////////////////////////////////////////
// Ports

template <typename T, std::enable_if_t<std::is_integral<T>::value, int> = 0>
uint64_t get(const T& sig, uint32_t lo, uint32_t n) {
  return (uint64_t(sig) >> lo) & (n < 64 ? (uint64_t(1) << n) - 1 : ~uint64_t(0));
}

template <std::size_t N>
uint64_t get(const VlWide<N>& sig, uint32_t lo, uint32_t n) {
  uint64_t v = 0;
  for (uint32_t i = 0; i < n; ++i)
    v |= uint64_t((sig[(lo + i) / 32] >> ((lo + i) % 32)) & 1) << i;
  return v;
}

template <std::size_t N>
void put_bits(VlWide<N>& sig, uint32_t word, const Bits& bits) {
  for (uint32_t i = 0; i < bits.size(); ++i)
    sig[word + i] = bits[i];
}

inline void put_word(QData& sig, uint32_t, uint64_t v) { sig = v; }

template <std::size_t N>
void put_word(VlWide<N>& sig, uint32_t i, uint64_t v) {
  sig[2 * i]     = uint32_t(v);
  sig[2 * i + 1] = uint32_t(v >> 32);
}

template <std::size_t N>
void put_bytes(VlWide<N>& sig, uint32_t word, const uint8_t* bytes, uint32_t n) {
  std::memcpy(&sig[word], bytes, n);
}

template <std::size_t N>
void get_bytes(const VlWide<N>& sig, uint32_t word, uint8_t* bytes, uint32_t n) {
  std::memcpy(bytes, &sig[word], n);
}

template <std::size_t N>
Bits get_bits(const VlWide<N>& sig, uint32_t word, uint32_t n) {
  return Bits(&sig[word], &sig[word] + n);
}

///////////////////////////////////////////////////////////////////////////////

// A slice in RTL behind ports named and packed as in VX_l2_slice_top. With
// LINKED the top drives the inputs from other partitions itself, and only the
// crossbar's side and the memory's are driven here.
template <typename Top, bool LINKED = false>
class RtlSlice {
public:
  RtlSlice(const Shape& shape, const Node& self) : t_(sim_.operator->()), shape_(shape) {
    t_->self_part  = self.part;
    t_->self_index = self.index;
  }

  uint32_t info(uint32_t i) {
    t_->eval();
    return t_->info[i];
  }

  void reset() {
    this->drive(In{});
    ticks_ = sim_.reset(ticks_);
  }

  Out eval(const In& in) {
    this->drive(in);
    t_->eval();
    return this->read();
  }

  Out read() const {
    Out o;
    for (uint32_t i = 0; i < SIDES; ++i) {
      o.req_ready[i] = (t_->req_ready >> i) & 1;
      o.rsp_valid[i] = (t_->rsp_valid >> i) & 1;
      if (!o.rsp_valid[i])
        continue;
      auto& f = o.rsp[i];
      f.head  = (t_->rsp_head >> i) & 1;
      f.tail  = (t_->rsp_tail >> i) & 1;
      f.hdr   = unpack<RspHdr>(shape_, get_bits(t_->rsp_hdr, i * RSP_WORDS, RSP_WORDS));
      f.trace = get(t_->rsp_trace, i * 64, 64);
      get_bytes(t_->rsp_data, i * LINE_SIZE / 4, f.data.data(), LINE_SIZE);
    }
    o.fwd_valid = t_->fwd_valid;
    if (o.fwd_valid) {
      o.fwd.head  = t_->fwd_head;
      o.fwd.tail  = t_->fwd_tail;
      o.fwd.hdr   = unpack<ReqHdr>(shape_, get_bits(t_->fwd_hdr, 0, REQ_WORDS));
      o.fwd.trace = t_->fwd_trace;
      get_bytes(t_->fwd_data, 0, o.fwd.data.data(), SECTOR_SIZE);
    }
    o.lrsp_ready = t_->lrsp_ready;
    o.mem_req_valid = t_->mem_req_valid;
    if (o.mem_req_valid) {
      o.mem_req.head  = t_->mem_req_head;
      o.mem_req.tail  = t_->mem_req_tail;
      o.mem_req.hdr   = unpack<ReqHdr>(shape_, get_bits(t_->mem_req_hdr, 0, REQ_WORDS));
      o.mem_req.trace = t_->mem_req_trace;
      get_bytes(t_->mem_req_data, 0, o.mem_req.data.data(), LINE_SIZE);
      for (uint32_t b = 0; b < LINE_SIZE; ++b)
        o.mem_req.bytes[b] = get(t_->mem_req_bytes, b, 1);
    }
    o.mem_rsp_ready = t_->mem_rsp_ready;
    for (uint32_t l = 0; l < VX_CFG_L2_SLICE_LANES; ++l) {
      auto& c = o.commit[l];
      c.valid = get(t_->commit_valid, l, 1);
      if (!c.valid)
        continue;
      c.trace   = get(t_->commit_trace, l * 64, 64);
      c.smask   = get(t_->commit_smask, l * 8, 8);
      c.sc_fail = get(t_->commit_fail, l, 1);
    }
    return o;
  }

  void tick() { ticks_ = sim_.step(ticks_, 2); }

  uint64_t counter(uint32_t i) const { return get(t_->perf, i * 64, 64); }

  void drive(const In& in) {
    constexpr uint32_t DRIVEN = LINKED ? 1u : uint32_t(SIDES);
    uint32_t valid = 0, head = 0, tail = 0, ready = 0;
    for (uint32_t i = 0; i < DRIVEN; ++i) {
      valid |= in.req_valid[i] << i;
      head  |= in.req[i].head << i;
      tail  |= in.req[i].tail << i;
      ready |= in.rsp_ready[i] << i;
      put_bits(t_->req_hdr, i * REQ_WORDS, pack(shape_, in.req[i].hdr));
      put_bytes(t_->req_data, i * SECTOR_SIZE / 4, in.req[i].data.data(), SECTOR_SIZE);
      put_word(t_->req_trace, i, in.req[i].trace);
    }
    t_->req_valid = valid;
    t_->req_head  = head;
    t_->req_tail  = tail;
    t_->rsp_ready = ready;
    if constexpr (!LINKED) {
      t_->fwd_ready  = in.fwd_ready;
      t_->lrsp_valid = in.lrsp_valid;
      t_->lrsp_head  = in.lrsp.head;
      t_->lrsp_tail  = in.lrsp.tail;
      t_->lrsp_trace = in.lrsp.trace;
      put_bits(t_->lrsp_hdr, 0, pack(shape_, in.lrsp.hdr));
      put_bytes(t_->lrsp_data, 0, in.lrsp.data.data(), LINE_SIZE);
    }
    t_->mem_req_ready = in.mem_req_ready;
    t_->mem_rsp_valid = in.mem_rsp_valid;
    put_bits(t_->mem_rsp_hdr, 0, pack(shape_, in.mem_rsp.hdr));
    put_bytes(t_->mem_rsp_data, 0, in.mem_rsp.data.data(), LINE_SIZE);
  }

protected:
  vl_simulator<Top> sim_;
  Top*     t_;
  Shape    shape_;
  uint64_t ticks_ = 0;
};

///////////////////////////////////////////////////////////////////////////////

using Named = std::vector<std::pair<std::string, uint64_t>>;

// The counters in the order of l2_perf_t.
inline Named list(const Perf& p, uint32_t lanes, uint32_t banks, uint32_t parts) {
  Named v;
  auto add = [&](const std::string& n, uint64_t x) { v.emplace_back(n, x); };
  auto memory = [&](const char* n, const Perf::Bank* b, uint32_t count) {
    for (uint32_t i = count; i--;) {
      add(n + std::to_string(i) + " reads", b[i].reads);
      add(n + std::to_string(i) + " writes", b[i].writes);
    }
  };
  using Parts = std::vector<uint64_t>;
  auto classes = [&](const char* n, const Parts& rd, const Parts& wr, const Parts& at) {
    const Parts* all[] = {&rd, &wr, &at};
    for (uint32_t k = 3; k--;) {
      for (uint32_t i = parts; i--;)
        add(std::string(n) + " of class " + std::to_string(k) + " from partition " + std::to_string(i), (*all[k])[i]);
    }
  };
  add("cycles", p.cycles);
  for (uint32_t w = WAITS; w--;)
    add("waits " + std::to_string(w), p.wait[w]);
  memory("tags ", p.tags, lanes);
  memory("data ", p.data, banks);
  memory("operands ", p.operands, 2 * lanes);
  memory("records ", p.records, 2 * lanes);
  classes("requests", p.reads, p.writes, p.atomics);
  classes("bytes", p.read_bytes, p.write_bytes, p.atomic_bytes);
  add("forwarded flits", p.fwd_flits);
  add("hits", p.hits);
  add("misses", p.misses);
  add("memory reads", p.mem_reads);
  add("memory read bytes", p.mem_read_bytes);
  add("memory writes", p.mem_writes);
  add("memory write bytes", p.mem_write_bytes);
  return v;
}

///////////////////////////////////////////////////////////////////////////////

inline std::string text(const std::vector<uint64_t>& v) {
  std::string s;
  char b[24];
  for (uint64_t x : v) {
    std::snprintf(b, sizeof(b), "%llx ", (unsigned long long)x);
    s += b;
  }
  return s;
}

template <typename H>
bool header(const Shape& shape, const char* what, const H& r, const H& s, std::string& out) {
  auto a = values(shape, r), b = values(shape, s);
  if (a == b)
    return true;
  out += std::string(what) + " header " + text(a) + "and " + text(b) + "; ";
  return false;
}

// What the outputs of the RTL and of SimX have not in common, in words.
inline std::string differs(const Shape& shape, uint32_t lanes, const Out& r, const Out& s) {
  std::string d;
  auto bit = [&](const std::string& what, bool a, bool b) {
    if (a != b)
      d += what + " " + std::to_string(a) + " and " + std::to_string(b) + "; ";
    return a && b;
  };
  auto same = [&](const std::string& what, bool ok) {
    if (!ok)
      d += what + "; ";
  };
  auto number = [&](const std::string& what, uint64_t a, uint64_t b) {
    if (a != b)
      d += what + " " + std::to_string(a) + " and " + std::to_string(b) + "; ";
  };
  for (uint32_t l = 0; l < lanes; ++l) {
    std::string lane = "commit of lane " + std::to_string(l);
    if (bit(lane, r.commit[l].valid, s.commit[l].valid)) {
      number(lane + ", request", r.commit[l].trace, s.commit[l].trace);
      number(lane + ", sectors", r.commit[l].smask, s.commit[l].smask);
      number(lane + ", failure", r.commit[l].sc_fail, s.commit[l].sc_fail);
    } else if (r.commit[l].valid || s.commit[l].valid) {
      d += "request " + std::to_string(r.commit[l].valid ? r.commit[l].trace : s.commit[l].trace) + "; ";
    }
  }
  for (uint32_t i = 0; i < SIDES; ++i) {
    std::string side = i == XBAR ? "crossbar" : "link";
    bit("ready to the " + side, r.req_ready[i], s.req_ready[i]);
    if (bit("reply to the " + side, r.rsp_valid[i], s.rsp_valid[i])) {
      const auto &a = r.rsp[i], &b = s.rsp[i];
      number("reply's request", a.trace, b.trace);
      same("reply's head or tail", a.head == b.head && a.tail == b.tail);
      header(shape, "reply", a.hdr, b.hdr, d);
      for (uint32_t k = 0; k < SECTORS; ++k) {
        if (b.hdr.op != ACK && ((b.hdr.smask >> k) & 1))
          same("data of reply " + std::to_string(b.trace) + " in sector " + std::to_string(k),
               std::memcmp(&a.data[k * SECTOR_SIZE], &b.data[k * SECTOR_SIZE], SECTOR_SIZE) == 0);
      }
    }
  }
  if (bit("forwarded flit", r.fwd_valid, s.fwd_valid))
    same("forwarded flit differs", r.fwd == s.fwd);
  bit("ready for other partitions' replies", r.lrsp_ready, s.lrsp_ready);
  if (bit("memory request", r.mem_req_valid, s.mem_req_valid)) {
    const auto &a = r.mem_req, &b = s.mem_req;
    header(shape, "memory request", a.hdr, b.hdr, d);
    number("memory request's trace", a.trace, b.trace);
    same("memory request's head or tail", a.head == b.head && a.tail == b.tail);
    if (b.hdr.op == WR) {
      same("bytes enabled to memory", a.bytes == b.bytes);
      bool ok = true;
      for (uint32_t k = 0; k < LINE_SIZE; ++k)
        ok &= !b.bytes[k] || a.data[k] == b.data[k];
      same("data to memory", ok);
    }
  }
  bit("ready for memory", r.mem_rsp_ready, s.mem_rsp_ready);
  return d;
}

} // namespace l2_bench
