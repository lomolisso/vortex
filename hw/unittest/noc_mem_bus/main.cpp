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

// VX_noc_mem_bus between random memory packets and a bus that answers its reads
// in any order. A read finds what the older writes left, block by block; every
// write packet gets one ACK, after the bus has taken all of it.

#include "vl_simulator.h"
#include "VVX_noc_mem_bus_top.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#include <VX_types.h>

static constexpr uint32_t LINE = 128, SECTOR = 32, BLOCK = MEM_BYTES, BLOCKS = LINE / BLOCK, SPB = BLOCK / SECTOR;
enum { DATA = 0, ACK = 2 };

using Line = std::array<uint8_t, LINE>;
using Block = std::array<uint8_t, BLOCK>;

struct Pkt {
  bool write = false;
  uint64_t addr = 0;
  uint32_t smask = 0, tag = 0;
  std::array<bool, LINE> en{};
  Line data{};
};

struct Open {
  bool write = false;
  uint32_t left = 0;      // sectors to come, or blocks that the bus has not taken
  Line data{};
};

struct Back {
  uint32_t tag;
  Block data;
};

class Bench {
public:
  Bench() : t_(sim_.operator->()), rng_(11) {
    ticks_ = sim_.reset(0);
  }

  // Chances out of 16: a packet is offered, it is a write, the bus is ready, the
  // bus answers, the slice takes an answer. full: whole lines.
  void run(const char* name, uint32_t packets, uint32_t p_send, uint32_t p_write, uint32_t p_bus, uint32_t p_back, uint32_t p_take, bool full, double limit) {
    const uint64_t begin = cycle_, blocks = taken_;
    uint32_t left = packets, quiet = 0;
    while (left || valid_ || !open_.empty()) {
      if (!valid_ && left && chance(p_send)) {
        --left;
        this->make(p_write, full);
      }
      const uint64_t moved = moved_;
      this->cycle(p_bus, p_back, p_take);
      quiet = (moved == moved_) ? quiet + 1 : 0;
      if (quiet > 5000) {
        this->check(false, "nothing moves any more");
        break;
      }
    }
    this->check(back_.empty(), "the bus has answers left");
    const double rate = double(taken_ - blocks) / (cycle_ - begin);
    this->check(rate >= limit, "the bus is not kept busy");
    std::printf("  %-20s %u packets, %lu blocks, %lu cycles, %.3f blocks/cycle\n", name, packets, (unsigned long)(taken_ - blocks), (unsigned long)(cycle_ - begin), rate);
  }

  int result() const {
    std::printf("noc_mem_bus: %u-byte blocks, %lu checks, %lu errors\n", BLOCK, (unsigned long)checks_, (unsigned long)errors_);
    return errors_ ? 1 : 0;
  }

private:
  bool chance(uint32_t p) { return rng_() % 16 < p; }

  void check(bool ok, const char* what) {
    ++checks_;
    if (!ok && ++errors_ <= 20)
      std::printf("ERROR: cycle %lu: %s\n", (unsigned long)cycle_, what);
  }

  static bool touches(uint32_t smask, uint32_t b) { return (smask >> (b * SPB)) & ((1u << SPB) - 1); }

  static Line& line(std::map<uint64_t, Line>& mem, uint64_t addr) {
    auto it = mem.find(addr);
    if (it == mem.end()) {
      Line l;
      for (uint32_t i = 0; i < LINE; ++i)
        l[i] = uint8_t(addr * 31 + i);
      it = mem.emplace(addr, l).first;
    }
    return it->second;
  }

  void make(uint32_t p_write, bool full) {
    Pkt p;
    do {
      p.tag = rng_() & 0xfff;
    } while (open_.count(p.tag));
    p.write = chance(p_write);
    p.addr  = (rng_() % 8 == 0) ? VX_MEM_IO_BASE_ADDR / LINE : 0x1234500 + rng_() % 8;
    p.smask = full ? 15 : 1 + rng_() % 15;
    auto& ref = line(ref_, p.addr);
    for (uint32_t i = 0; i < LINE; ++i) {
      if (!((p.smask >> (i / SECTOR)) & 1))
        continue;
      p.en[i]   = full || rng_() % 4;
      p.data[i] = uint8_t(rng_());
      if (p.write && p.en[i])
        ref[i] = p.data[i];
    }
    Open o;
    o.write = p.write;
    o.data  = ref;
    todo_   = 0;
    for (uint32_t b = 0; b < BLOCKS; ++b)
      todo_ |= uint32_t(touches(p.smask, b)) << b;
    o.left = p.write ? __builtin_popcount(todo_) : p.smask;
    open_[p.tag] = o;
    pkt_   = p;
    first_ = true;
    valid_ = true;
  }

  // The bench's ports are wider than most blocks.
  template <typename P>
  static void put(P& port, const uint8_t* from) {
    for (uint32_t i = 0; i < BLOCK / 4; ++i)
      port[i] = from[i * 4] | (from[i * 4 + 1] << 8) | (from[i * 4 + 2] << 16) | (uint32_t(from[i * 4 + 3]) << 24);
  }

  template <typename P>
  static Block get(const P& port) {
    Block b;
    for (uint32_t i = 0; i < BLOCK; ++i)
      b[i] = uint8_t(port[i / 4] >> (i % 4 * 8));
    return b;
  }

  void cycle(uint32_t p_bus, uint32_t p_back, uint32_t p_take) {
    const uint32_t block = valid_ ? __builtin_ctz(todo_) : 0;
    const bool last = (todo_ & (todo_ - 1)) == 0;
    t_->req_valid = valid_;
    t_->req_write = pkt_.write;
    t_->req_head  = first_ || !pkt_.write;
    t_->req_tail  = last || !pkt_.write;
    t_->req_addr  = pkt_.addr;
    t_->req_smask = pkt_.smask;
    t_->req_tag   = pkt_.tag;
    uint32_t en[4] = {};
    for (uint32_t i = 0; i < BLOCK; ++i)
      en[i / 32] |= uint32_t(pkt_.write && pkt_.en[block * BLOCK + i]) << (i % 32);
    for (uint32_t i = 0; i < 4; ++i)
      t_->req_byteen[i] = en[i];
    put(t_->req_data, &pkt_.data[block * BLOCK]);
    t_->bus_ready = chance(p_bus);
    t_->rsp_ready = chance(p_take);
    if (offered_ < 0 && !back_.empty() && chance(p_back))
      offered_ = rng_() % back_.size();     // stays until it is taken
    t_->back_valid = offered_ >= 0;
    if (offered_ >= 0) {
      t_->back_tag = back_[offered_].tag;
      put(t_->back_data, back_[offered_].data.data());
    }
    t_->eval();

    const bool bus_fire = t_->bus_valid && t_->bus_ready;
    const bool req_fire = t_->req_valid && t_->req_ready;
    if (t_->bus_valid) {
      const uint64_t byte = pkt_.addr * LINE + block * BLOCK;
      this->check(valid_ && t_->bus_addr * BLOCK == byte && bool(t_->bus_write) == pkt_.write, "a request of the bus");
      this->check(bool(t_->bus_io) == (byte >= VX_MEM_IO_BASE_ADDR && byte < VX_MEM_IO_END_ADDR), "the I/O property");
    }
    this->check(req_fire == (bus_fire && (pkt_.write || last)), "a flit taken without the bus");
    if (bus_fire) {
      auto& mem = line(mem_, pkt_.addr);
      if (pkt_.write) {
        const Block d = get(t_->bus_data);
        for (uint32_t i = 0; i < BLOCK; ++i)
          if ((t_->bus_byteen[i / 32] >> (i % 32)) & 1)
            mem[block * BLOCK + i] = d[i];
        --open_.at(pkt_.tag).left;
      } else {
        Back b;
        b.tag = t_->bus_tag;
        std::copy_n(&mem[block * BLOCK], BLOCK, b.data.begin());
        back_.push_back(b);
      }
      todo_ &= todo_ - 1;
      first_ = false;
      ++taken_;
      ++moved_;
    }

    if (t_->rsp_valid && t_->rsp_ready) {
      ++moved_;
      this->answer();
    }
    if (t_->back_valid && t_->back_ready) {
      back_.erase(back_.begin() + offered_);
      offered_ = -1;
      ++moved_;
    }
    if (bus_fire && todo_ == 0)
      valid_ = false;
    ticks_ = sim_.step(ticks_, 2);
    ++cycle_;
  }

  void answer() {
    auto it = open_.find(t_->rsp_tag);
    this->check(it != open_.end(), "an answer nobody waits for");
    if (it == open_.end())
      return;
    auto& o = it->second;
    if (o.write) {
      this->check(t_->rsp_op == ACK && t_->rsp_smask == 0, "a write's answer");
      this->check(o.left == 0, "an ACK before the bus has the whole write");
      open_.erase(it);
      return;
    }
    const uint32_t sm = t_->rsp_smask;
    this->check(t_->rsp_op == DATA && sm && (sm & ~o.left) == 0, "a read's sectors");
    const uint32_t b = sm ? __builtin_ctz(sm) / SPB : 0;
    this->check((sm & ~(((1u << SPB) - 1) << (b * SPB))) == 0, "sectors of two blocks in one flit");
    const Block d = get(t_->rsp_data);
    for (uint32_t i = 0; i < BLOCK; ++i)
      if ((sm >> ((b * BLOCK + i) / SECTOR)) & 1)
        this->check(d[i] == o.data[b * BLOCK + i], "a read's data");
    o.left &= ~sm;
    if (o.left == 0)
      open_.erase(it);
  }

  vl_simulator<VVX_noc_mem_bus_top> sim_;
  VVX_noc_mem_bus_top* t_;
  std::mt19937 rng_;
  std::map<uint64_t, Line> ref_, mem_;
  std::map<uint32_t, Open> open_;
  std::vector<Back> back_;
  Pkt pkt_;
  int offered_ = -1;
  uint32_t todo_ = 0;       // blocks of pkt_ that the bus has not taken
  bool valid_ = false, first_ = false;
  uint64_t ticks_ = 0, cycle_ = 0, moved_ = 0, taken_ = 0, checks_ = 0, errors_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench b;
  // Whole lines with everything ready: a block every cycle, less the last answers.
  b.run("lines read",         2000, 16,  0, 16, 16, 16, true, 0.99);
  b.run("lines written",      2000, 16, 16, 16, 16, 16, true, 0.99);
  b.run("sectors, all ready", 4000, 16,  8, 16, 16, 16, false, 0);
  b.run("slow bus",           4000, 16,  8,  3, 16, 16, false, 0);
  b.run("slow answers",       4000, 16,  8, 16,  2, 16, false, 0);
  b.run("slice slow to take", 4000, 16, 12, 16, 16,  2, false, 0);
  b.run("few packets",        2000,  3,  8, 12, 12, 12, false, 0);
  return b.result();
}
