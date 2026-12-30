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

// VX_noc_mem_path: what enters at an SM's port leaves at the L2's port, and the
// answer comes back under the request's tag. Every case of VX_noc_adapter_top
// runs at once: first at full speed against counted cycles, then with random
// stalls, fences and out-of-order answers.

#include "vl_simulator.h"
#include "VVX_noc_adapter_top.h"

#include <VX_config.h>
#include <VX_types.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <deque>
#include <functional>
#include <random>
#include <string>
#include <vector>

constexpr uint32_t CASES  = 8;
constexpr uint32_t PORTS  = 4;
constexpr uint32_t BUSES  = CASES * PORTS;
constexpr uint32_t FIELDS = 15;
constexpr uint32_t SECTOR = 32;

enum Field { RW, ADDR, FLUSH, FENCE, IO, AMO, AMO_OP, AMO_UNSIGNED, AMO_CMP, HART, TAG, UUID, BYTEEN, BYTEEN_HI, REST };
static const char* FIELD_NAME[FIELDS] = {"rw", "addr", "flush", "fence", "io", "amo", "amo op", "amo unsigned", "amo cmp",
                                         "hart", "tag", "uuid", "byteen", "byteen high", "other attributes"};
constexpr uint32_t AMO_CAS = 9;

static uint32_t checks, errors;

static void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok && ++errors <= 20)
    std::printf("ERROR: %s\n", what.c_str());
}

static void compare(uint64_t got, uint64_t want, const std::string& what) {
  check(got == want, what + ": " + std::to_string(got) + ", not " + std::to_string(want));
}

using Fields = std::array<uint64_t, FIELDS>;
using Data   = std::array<uint8_t, 128>;

struct Req {
  Fields f{};
  Data   data{};
  uint32_t flits = 1;
  std::array<uint64_t, PORTS> before{};   // what each port had accepted when this one was
};

struct Rsp {
  uint64_t tag = 0, uuid = 0;
  Data data{};
};

struct Case {
  uint32_t size, ports, ser, stages, clk_div, clk_mul, cid;
  uint32_t flit() const { return ser * clk_div / clk_mul; }
  uint32_t wire() const { return stages * clk_div / clk_mul; }
};

struct Bus {
  std::deque<Req> todo;       // to be sent at the SM's port
  std::deque<Req> moving;     // accepted there, not yet at the L2
  std::vector<Rsp> open;      // at the L2, unanswered; tag and uuid as the L2 saw them
  std::vector<Rsp> want;      // the same requests as the SM knows them
  std::deque<Rsp> back;       // answered by the L2, expected at the SM
  bool offer = false;         // the head of todo is on the bus and stays
  int  answer = -1;           // the open request being answered
  Rsp  reply;
  uint64_t accepted = 0, delivered = 0, answered = 0, returned = 0;
  uint64_t first = 0, last = 0, first_rsp = 0, last_rsp = 0;
};

class Bench {
public:
  Bench() : t_(sim_.operator->()), rng_(11) {
    ticks_ = sim_.reset(0);
    t_->eval();
    for (uint32_t c = 0; c < CASES; ++c) {
      auto s = [&](uint32_t i) { uint32_t n = c * 7 + i; return (t_->settings[n / 2] >> (16 * (n % 2))) & 0xffff; };
      cases_[c] = {s(0), s(1), s(2), s(3), s(4), s(5), s(6)};
    }
    uuid_mask_  = ~0ull >> (64 - t_->info[0]);
    tag_mask_   = ~0ull >> (64 - t_->info[1]);
    num_cores_  = t_->info[2];
    case_cores_ = std::min(2u, num_cores_);
  }

  void run_all() {
    std::printf("noc_adapter: %u SMs, uuid %u bits; cases", num_cores_, uint32_t(t_->info[0]));
    for (auto& c : cases_)
      std::printf(" %ux%uB/%u:1/%u%s", c.ports, c.size, c.ser, c.stages, c.clk_div != 1 ? "/slow" : c.clk_mul != 1 ? "/fast" : "");
    std::printf("\n");
    // By hand, case 1 (64 B, 1:1, no stage): a read, a whole and a scattered store
    // leave every 1, 2 and 3 cycles and are at the L2 after 1, 3 and 5.
    this->full_speed("reads", 300, [&](const Case& c) { return request(c, false, run(0, c.size)); });
    this->full_speed("whole stores", 300, [&](const Case& c) { return request(c, true, run(0, c.size)); });
    this->full_speed("scattered stores", 300, [&](const Case& c) { return request(c, true, scattered(c.size)); });
    this->full_speed("8-byte stores", 300, [&](const Case& c) { return request(c, true, run(rnd(c.size / 8) * 8, 8)); });

    // How often of 8 cycles: a request is offered, the L2 is ready, an answer starts, the SM is ready.
    const uint32_t mixes[][4] = {{8, 8, 8, 8}, {8, 2, 4, 8}, {3, 8, 8, 1}, {5, 5, 2, 5}, {1, 8, 8, 8}, {8, 1, 1, 1}};
    for (auto& m : mixes) {
      for (uint32_t b = 0; b < BUSES; ++b) {
        for (uint32_t i = 0; b % PORTS < cases_[b / PORTS].ports && i < 1500; ++i)
          bus_[b].todo.push_back(random_request(cases_[b / PORTS]));
      }
      for (uint32_t i = 0; i < 3000; ++i)
        this->cycle(m[0], m[1], m[2], m[3]);
      this->drain(m[1], m[2], m[3], "random");
    }
    std::printf("  random: %u fences behind requests of another port\n", fences_);
    check(fences_ > 100, "too few fences met requests of another port");
    std::printf("  random: %u fences at an I/O address\n", io_fences_);
    check(io_fences_ > 100, "too few fences at an I/O address");
  }

private:
  uint32_t rnd(uint32_t n) { return rng_() % n; }

  static bool is_io(const Case& c, uint64_t addr, uint32_t sectors) {
    uint64_t at = addr * c.size + (sectors ? __builtin_ctz(sectors) : 0) * SECTOR;
    return at >= VX_MEM_IO_BASE_ADDR && at < VX_MEM_IO_END_ADDR;
  }

  static std::vector<bool> run(uint32_t first, uint32_t len) {
    std::vector<bool> m(128);
    std::fill(m.begin() + first, m.begin() + first + len, true);
    return m;
  }

  std::vector<bool> scattered(uint32_t size) {
    std::vector<bool> m(128);
    for (uint32_t b = 0; b < size; b += 8)
      m[b + rnd(4)] = true;
    return m;
  }

  // A request with bytes `mask` of the port, everything else random.
  Req request(const Case& c, bool rw, const std::vector<bool>& mask) {
    Req r;
    for (auto& b : r.data)
      b = rng_();
    r.f[RW] = rw;
    switch (rnd(4)) {
    case 0:  r.f[ADDR] = rnd(8); break;                                          // around the console
    case 1:  r.f[ADDR] = (VX_MEM_IO_END_ADDR / c.size) - 2 + rnd(4); break;
    default: r.f[ADDR] = (((uint64_t(rng_()) << 32) | rng_()) & ((1ull << VX_CFG_MEM_ADDR_WIDTH) - 1)) / c.size; break;
    }
    r.f[HART] = rnd(num_cores_ * VX_CFG_NUM_WARPS * VX_CFG_NUM_THREADS);
    r.f[TAG]  = rng_() & tag_mask_;
    r.f[UUID] = ((uint64_t(rng_()) << 32) | rng_()) & uuid_mask_;
    uint32_t sectors = 0, bytes = 0, runs = 0;
    for (uint32_t b = 0; b < c.size; ++b) {
      if (!mask[b])
        continue;
      r.f[BYTEEN + b / 64] |= 1ull << (b % 64);
      sectors |= 1u << (b / SECTOR);
      ++bytes;
      runs += (b == 0) || !mask[b - 1];
    }
    const uint32_t n = __builtin_popcount(sectors);
    if (rw)
      r.flits = std::max(1u, n + uint32_t(bytes != n * SECTOR && runs > 1));
    r.f[IO] = is_io(c, r.f[ADDR], sectors);
    return r;
  }

  Req random_request(const Case& c) {
    auto all = run(0, c.size);
    const uint32_t kind = rnd(32);
    if (kind == 0) {                     // a fence, or a flush alone
      Req r = request(c, false, all);
      r.f[FLUSH] = 1;
      io_fences_ += r.f[IO];               // its address says I/O, the request does not
      r.f[IO] = 0;
      r.f[FENCE] = rnd(4) != 0;
      return r;
    }
    if (kind < 10)
      return request(c, false, all);
    if (kind < 16) {                     // an atomic
      const uint32_t ops[] = {0, 1, 2, 3, 4, 5, 6, 7, 8,
      #ifdef VX_CFG_EXT_ZACAS_ENABLE
        AMO_CAS, AMO_CAS, AMO_CAS,
      #endif
      #ifdef VX_CFG_EXT_FPAMO_ENABLE
        16, 17, 18, 20, 21, 22, 23, 24, 25,
      #endif
      };
      const uint32_t op = ops[rnd(sizeof(ops) / sizeof(ops[0]))];
      const uint32_t size = (VX_CFG_XLEN == 64 && rnd(2)) ? 8 : 4;
      Req r = request(c, false, run(rnd(c.size / size) * size, size));
      r.f[AMO] = 1;
      r.f[AMO_OP] = op;
      r.f[AMO_UNSIGNED] = (op < 18) ? rnd(2) : 0;
    #if defined(VX_CFG_EXT_ZACAS_ENABLE) && !defined(VX_CFG_H100_SM_ENABLE)
      r.f[AMO_CMP] = (uint64_t(rng_()) << 32) | rng_();
      if (size == 4)
        r.f[AMO_CMP] &= 0xffffffff;
    #endif
      return r;
    }
    switch (kind % 5) {
    case 0:  return request(c, true, all);
    case 1:  return request(c, true, scattered(c.size));
    case 2:  return request(c, true, run(rnd(c.size / SECTOR) * SECTOR, SECTOR));
    case 3:  return request(c, true, run(0, 0));
    default: {
      uint32_t a = rnd(c.size), b = rnd(c.size);
      return request(c, true, run(std::min(a, b), std::max(a, b) - std::min(a, b) + 1));
    }
    }
  }

  ///////////////////////////////////////////////////////////////////////////

  void cycle(uint32_t p_send, uint32_t p_l2, uint32_t p_answer, uint32_t p_sm) {
    uint32_t in_valid = 0, out_ready = 0, rsp_valid = 0, sm_ready = 0;
    for (uint32_t b = 0; b < BUSES; ++b) {
      auto& bus = bus_[b];
      const uint32_t size = cases_[b / PORTS].size;
      bus.offer = bus.offer || (!bus.todo.empty() && rnd(8) < p_send);
      if (bus.offer) {
        in_valid |= 1u << b;
        for (uint32_t i = 0; i < FIELDS; ++i)
          put(&t_->in_field[(b * FIELDS + i) * 2], bus.todo.front().f[i]);
        put(&t_->in_data[b * 32], bus.todo.front().data);
      }
      if (bus.answer < 0 && !bus.open.empty() && rnd(8) < p_answer) {
        bus.answer = (p_answer == 8) ? 0 : rnd(bus.open.size());
        for (auto& x : bus.reply.data)
          x = rng_();
        std::fill(bus.reply.data.begin() + size, bus.reply.data.end(), 0);
      }
      if (bus.answer >= 0) {
        rsp_valid |= 1u << b;
        put(&t_->l2_rsp_tag[b * 4], bus.open[bus.answer].tag);
        put(&t_->l2_rsp_tag[b * 4 + 2], bus.open[bus.answer].uuid);
        put(&t_->l2_rsp_data[b * 32], bus.reply.data);
      }
      out_ready |= uint32_t(rnd(8) < p_l2) << b;
      sm_ready  |= uint32_t(rnd(8) < p_sm) << b;
    }
    t_->in_valid     = in_valid;
    t_->out_ready    = out_ready;
    t_->l2_rsp_valid = rsp_valid;
    t_->sm_rsp_ready = sm_ready;
    t_->eval();

    for (uint32_t c = 0; c < CASES; ++c) {
      bool moving = false;
      for (uint32_t p = 0; p < PORTS; ++p)
        moving = moving || !bus_[c * PORTS + p].moving.empty() || !bus_[c * PORTS + p].back.empty();
      if (moving)
        check((t_->busy >> c) & 1, "case " + std::to_string(c) + " is not busy with something on its way");
    }

    const uint32_t accepted = in_valid & t_->in_ready;
    const uint32_t taken    = t_->out_valid & out_ready;
    const uint32_t answered = rsp_valid & t_->l2_rsp_ready;
    const uint32_t returned = t_->sm_rsp_valid & sm_ready;

    // Nothing crosses a link in the cycle it enters, so the far ends come first.
    for (uint32_t b = 0; b < BUSES; ++b) {
      if ((taken >> b) & 1)
        this->at_l2(b);
      if ((returned >> b) & 1)
        this->at_sm(b);
    }
    for (uint32_t b = 0; b < BUSES; ++b) {
      auto& bus = bus_[b];
      if ((accepted >> b) & 1) {
        Req r = bus.todo.front();
        bus.todo.pop_front();
        bus.offer = false;
        for (uint32_t p = 0; p < PORTS; ++p)
          r.before[p] = bus_[b / PORTS * PORTS + p].accepted;
        bus.moving.push_back(r);
      }
    }
    for (uint32_t b = 0; b < BUSES; ++b) {
      auto& bus = bus_[b];
      bus.accepted += (accepted >> b) & 1;
      if ((answered >> b) & 1) {
        Rsp want = bus.want[bus.answer];
        want.data = bus.reply.data;
        bus.back.push_back(want);
        bus.open.erase(bus.open.begin() + bus.answer);
        bus.want.erase(bus.want.begin() + bus.answer);
        bus.answer = -1;
        ++bus.answered;
      }
    }
    ticks_ = sim_.step(ticks_, 2);
    ++cycle_;
  }

  void drain(uint32_t p_l2, uint32_t p_answer, uint32_t p_sm, const std::string& what) {
    uint32_t idle = 0;
    while (true) {
      bool left = false;
      for (auto& bus : bus_)
        left = left || !bus.todo.empty() || !bus.moving.empty() || !bus.open.empty() || !bus.back.empty();
      if (!left)
        break;
      const uint64_t before = this->progress();
      this->cycle(8, p_l2, p_answer, p_sm);
      idle = (this->progress() == before) ? idle + 1 : 0;
      if (idle > 2000) {
        std::printf("ERROR: %s: nothing moves any more\n", what.c_str());
        std::exit(1);
      }
    }
    for (uint32_t i = 0; i < 80; ++i)
      this->cycle(0, 8, 8, 8);
    t_->eval();
    compare(t_->busy, 0, what + ": busy with nothing left");
  }

  // Requests of one kind back to back, nothing in the way.
  void full_speed(const std::string& what, uint32_t count, const std::function<Req(const Case&)>& make) {
    for (uint32_t b = 0; b < BUSES; ++b) {
      auto& c = cases_[b / PORTS];
      auto& bus = bus_[b];
      bus.accepted = bus.delivered = bus.answered = bus.returned = 0;
      for (uint32_t i = 0; b % PORTS < c.ports && i < count; ++i)
        bus.todo.push_back(make(c));
    }
    const uint64_t start = cycle_;
    std::array<uint32_t, CASES> flits;
    for (uint32_t c = 0; c < CASES; ++c)
      flits[c] = bus_[c * PORTS].todo.front().flits;
    this->drain(8, 8, 8, what);
    std::printf("  %-18s", what.c_str());
    for (uint32_t c = 0; c < CASES; ++c) {
      auto& s = cases_[c];
      const uint32_t each = flits[c] * s.flit();
      std::printf(" %2u", each);
      for (uint32_t p = 0; p < s.ports; ++p) {
        auto& bus = bus_[c * PORTS + p];
        auto name = what + ", case " + std::to_string(c) + " port " + std::to_string(p);
        // The far end takes the packet, a flit per cycle, once its tail is there.
        // A divided link starts a flit at its own clock's edge.
        const uint64_t first = bus.first - start;
        const uint64_t due = each + s.wire() + (flits[c] - 1);
        check(first >= due && first < due + s.clk_div,
              name + ": first at the L2 after " + std::to_string(first) + " cycles, not " + std::to_string(due));
        compare(bus.last - bus.first, uint64_t(count - 1) * each, name + ": cycles between first and last");
        if (bus.returned != 0)
          compare(bus.last_rsp - bus.first_rsp, uint64_t(count - 1) * each, name + ": cycles between answers");
      }
    }
    std::printf("  cycles per request\n");
  }

  void at_l2(uint32_t b) {
    auto& bus = bus_[b];
    auto& c   = cases_[b / PORTS];
    auto name = "case " + std::to_string(b / PORTS) + " port " + std::to_string(b % PORTS);
    if (bus.moving.empty()) {
      check(false, name + ": a request that nobody sent");
      return;
    }
    Req want = bus.moving.front();
    bus.moving.pop_front();
    Fields got;
    for (uint32_t i = 0; i < FIELDS; ++i)
      got[i] = get(&t_->out_field[(b * FIELDS + i) * 2]);
    const bool store = want.f[RW], atomic = want.f[AMO];
    const bool nothing = store && !want.f[BYTEEN] && !want.f[BYTEEN_HI];
    if (!store && !atomic) {   // the whole port
      want.f[BYTEEN] = ~0ull >> (64 - std::min(c.size, 64u));
      want.f[BYTEEN_HI] = (c.size > 64) ? ~0ull : 0;
    }
    // Another unit's number in the hart field: the port's first SM asks.
    const uint32_t harts = VX_CFG_NUM_WARPS * VX_CFG_NUM_THREADS;
    const uint32_t cid = want.f[HART] / harts;
    if (cid < c.cid || cid >= c.cid + case_cores_)
      want.f[HART] = c.cid * harts + want.f[HART] % harts;
    for (uint32_t i = 0; i < FIELDS; ++i) {
      if (i == TAG || (nothing && (i == ADDR || i == IO)) || (i == AMO_CMP && want.f[AMO_OP] != AMO_CAS))
        continue;
      compare(got[i], want.f[i], name + ", " + FIELD_NAME[i]);
    }
    if (store || atomic) {
      bool ok = true;
      for (uint32_t i = 0; i < c.size; ++i) {
        bool valid = (want.f[BYTEEN + i / 64] >> (i % 64)) & 1;
      #ifdef VX_CFG_H100_SM_ENABLE
        const uint32_t half = i ^ (SECTOR / 2);    // where a comparand lies
        valid = valid || (want.f[AMO_OP] == AMO_CAS && ((want.f[BYTEEN + half / 64] >> (half % 64)) & 1));
      #endif
        ok = ok && (!valid || byte(&t_->out_data[b * 32], i) == want.data[i]);
      }
      check(ok, name + ": data at the L2");
    }
    if (want.f[FLUSH]) {
      for (uint32_t p = 0; p < c.ports; ++p) {
        const uint64_t before = want.before[p];
        check(bus_[b / PORTS * PORTS + p].delivered >= before, name + ": a fence is ahead of a request of port " + std::to_string(p));
        fences_ += (p != b % PORTS) && before != 0;
      }
    }
    if (bus.delivered++ == 0)
      bus.first = cycle_;
    bus.last = cycle_;
    if (!store) {
      bus.open.push_back({got[TAG], got[UUID], {}});
      bus.want.push_back({want.f[TAG], want.f[UUID], {}});
    }
  }

  void at_sm(uint32_t b) {
    auto& bus = bus_[b];
    auto name = "case " + std::to_string(b / PORTS) + " port " + std::to_string(b % PORTS);
    if (bus.back.empty()) {
      check(false, name + ": an answer that the L2 never gave");
      return;
    }
    Rsp want = bus.back.front();
    bus.back.pop_front();
    compare(get(&t_->sm_rsp_tag[b * 4]), want.tag, name + ": tag at the SM");
    compare(get(&t_->sm_rsp_tag[b * 4 + 2]), want.uuid, name + ": uuid at the SM");
    bool ok = true;
    for (uint32_t i = 0; i < 128; ++i)
      ok = ok && byte(&t_->sm_rsp_data[b * 32], i) == want.data[i];
    check(ok, name + ": data at the SM");
    if (bus.returned++ == 0)
      bus.first_rsp = cycle_;
    bus.last_rsp = cycle_;
  }

  uint64_t progress() const {
    uint64_t n = 0;
    for (auto& bus : bus_)
      n += bus.accepted + bus.delivered + bus.answered + bus.returned;
    return n;
  }

  template <typename W> static void put(W* w, uint64_t v) {
    w[0] = uint32_t(v);
    w[1] = uint32_t(v >> 32);
  }
  template <typename W> static void put(W* w, const Data& d) {
    for (uint32_t i = 0; i < 32; ++i)
      w[i] = d[4 * i] | (d[4 * i + 1] << 8) | (d[4 * i + 2] << 16) | (uint32_t(d[4 * i + 3]) << 24);
  }
  template <typename W> static uint64_t get(const W* w) { return w[0] | (uint64_t(w[1]) << 32); }
  template <typename W> static uint8_t byte(const W* w, uint32_t i) { return w[i / 4] >> (8 * (i % 4)); }

  vl_simulator<VVX_noc_adapter_top> sim_;
  VVX_noc_adapter_top* t_;
  std::mt19937 rng_;
  uint64_t ticks_ = 0, cycle_ = 0;
  std::array<Case, CASES> cases_;
  std::array<Bus, BUSES> bus_;
  uint64_t uuid_mask_, tag_mask_;
  uint32_t num_cores_, case_cores_, fences_ = 0, io_fences_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench bench;
  bench.run_all();
  std::printf("noc_adapter: %u checks, %u errors\n", checks, errors);
  return errors != 0;
}
