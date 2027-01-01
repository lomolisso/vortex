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

// One issue slice against a machine that executes each warp's instructions one
// after the other. Every operand, every accumulator the tensor unit reads and the
// registers at the end must be those of that machine, whatever the units, the
// tensor unit and the commit stage do in the meantime. The reference knows nothing
// of marks, banks or queues. Then three directed parts with limits from the design:
//   marks  which instructions wait for a WGMMA: exactly those that name one of
//          f0-7, f0-15 or f0-31, until its last result is written
//   older  a WGMMA waits for an older write of its registers, and for no other
//   queue  the tensor unit keeps VX_CFG_TCU_WGMMA_QUEUE commands of a warp that
//          have not started: the next WGMMA of the warp waits, other warps do not
//   end    a warp ends only when its last WGMMA has written its last register
//   wait   beside a tensor unit that reads and writes every cycle, an instruction
//          with three sources loses at most as many cycles as the tensor unit's
//          registers stay away from the one bank it does not need: 3 for f32
//          (banks 0 1 2 3), 5 for packed f16 (0 1 0 1 2 3 2 3). A result needs
//          one bank and loses at most 1

#include "VVX_acc_order_top.h"
#include <verilated.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <vector>

double sc_time_stamp() { return 0; } // each bench has a context with its own time

static constexpr uint32_t LANES = VX_CFG_SIMD_WIDTH;
static constexpr uint32_t F0 = 32, REGS = 64, URS = 63;
static constexpr uint32_t TENSOR_LATENCY = 8; // micro-op taken to accumulator written

template <typename T> static void* raw(T& s) { return &s; }
template <std::size_t N> static void* raw(VlWide<N>& s) { return s.data(); }

static uint32_t errors = 0;
static uint64_t checks = 0;
static bool check(bool ok, const char* what, uint64_t a = 0, uint64_t b = 0) {
  ++checks;
  if (!ok && ++errors <= 20)
    printf("ERROR: %s (%lx, %lx)\n", what, a, b);
  return ok;
}

static uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 31)) * 0x7fb5d329728ea185ull;
  x = (x ^ (x >> 27)) * 0x81dadef4bc2dd44dull;
  return x ^ (x >> 33);
}
static uint32_t nrc(uint32_t cd) { return 8u << cd; }

// The accumulators in the order of the tensor unit: 8 columns after 8 columns, in
// them the row halves h and the column parities e. f32 has a register for each
// (j, h, e), packed f16 for each (j, h), whose halves are the parities.
static uint32_t uops(uint32_t n, bool f16) { return n * (f16 ? 4 : 2); }
static uint32_t uop_reg(uint32_t n, bool f16, uint32_t c) {
  return f16 ? ((c >> 2) % (n / 2)) * 2 + (c & 1) : c % n;
}
static bool uop_high(bool f16, uint32_t c) { return f16 && ((c >> 1) & 1); }
// What a micro-op uses of the register: a packed f16 one its half. The other half
// may be on its way from the micro-op two before.
static uint32_t uop_part(uint32_t v, bool f16, bool high) { return f16 ? (v >> (16 * high)) & 0xffff : v; }

using Lanes = std::vector<uint64_t>;

enum Kind : uint32_t { PLAIN, WGMMA, COMMIT, END };

struct Instr {
  uint32_t tag = 0, warp = 0, unit = 0;
  uint32_t kind = PLAIN;
  bool f16 = false;
  uint32_t cd = 0, tmask = ~0u;
  uint32_t used = 0, ur = 0, rs[3] = {};
  bool wb = false, wr_ur = false;
  uint32_t rd = 0, byteen = 0xff;
  // from the reference
  Lanes expect[3];
  std::vector<std::vector<uint32_t>> acc; // per micro-op, what the tensor unit must read
  uint64_t issued = 0;
};

struct Result {
  uint32_t warp, rd, tmask, byteen;
  bool wb, wr_ur;
  uint64_t ready;
  uint32_t tag;
};

struct Uop {
  uint32_t tag, warp, reg, index, tmask;
  bool f16, high, first, last;
  std::vector<uint32_t> expect, value;
  uint64_t taken = 0;
};

struct Load {
  uint32_t wgmma, ready, stall; // percent: WGMMAs, a unit takes one, the tensor unit pauses
  uint32_t regs, latency, warps;
  uint32_t backlog;             // the tensor unit starts when so many micro-ops wait
};

class Bench {
public:
  explicit Bench(uint32_t seed) : top_(&context_), rng_(seed) {
    top_.in_valid = top_.wb_valid = top_.acc_rd_valid = top_.acc_wr_valid = top_.out_ready = top_.start_valid = 0;
    top_.reset = 1;
    for (int i = 0; i < 4; ++i) edge();
    top_.reset = 0;
    edge();
    warps_ = top_.num_warps;
    tcu_ = top_.tensor_unit;
    regs_.assign(warps_, std::vector<Lanes>(REGS, Lanes(LANES)));
    urs_.assign(warps_, Lanes(64));
    order_.resize(warps_);
    wgmmas_.resize(warps_);
    in_flight_.resize(warps_);
    issued_.resize(warps_);
    started_.resize(warps_);
    done_.resize(warps_);
    printf("%u warps, %u collectors, %u banks, %u lanes\n", warps_, top_.num_opcs, top_.num_banks, LANES);
    // every register gets a value
    for (uint32_t w = 0; w < warps_; ++w) {
      for (uint32_t r = 1; r < REGS; ++r) send(write(w, r));
      for (uint32_t r = 0; r < URS; ++r) {
        Instr x = write(w, r);
        x.wb = false;
        x.wr_ur = true;
        send(x);
      }
    }
    drain();
  }

  // Random programs.
  void random(const Load& load, uint32_t count) {
    const uint64_t held = held_, start = now_, n0 = sent_;
    load_ = load;
    for (uint32_t i = 0; i < count; ++i) {
      Instr x;
      x.warp = rng_() % std::min(load.warps, warps_);
      x.tmask = pct(70) ? ~0u : (rng_() | 1u << rng_() % 32);
      if (pct(load.wgmma) && in_flight_[x.warp] < 50) {
        x = wgmma(x.warp, rng_() % 3, pct(40), x.tmask);
      } else if (pct(8)) {
        x.kind = COMMIT;
        x.unit = tcu_;
      } else if (pct(2)) {
        x.kind = END;
        x.unit = top_.sfu_unit;
      } else {
        x.unit = rng_() % tcu_;
        x.used = rng_() % 8;
        for (uint32_t s = 0; s < 3; ++s) {
          x.rs[s] = pick(load);
          if (pct(12)) {
            x.used &= ~(1u << s);
            x.ur |= 1u << s;
            x.rs[s] = rng_() % 12;
          }
        }
        if (pct(15)) {
          x.wr_ur = true;
          x.rd = rng_() % 12;
        } else if (pct(70)) {
          x.rd = pick(load);
          x.wb = x.rd != 0;
          static const uint32_t bytes[] = {0xff, 0xff, 0xff, 0x0f, 0xf0, 0x03, 0x0c, 0x01};
          x.byteen = bytes[rng_() % 8];
        }
      }
      send(x);
    }
    drain();
    compare();
    drain();
    printf("random: %3u %% wgmma, units ready %3u %%, tensor pauses %2u %%, %2u registers, latency %2u, %2u warps, backlog %3u: "
           "%lu instructions, %lu cycles, results held %lu\n",
           load.wgmma, load.ready, load.stall, load.regs, load.latency, load.warps, load.backlog, sent_ - n0, now_ - start,
           held_ - held);
    load_ = Load{};
  }

  void marks() {
    uint32_t cases = 0;
    for (uint32_t cd = 0; cd < 3; ++cd)
      for (uint32_t r = 0; r < 32; ++r)
        for (uint32_t role = 0; role < 4; ++role) {
          const uint32_t w = rng_() % warps_;
          budget_ = 0; // the tensor unit takes micro-ops but computes none
          send(wgmma(w, cd, pct(50)));
          if (role & 1) idle(100); // the instruction meets the WGMMA in the hazard check, or comes later
          const uint32_t tag = send(names(w, F0 + r, role));
          idle(110);
          const bool waits = issued_at_.count(tag) == 0;
          if (check(waits == (r < nrc(cd)), "marks: the wrong instructions wait for a WGMMA", cd * 100 + r, role) && waits) {
            budget_ = UINT64_MAX;
            for (uint32_t i = 0; i < 400 && !issued_at_.count(tag); ++i) step();
            const uint64_t at = issued_at_.count(tag) ? issued_at_[tag] : 0;
            check(at > last_done_ && at <= last_done_ + 3, "marks: issued at the wrong time after the last result", at, last_done_);
          }
          budget_ = UINT64_MAX;
          drain();
          ++cases;
        }
    // Two WGMMAs of a warp, the first complete: only the second one's registers wait.
    for (uint32_t a = 0; a < 3; ++a)
      for (uint32_t b = 0; b < 3; ++b)
        for (uint32_t r : {0u, 7u, 8u, 15u, 16u, 31u}) {
          const uint32_t w = rng_() % warps_;
          budget_ = 0;
          send(wgmma(w, a, false));
          send(wgmma(w, b, false));
          idle(160);
          budget_ = 2 * nrc(a);
          idle(100);
          check(done_[w] + 1 == issued_[w], "marks: the bench has not ended the older WGMMA", done_[w], issued_[w]);
          const uint32_t tag = send(names(w, F0 + r, r % 4));
          idle(20);
          check((issued_at_.count(tag) == 0) == (r < nrc(b)), "marks: wrong after the older of two WGMMAs ended", a * 10 + b, r);
          budget_ = UINT64_MAX;
          drain();
          ++cases;
        }
    compare();
    drain();
    printf("marks: %u cases\n", cases);
  }

  void older() {
    for (uint32_t cd = 0; cd < 3; ++cd)
      for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t w = rng_() % warps_;
        no_results_ = true;
        send(write(w, F0 + r));
        if (r & 1) idle(20);
        const uint64_t before = tensor_issued_;
        send(wgmma(w, cd, pct(50)));
        idle(110);
        check((tensor_issued_ == before) == (r < nrc(cd)), "older: the wrong WGMMAs wait for a write", cd * 100 + r);
        no_results_ = false;
        drain();
      }
    compare();
    drain();
    printf("older: 96 cases\n");
  }

  void queue() {
    for (uint32_t w = 0; w < std::min(warps_, 8u); ++w) {
      const uint32_t other = (w + 1) % warps_, q = top_.queue_size;
      budget_ = 0;
      const uint32_t n0 = issued_[w], o0 = issued_[other];
      for (uint32_t i = 0; i < q + 3; ++i) send(wgmma(w, 0, i & 1));
      idle(100);
      check(issued_[w] - n0 == q, "queue: a warp issues more or fewer WGMMAs than the tensor unit keeps", issued_[w] - n0, q);
      send(wgmma(other, 1, false));
      idle(60);
      check(issued_[other] - o0 == 1, "queue: the full queue of a warp stops another warp");
      for (uint32_t i = 1; i <= 3; ++i) {
        budget_ = i == 1 ? 1 : uops(8, i == 3); // to the first micro-op of the next one
        idle(140);
        check(issued_[w] - n0 == q + i, "queue: a start frees no place, or more than one", issued_[w] - n0, i);
      }
      budget_ = UINT64_MAX;
      drain();
    }
    compare();
    drain();
    printf("queue: a warp issues %u WGMMAs ahead of the tensor unit\n", uint32_t(top_.queue_size));
  }

  void end() {
    uint64_t last = 0;
    for (uint32_t i = 0; i < 60; ++i) {
      const uint32_t w = rng_() % warps_, n = i % 4;
      budget_ = 0;
      for (uint32_t k = 0; k < n; ++k) send(wgmma(w, rng_() % 3, pct(40)));
      if (i & 4) idle(80);
      Instr x;
      x.warp = w;
      x.kind = END;
      x.unit = top_.sfu_unit;
      const uint32_t tag = send(x);
      idle(100);
      check((issued_at_.count(tag) == 0) == (n != 0), "end: a warp ends with a WGMMA to compute, or waits without one", n, i);
      budget_ = UINT64_MAX;
      drain();
      if (n) {
        const uint64_t at = issued_at_[tag];
        check(at > last_done_ && at <= last_done_ + 4, "end: at the wrong time after the last result", at, last_done_);
        last = at - last_done_;
      }
    }
    printf("end: 60 cases, a warp ends %lu cycles after the last result\n", last);
  }

  void wait() {
    if (top_.num_banks != 4) return;
    static const uint32_t banks[][3] = {{0, 1, 2}, {1, 2, 3}, {2, 3, 0}, {3, 0, 1}, {0, 0, 0}, {1, 1, 2}, {3, 3, 3}, {2, 0, 2}};
    uint64_t alone[8] = {};
    for (int f16 = -1; f16 < 2; ++f16) { // -1: no tensor unit
      uint64_t worst = 0, most_held = 0, reads = 0;
      const uint64_t held = held_;
      for (uint32_t round = 0; round < 150; ++round) {
        const uint32_t a = 0, b = top_.num_opcs; // two warps of one collector
        if (f16 >= 0) {
          budget_ = 0;
          for (int i = 0; i < 4; ++i) send(wgmma(a, 2, f16)); // at least 256 micro-ops in a row
          idle(100);
          budget_ = UINT64_MAX;
          idle(12);
        }
        const uint64_t r0 = tensor_reads_, t0 = now_;
        std::vector<uint32_t> tags;
        for (uint32_t i = 0; i < 16 + rng_() % 4; ++i) {
          Instr x;
          x.warp = b;
          x.used = 7;
          for (uint32_t s = 0; s < 3; ++s) x.rs[s] = 4 * (1 + rng_() % 7) + banks[i % 8][s] + (pct(50) ? F0 : 0);
          x.wb = true;
          x.rd = 4 + rng_() % 28;
          tags.push_back(send(x));
          idle(9 + rng_() % 4);
        }
        if (f16 >= 0) reads += 100 * (tensor_reads_ - r0) / (now_ - t0);
        drain();
        for (uint32_t i = 0; i < tags.size(); ++i) {
          const uint64_t took = took_[tags[i]];
          if (f16 < 0) alone[i % 8] = std::max(alone[i % 8], took);
          else worst = std::max(worst, took - std::min(took, alone[i % 8]));
        }
        most_held = std::max(most_held, longest_held_);
      }
      if (f16 < 0) {
        printf("wait: alone %lu cycles from issue to the unit, %lu with one bank for all three operands\n", alone[0], alone[4]);
      } else {
        printf("wait: beside %s wgmmas (accumulators read in %lu %% of the cycles) at most %lu cycles more, a result at most %lu, %lu held\n",
               f16 ? "f16" : "f32", reads / 150, worst, most_held, held_ - held);
        check(reads / 150 >= 95, "wait: the tensor unit was not busy", reads / 150);
        check(worst >= 1 && worst <= (f16 ? 5 : 3), "wait: an instruction waits longer than the design allows, or never", worst);
        check(most_held == 1, "wait: a result waits longer than the design allows, or never", most_held);
      }
    }
    compare();
    drain();
  }

  uint64_t held() const { return held_; }
  uint32_t fewest() const { return *std::min_element(wgmmas_.begin(), wgmmas_.end()); }
  uint32_t warps() const { return warps_; }

private:
  bool pct(uint32_t p) { return rng_() % 100 < p; }
  uint32_t pick(const Load& load) { return rng_() % load.regs + (pct(75) ? F0 : 0); }

  Instr write(uint32_t w, uint32_t rd) {
    Instr x;
    x.warp = w;
    x.wb = true;
    x.rd = rd;
    return x;
  }
  Instr wgmma(uint32_t w, uint32_t cd, bool f16, uint32_t tmask = ~0u) {
    Instr x;
    x.warp = w;
    x.kind = WGMMA;
    x.tmask = tmask;
    x.ur = 3; // the descriptors
    x.rs[0] = top_.desc_ur;
    x.rs[1] = top_.desc_ur + 1;
    x.unit = tcu_;
    x.cd = cd;
    x.f16 = f16;
    return x;
  }
  Instr names(uint32_t w, uint32_t reg, uint32_t role) { // role 0-2: a source, 3: the destination
    Instr x;
    x.warp = w;
    if (role == 3) {
      x.wb = true;
      x.rd = reg;
    } else {
      x.used = 1u << role;
      x.rs[role] = reg;
    }
    return x;
  }

  // The reference: the instruction is executed here, before the slice sees it.
  uint32_t send(Instr x) {
    x.tag = ++next_tag_;
    auto& R = regs_[x.warp];
    auto& U = urs_[x.warp];
    for (uint32_t s = 0; s < 3; ++s) {
      if ((x.used >> s) & 1) x.expect[s] = R[x.rs[s]];
      if ((x.ur >> s) & 1) x.expect[s].assign(LANES, U[x.rs[s]]);
    }
    if (x.kind == WGMMA) {
      const uint32_t n = nrc(x.cd);
      for (uint32_t c = 0; c < uops(n, x.f16); ++c) {
        std::vector<uint32_t> old(LANES);
        for (uint32_t l = 0; l < LANES; ++l) {
          uint64_t& v = R[F0 + uop_reg(n, x.f16, c)][l];
          old[l] = uop_part(uint32_t(v), x.f16, uop_high(x.f16, c));
          if ((x.tmask >> l) & 1) v = merge(v, next(old[l], x.tag, c, l), x.f16, uop_high(x.f16, c));
        }
        x.acc.push_back(old);
      }
      ++wgmmas_[x.warp];
      ++in_flight_[x.warp];
    } else {
      if (x.wb)
        for (uint32_t l = 0; l < LANES; ++l)
          if ((x.tmask >> l) & 1)
            for (uint32_t b = 0; b < 8; ++b)
              if ((x.byteen >> b) & 1) {
                const uint64_t m = 0xffull << (8 * b);
                R[x.rd][l] = (R[x.rd][l] & ~m) | (value(x.tag, l) & m);
              }
      if (x.wr_ur) U[x.rd] = value(x.tag, __builtin_ctz(x.tmask));
    }
    order_[x.warp].push_back(x.tag);
    ++sent_;
    live_[x.tag] = x;
    offer_ = x.tag;
    uint32_t limit = 0;
    while (offer_ && ++limit < 60000) step();
    if (!check(offer_ == 0, "the slice takes no more instructions")) finish();
    return x.tag;
  }

  static uint64_t value(uint32_t tag, uint32_t lane) { return mix((uint64_t(tag) << 8) + lane + 1); }
  static uint32_t next(uint32_t old, uint32_t tag, uint32_t c, uint32_t lane) {
    return uint32_t(mix((uint64_t(old) << 32) ^ (uint64_t(tag) << 13) ^ (c << 5) ^ lane));
  }
  static uint64_t merge(uint64_t v, uint32_t x, bool f16, bool high) {
    const uint64_t half = 0xffffull << (16 * high);
    return f16 ? (v & ~half) | (x & half) : (uint64_t(0xffffffff) << 32) | x;
  }

  void compare() { // all registers, three at a time
    for (uint32_t w = 0; w < warps_; ++w) {
      for (uint32_t r = 1; r < REGS; r += 3) {
        Instr x;
        x.warp = w;
        x.used = 7;
        for (uint32_t s = 0; s < 3; ++s) x.rs[s] = r + s;
        send(x);
      }
      for (uint32_t r = 0; r < 12; r += 3) {
        Instr x;
        x.warp = w;
        x.ur = 7;
        for (uint32_t s = 0; s < 3; ++s) x.rs[s] = r + s;
        send(x);
      }
    }
  }

  void idle(uint32_t cycles) { while (cycles--) step(); }
  void drain() {
    uint32_t limit = 0;
    while ((!live_.empty() || !waiting_.empty() || !pipe_.empty()) && ++limit < 60000) step();
    if (!check(limit < 60000, "instructions are stuck", live_.size(), waiting_.size())) finish();
    idle(3);
    check(commits_seen_ == commits_sent_, "a commit_group is lost or doubled", commits_seen_, commits_sent_);
    for (uint32_t w = 0; w < warps_; ++w)
      check(issued_[w] == wgmmas_[w] && done_[w] == wgmmas_[w], "a WGMMA is issued twice or never", issued_[w], wgmmas_[w]);
  }
  void finish() {
    printf("%lu checks, %u errors\nFAILED\n", checks, errors);
    exit(1);
  }

  void step() {
    // decoder
    top_.in_valid = offer_ != 0;
    if (offer_) {
      const Instr& x = live_[offer_];
      top_.in_tag = x.tag;
      top_.in_warp = x.warp;
      top_.in_unit = x.unit;
      top_.in_kind = x.kind;
      top_.in_cd = x.cd;
      top_.in_f16 = x.f16;
      top_.in_tmask = x.tmask;
      top_.in_used = x.used;
      top_.in_ur = x.ur;
      top_.in_rs = x.rs[0] | x.rs[1] << 8 | x.rs[2] << 16;
      top_.in_wb = x.wb;
      top_.in_wr_ur = x.wr_ur;
      top_.in_rd = x.rd;
    }
    // commit stage: any finished result, and it may offer another one if the first is refused
    if (chosen_ < 0 || pct(30)) {
      chosen_ = -1;
      if (!no_results_ && !results_.empty()) {
        const uint32_t at = rng_() % results_.size();
        for (uint32_t i = 0; i < results_.size() && chosen_ < 0; ++i) {
          const uint32_t k = (at + i) % results_.size();
          if (results_[k].ready <= now_) chosen_ = k;
        }
      }
    }
    top_.wb_valid = chosen_ >= 0;
    if (chosen_ >= 0) {
      const Result& x = results_[chosen_];
      top_.wb_warp = x.warp;
      top_.wb_wb = x.wb;
      top_.wb_wr_ur = x.wr_ur;
      top_.wb_rd = x.rd;
      top_.wb_tmask = x.tmask;
      top_.wb_byteen = x.byteen;
      uint64_t data[LANES];
      for (uint32_t l = 0; l < LANES; ++l) data[l] = value(x.tag, l);
      memcpy(raw(top_.wb_data), data, sizeof(data));
    }
    // tensor unit: read one cycle after the micro-op, written after 8
    if (waiting_.size() >= load_.backlog || (!waiting_.empty() && now_ > waiting_.front().taken + 400)) running_ = true;
    if (waiting_.empty()) running_ = load_.backlog == 0;
    top_.start_valid = 0;
    // It never reads a register in the cycle that writes it, be it the other half:
    // the bank promises no data then. The tensor unit has to see to that itself.
    bool meets_write = false;
    for (const auto& u : pipe_)
      meets_write |= !waiting_.empty() && now_ + 1 - u.taken == TENSOR_LATENCY && u.warp == waiting_.front().warp && u.reg == waiting_.front().reg;
    if (running_ && budget_ && !waiting_.empty() && !meets_write && !pct(load_.stall)) {
      --budget_;
      if (waiting_.front().first) {
        top_.start_valid = 1;
        top_.start_warp = waiting_.front().warp;
        ++started_[waiting_.front().warp];
      }
      waiting_.front().taken = now_;
      pipe_.push_back(waiting_.front());
      waiting_.pop_front();
    }
    Uop *read = nullptr, *data = nullptr, *write = nullptr;
    for (auto& u : pipe_) {
      if (now_ - u.taken == 1) read = &u;
      if (now_ - u.taken == 2) data = &u;
      if (now_ - u.taken == TENSOR_LATENCY) write = &u;
    }
    top_.acc_rd_valid = read != nullptr;
    if (read) {
      top_.acc_rd_warp = read->warp;
      top_.acc_rd_reg = read->reg;
      ++tensor_reads_;
    }
    top_.acc_wr_valid = write != nullptr;
    top_.acc_wr_last = write && write->last;
    if (write) {
      top_.acc_wr_warp = write->warp;
      top_.acc_wr_reg = write->reg;
      top_.acc_wr_tmask = write->tmask;
      top_.acc_wr_f16 = write->f16;
      top_.acc_wr_high = write->high;
      memcpy(raw(top_.acc_wr_data), write->value.data(), 4 * LANES);
    }
    uint32_t ready = 0;
    for (uint32_t u = 0; u <= tcu_; ++u) ready |= uint32_t(pct(load_.ready)) << u;
    top_.out_ready = ready;
    top_.eval();

    if (data) {
      uint32_t got[LANES];
      memcpy(got, raw(top_.acc_rd_data), sizeof(got));
      for (uint32_t l = 0; l < LANES; ++l) {
        got[l] = uop_part(got[l], data->f16, data->high);
        check(got[l] == data->expect[l], "the tensor unit reads a wrong accumulator", got[l], data->expect[l]);
        data->value[l] = next(got[l], data->tag, data->index, l);
      }
    }
    // a commit_group says one cycle after its issue behind which WGMMA it is
    check(top_.grp_valid == (group_warp_ >= 0), "a commit_group is reported at the wrong time", top_.grp_valid, group_warp_);
    if (top_.grp_valid && group_warp_ >= 0) {
      check(top_.grp_warp == uint32_t(group_warp_) && top_.grp_number == (issued_[group_warp_] & 0xff),
            "a commit_group has the wrong number", top_.grp_number, issued_[group_warp_]);
      ++commits_seen_;
    }
    group_warp_ = -1;
    if (top_.issued) {
      const uint32_t w = top_.issued_warp;
      if (check(!order_[w].empty(), "an instruction is issued twice", w)) {
        const uint32_t tag = order_[w].front();
        const Instr& x = live_[tag];
        order_[w].pop_front();
        issued_at_[tag] = now_;
        if (x.kind == WGMMA) {
          ++issued_[w];
          ++tensor_issued_;
          check(issued_[w] - started_[w] <= top_.queue_size, "more WGMMAs than the tensor unit has places for", issued_[w], started_[w]);
        } else if (x.kind == COMMIT) {
          group_warp_ = w;
          ++commits_sent_;
        } else if (x.kind == END) {
          check(done_[w] == issued_[w], "a warp ends before its WGMMAs", done_[w], issued_[w]);
        }
      }
    }
    for (uint32_t u = 0; u <= tcu_; ++u)
      if ((top_.out_valid >> u) & 1 && (ready >> u) & 1) deliver(u);
    if (chosen_ >= 0) {
      const Result& x = results_[chosen_];
      const bool meets = x.wb && write && x.warp % top_.num_opcs == write->warp % top_.num_opcs
                      && x.rd % top_.num_banks == write->reg % top_.num_banks;
      check(top_.wb_ready == !meets, "a result waits without a tensor write at its bank, or is lost to one", x.warp, x.rd);
      if (top_.wb_ready) {
        live_.erase(x.tag);
        results_.erase(results_.begin() + chosen_);
        chosen_ = -1;
        longest_held_ = std::max(longest_held_, held_now_);
        held_now_ = 0;
      } else {
        ++held_;
        ++held_now_;
      }
    }
    if (write) {
      if (write->last) {
        last_done_ = now_;
        --in_flight_[write->warp];
        ++done_[write->warp];
      }
      pipe_.pop_front();
    }
    if (offer_ && top_.in_ready) offer_ = 0;
    edge();
    ++now_;
  }

  void deliver(uint32_t u) {
    uint32_t tag;
    memcpy(&tag, reinterpret_cast<uint8_t*>(raw(top_.out_tag)) + 4 * u, 4);
    auto it = live_.find(tag);
    if (!check(it != live_.end() && it->second.unit == u, "a unit gets an instruction nobody sent", tag, u)) return;
    Instr& x = it->second;
    uint64_t got[LANES];
    for (uint32_t s = 0; s < 3; ++s) {
      if (x.expect[s].empty()) continue;
      memcpy(got, reinterpret_cast<uint8_t*>(raw(top_.out_data)) + (3 * u + s) * sizeof(got), sizeof(got));
      for (uint32_t l = 0; l < LANES; ++l)
        check(got[l] == x.expect[s][l], "wrong operand", got[l], x.expect[s][l]);
    }
    check(x.issued == 0, "an instruction is delivered twice", tag);
    x.issued = 1;
    took_[tag] = now_ - issued_at_[tag];
    // A WGMMA commits like any other instruction when its unit has taken it.
    results_.push_back({x.warp, x.rd, x.tmask, x.byteen, x.wb, x.wr_ur, now_ + 1 + (load_.latency ? rng_() % load_.latency : 0), tag});
    const uint32_t n = nrc(x.cd), count = uint32_t(x.acc.size());
    for (uint32_t c = 0; c < count; ++c)
      waiting_.push_back({tag, x.warp, uop_reg(n, x.f16, c), c, x.tmask, x.f16, uop_high(x.f16, c), c == 0, c + 1 == count,
                          x.acc[c], std::vector<uint32_t>(LANES), now_});
  }

  void edge() {
    for (int c = 0; c < 2; ++c) {
      top_.clk = !c;
      top_.eval();
      context_.timeInc(1);
    }
  }

  VerilatedContext context_;
  VVX_acc_order_top top_;
  std::mt19937 rng_;
  uint32_t warps_, tcu_;
  std::vector<std::vector<Lanes>> regs_;
  std::vector<Lanes> urs_;
  std::vector<std::deque<uint32_t>> order_; // not issued yet
  std::vector<uint32_t> wgmmas_, in_flight_;          // sent, sent and not done
  std::vector<uint32_t> issued_, started_, done_;     // of a warp's WGMMAs
  std::map<uint32_t, Instr> live_;
  std::map<uint32_t, uint64_t> issued_at_, took_;
  std::vector<Result> results_;
  std::deque<Uop> waiting_, pipe_;
  Load load_{0, 100, 0, 32, 0, 0, 0};
  int chosen_ = -1, group_warp_ = -1;
  bool running_ = true, no_results_ = false;
  uint32_t next_tag_ = 0, offer_ = 0;
  uint64_t budget_ = UINT64_MAX, now_ = 1, last_done_ = 0, sent_ = 0;
  uint64_t held_ = 0, held_now_ = 0, longest_held_ = 0, tensor_reads_ = 0, tensor_issued_ = 0, commits_seen_ = 0, commits_sent_ = 0;

public:
  void plain() { load_ = Load{0, 100, 0, 32, 0, 0, 0}; }
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  uint32_t count = 4000, seed = 1;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--count=", 8)) count = atoi(argv[i] + 8);
    if (!strncmp(argv[i], "--seed=", 7)) seed = atoi(argv[i] + 7);
  }
  static_assert(VX_CFG_XLEN == 64, "the bench's registers have 64 bits");
  Bench b(seed);
  b.marks();
  b.older();
  b.queue();
  b.end();
  b.wait();
  const uint32_t n = b.warps();
  for (const Load& load : {Load{15, 100, 0, 32, 1, n, 0}, Load{30, 100, 0, 32, 12, n, 0}, Load{30, 60, 20, 32, 40, n, 0},
                           Load{15, 100, 0, 9, 6, 2, 100}, Load{8, 100, 0, 17, 3, n, 60}, Load{50, 90, 5, 32, 20, 1, 0},
                           Load{10, 30, 60, 12, 80, n, 0}, Load{70, 100, 0, 8, 2, n, 200}})
    b.random(load, count);
  b.plain();
  check(b.held() > 1000, "too few results are held to say anything", b.held());
  check(b.fewest() > 256, "no warp's count of WGMMAs wraps", b.fewest());
  printf("%lu checks, %u errors, %lu cycles of results held, at least %u WGMMAs per warp\n", checks, errors, b.held(), b.fewest());
  printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
