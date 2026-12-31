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

// One issue slice between the hazard check and the units: nothing lost, order
// kept per warp and unit, a sequence never interleaved at its unit, a stalled
// unit does not block another one, independent instructions of many warps keep
// the ALU, the FPU and the load/store unit busy, a warp that holds the slice
// issues one uop per cycle, and everything finishes with dependencies, slow
// memory and barriers.

#include "VVX_issue_credit_top.h"
#include <verilated.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <vector>
#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

double sc_time_stamp() { return 0; } // each bench has a context with its own time

struct Op {
  uint32_t tag;
  uint32_t unit;
  bool lock, unlock, conflict;
  uint32_t rs = 0, rd = 0;  // registers the instruction waits for and writes, 0: none
  uint32_t latency = 0;     // accept to writeback of rd
  uint32_t pause = 0;       // cycles the warp waits before it offers the instruction
  bool barrier = false;     // the warp goes on when all warps have reached this one
};

struct Accept {
  uint64_t cycle;
  uint32_t warp;
  Op op;
  uint64_t collected; // cycle its operand collector took it
};

template <typename T> static T* words(T& s) { return &s; }
template <std::size_t N> static uint32_t* words(VlWide<N>& s) { return s.data(); }

template <typename T> static void put(T& s, uint32_t width, uint32_t i, uint32_t v) {
  auto p = reinterpret_cast<uint8_t*>(words(s));
  if (width == 1) {
    p[i / 8] = uint8_t((p[i / 8] & ~(1u << (i % 8))) | ((v & 1) << (i % 8)));
  } else {
    memcpy(p + i * (width / 8), &v, width / 8);
  }
}
template <typename T> static uint32_t get(T& s, uint32_t width, uint32_t i) {
  auto p = reinterpret_cast<const uint8_t*>(words(s));
  if (width == 1)
    return (p[i / 8] >> (i % 8)) & 1;
  uint32_t v = 0;
  memcpy(&v, p + i * (width / 8), width / 8);
  return v;
}

static uint32_t errors = 0;
static uint64_t checks = 0;
static void check(bool ok, const char* what, uint64_t a = 0, uint64_t b = 0) {
  ++checks;
  if (!ok && ++errors <= 20)
    printf("ERROR: %s (%lu, %lu)\n", what, a, b);
}

class Bench {
public:
  using Ready = std::function<bool(uint32_t unit, uint64_t cycle)>;

  Bench() : top_(&context_) {
  #ifdef VCD_OUTPUT
    context_.traceEverOn(true);
    top_.trace(&vcd_, 99);
    vcd_.open("trace.vcd");
  #endif
    top_.in_valid = 0;
    top_.out_ready = 0;
    top_.wb_valid = 0;
    top_.reset = 1;
    for (int i = 0; i < 4; ++i) edge();
    top_.reset = 0;
    edge();
  }

  uint32_t warps() const { return top_.num_warps; }
  uint32_t units() const { return top_.num_units; }
  uint32_t opcs() const { return top_.num_opcs; }
  uint32_t queue(uint32_t unit) { return get(top_.queue_size, 32, unit); }
  uint32_t packets() const { return top_.num_packets; }

  // Feeds every warp's stream; ends when all is accepted, or after `limit` cycles.
  std::vector<Accept> run(const std::vector<std::vector<Op>>& streams, const Ready& ready, uint64_t limit) {
    std::vector<std::size_t> next(warps(), 0);
    std::vector<std::vector<std::deque<Op>>> expect(warps(), std::vector<std::deque<Op>>(units()));
    std::size_t total = 0;
    for (uint32_t w = 0; w < streams.size(); ++w) {
      for (auto& op : streams[w]) expect[w][op.unit].push_back(op);
      total += streams[w].size();
    }
    std::vector<Accept> out;
    std::map<uint32_t, uint64_t> collected;
    std::vector<int> owner(units(), -1);
    std::vector<uint32_t> part(units(), 0); // packets of the instruction the unit is taking
    std::vector<uint64_t> resume(warps(), 0);
    std::vector<uint32_t> passed(warps(), 0), reached(warps(), 0); // barriers sent and accepted
    std::multimap<uint64_t, std::pair<uint32_t, uint32_t>> results; // due cycle, warp, register
    for (uint64_t cycle = 0; cycle < limit && out.size() < total; ++cycle) {
      for (uint32_t w = 0; w < warps(); ++w) {
        bool v = w < streams.size() && next[w] < streams[w].size() && cycle >= resume[w]
              && passed[w] <= *std::min_element(reached.begin(), reached.end());
        put(top_.in_valid, 1, w, v);
        if (!v) continue;
        auto& op = streams[w][next[w]];
        put(top_.in_tag, 32, w, op.tag);
        put(top_.in_unit, 8, w, op.unit);
        put(top_.in_lock, 1, w, op.lock);
        put(top_.in_unlock, 1, w, op.unlock);
        put(top_.in_conflict, 1, w, op.conflict);
        put(top_.in_rs, 8, w, op.rs);
        put(top_.in_rd, 8, w, op.rd);
      }
      bool result = !results.empty() && results.begin()->first <= cycle;
      top_.wb_valid = result;
      if (result) {
        top_.wb_warp = results.begin()->second.first;
        top_.wb_rd = results.begin()->second.second;
        results.erase(results.begin());
      }
      for (uint32_t e = 0; e < units(); ++e) put(top_.out_ready, 1, e, ready(e, cycle));
      top_.eval();
      if (top_.col_valid) collected[top_.col_tag] = cycle;
      for (uint32_t w = 0; w < warps(); ++w) {
        if (!get(top_.in_valid, 1, w) || !get(top_.in_ready, 1, w)) continue;
        passed[w] += streams[w][next[w]].barrier;
        if (++next[w] < streams[w].size()) resume[w] = cycle + 1 + streams[w][next[w]].pause;
      }
      for (uint32_t e = 0; e < units(); ++e) {
        if (!get(top_.out_valid, 1, e) || !get(top_.out_ready, 1, e)) continue;
        uint32_t tag = get(top_.out_tag, 32, e), w = get(top_.out_warp, 8, e);
        if (w >= warps() || expect[w][e].empty()) {
          check(false, "an instruction nobody sent", w, tag);
          continue;
        }
        Op op = expect[w][e].front();
        check(op.tag == tag, "lost or out of order", op.tag, tag);
        ++part[e];
        check(get(top_.out_eop, 1, e) == (part[e] == packets()), "wrong last packet", w, tag);
        if (!get(top_.out_eop, 1, e)) continue;
        part[e] = 0;
        expect[w][e].pop_front();
        check(owner[e] < 0 ? op.lock : (owner[e] == int(w) && !op.lock), "a sequence was split at its unit", w, tag);
        owner[e] = op.unlock ? -1 : int(w);
        reached[w] += op.barrier;
        if (op.rd) results.insert({cycle + 1 + op.latency, {w, op.rd}});
        out.push_back({cycle, w, op, collected[op.tag]});
      }
      edge();
    }
    top_.in_valid = 0;
    return out;
  }

private:
  void edge() {
    for (int c = 0; c < 2; ++c) {
      top_.clk = !c;
      top_.eval();
    #ifdef VCD_OUTPUT
      vcd_.dump(context_.time());
    #endif
      context_.timeInc(1);
    }
    top_.eval();
  }

  VerilatedContext context_;
  VVX_issue_credit_top top_;
#ifdef VCD_OUTPUT
  VerilatedVcdC vcd_;
#endif
};

static uint32_t next_tag = 1;

static void sequence(std::vector<Op>& s, uint32_t unit, uint32_t len, bool conflict = false) {
  for (uint32_t i = 0; i < len; ++i)
    s.push_back({next_tag++, unit, i == 0, i == len - 1, conflict});
}

// Another warp's single instruction and a sequence meet in front of one unit. The
// single leaves its collector late (three reads of one bank), the sequence starts
// beside it; a second one for another unit must pass while the sequence pauses.
static void test_meeting(uint32_t other, uint32_t offset) {
  constexpr uint32_t PAUSE = 300;
  Bench b;
  uint32_t unit = b.units() - 1;
  std::vector<std::vector<Op>> s(b.warps());
  for (uint32_t i = 0; i < 3; ++i) sequence(s[other], unit, 1, true);
  sequence(s[(other + 1) % b.warps()], 0, 1, true);
  if (s[0].empty()) sequence(s[0], 1, 1); // the sequence follows its own warp's last instruction
  s[0].back().pause = offset;
  sequence(s[0], unit, 8);
  s[0].back().pause = PAUSE;
  std::size_t total = 0;
  for (auto& w : s) total += w.size();
  auto a = b.run(s, [](uint32_t, uint64_t) { return true; }, 2000);
  check(a.size() == total, "a sequence and another warp's instructions stop each other", a.size(), total);
  for (auto& x : a)
    if (x.op.unit != unit)
      check(x.cycle < x.collected + 50, "a paused sequence holds an instruction for another unit", x.cycle, x.collected);
}

static double rate(const std::vector<Accept>& a) {
  return double(a.size() - 1) / double(a.back().cycle - a.front().cycle);
}

static const auto always = [](uint32_t, uint64_t) { return true; };

// One ready warp, a unit that accepts every cycle.
static void test_single_warp() {
  for (uint32_t warp = 0; warp < 2; ++warp) {
    Bench b;
    std::vector<std::vector<Op>> s(b.warps());
    sequence(s[warp], b.units() - 1, 512);
    auto a = b.run(s, always, 10000);
    check(a.size() == 512, "held sequence incomplete", a.size());
    uint64_t span = a.back().cycle - a.front().cycle + 1;
    uint64_t packets = 511 * b.packets() + 1; // from the first uop's last packet on
    check(span == packets, "held sequence below one packet per cycle", span, packets);
    printf("held sequence, warp %u: 512 uops in %lu cycles\n", warp, span);
  }
  for (uint32_t len : {64u, 16u, 4u, 1u}) {
    Bench b;
    std::vector<std::vector<Op>> s(b.warps());
    for (uint32_t i = 0; i < 1024 / len; ++i) sequence(s[0], 0, len);
    auto a = b.run(s, always, 100000);
    check(a.size() == 1024, "sequences incomplete", a.size());
    printf("one warp, sequences of %2u: %.3f per cycle\n", len, rate(a));
  }
}

// A unit that stops accepting, from the start or after a while, holds its own
// instructions only.
static void test_isolation(uint64_t stop) {
  Bench b;
  std::vector<std::vector<Op>> s(b.warps());
  for (uint64_t i = 0; i < 64 + stop; ++i) sequence(s[0], 1, 1);
  for (uint64_t i = 0; i < 256 + stop; ++i) sequence(s[1], 0, 1);
  auto a = b.run(s, [=](uint32_t e, uint64_t cycle) { return e != 1 || cycle < stop; }, 4000 + 10 * stop);
  std::size_t other = std::count_if(a.begin(), a.end(), [](const Accept& x) { return x.op.unit == 0; });
  check(other == 256 + stop, "a stalled unit blocks another one", other, 256 + stop);
  if (stop == 0 && other == 256)
    printf("beside a stalled unit: %.3f per cycle\n", rate(a));
}

// Independent instructions of all warps for one unit that accepts every cycle, alone
// and beside a unit that never does. The way to the unit has as many stages as in
// SimX (tests/unittest/issue_order).
static void test_rate() {
  constexpr uint32_t ALU = 0, LSU = 1, FPU = 3, COUNT = 4096;
  for (uint32_t unit : {ALU, LSU, FPU}) {
    for (int stalled : {-1, unit == ALU ? int(LSU) : int(ALU)}) {
      Bench b;
      std::vector<std::vector<Op>> s(b.warps());
      if (stalled >= 0)
        for (uint32_t i = 0; i < 64; ++i) sequence(s[0], stalled, 1);
      const uint32_t first = (stalled >= 0) ? 1 : 0, busy = b.warps() - first;
      for (uint32_t i = 0; i < COUNT; ++i) sequence(s[first + i % busy], unit, 1);
      auto a = b.run(s, [=](uint32_t e, uint64_t) { return int(e) != stalled; }, 20 * COUNT);
      check(a.size() == COUNT, "independent instructions incomplete", a.size(), COUNT);
      if (a.size() != COUNT) continue;
      const double r = rate(a) * b.packets();
      printf("independent instructions, unit %u with a queue of %u%s: %.3f packets per cycle\n", unit, b.queue(unit),
             (stalled >= 0) ? ", beside a stalled unit" : "", r);
      check(r >= 0.95, "an execution unit waits for the issue", unit, uint64_t(1000 * r));
      uint64_t least = UINT64_MAX;
      for (auto& x : a) least = std::min(least, x.cycle - x.collected);
      check(least == (b.opcs() > 1 ? 5 : 4), "stages between scoreboard and unit", least);
    }
  }
}

// Sequences that accumulate into registers, loads the next instructions wait for,
// barriers between the warps, and units that stall.
static void test_dependent(uint32_t seed) {
  Bench b;
  std::mt19937 rng(seed);
  auto pct = [&](uint32_t p) { return rng() % 100 < p; };
  uint32_t tensor = b.units() - 1, memory = 1, control = 0;
  std::vector<std::vector<Op>> s(b.warps());
  std::size_t total = 0;
  for (uint32_t w = 0; w < b.warps(); ++w) {
    for (int phase = 0; phase < 6; ++phase) {
      for (int i = 0; i < 12; ++i) {
        uint32_t kind = rng() % 4;
        std::size_t begin = s[w].size();
        if (kind == 0) {
          sequence(s[w], tensor, 16);
          for (std::size_t j = begin; j < s[w].size(); ++j) {
            s[w][j].rs = s[w][j].rd = 16 + (j - begin) % 8;
            s[w][j].latency = 10;
            s[w][j].pause = pct(5) ? rng() % 60 : 0;
          }
        } else if (kind == 1) {
          sequence(s[w], memory, 1, pct(50));
          s[w].back().rd = 16 + rng() % 8;
          s[w].back().latency = pct(20) ? 400 : 20;
        } else {
          sequence(s[w], pct(50) ? tensor : rng() % b.units(), 1, pct(50));
          s[w].back().rs = 16 + rng() % 8;
        }
      }
      sequence(s[w], control, 1);
      s[w].back().barrier = true;
    }
    total += s[w].size();
  }
  std::vector<uint64_t> until(b.units(), 0);
  std::vector<char> open(b.units(), 0);
  auto a = b.run(s, [&](uint32_t e, uint64_t cycle) {
    if (cycle >= until[e]) {
      open[e] = pct(60);
      until[e] = cycle + 1 + rng() % (pct(20) ? 60 : 4);
    }
    return bool(open[e]);
  }, 100 * total + 20000);
  check(a.size() == total, "dependent instructions do not finish", a.size(), total);
}

static void test_random(uint32_t seed, uint32_t ready_pct, bool only_one_warp) {
  Bench b;
  std::mt19937 rng(seed);
  auto pct = [&](uint32_t p) { return rng() % 100 < p; };
  std::vector<std::vector<Op>> s(b.warps());
  std::size_t total = 0;
  for (uint32_t w = 0; w < (only_one_warp ? 1 : b.warps()); ++w) {
    for (int i = 0; i < 200; ++i)
      sequence(s[w], rng() % b.units(), pct(30) ? 2 + rng() % 40 : 1, pct(10));
    total += s[w].size();
  }
  // Stalls come in runs, so that a unit's queue and the path behind it fill.
  std::vector<uint64_t> until(b.units(), 0);
  std::vector<char> open(b.units(), 0);
  auto a = b.run(s, [&](uint32_t e, uint64_t cycle) {
    if (cycle >= until[e]) {
      open[e] = pct(ready_pct);
      until[e] = cycle + 1 + rng() % (pct(20) ? 40 : 3);
    }
    return bool(open[e]);
  }, 100 * total);
  check(a.size() == total, "instructions lost", a.size(), total);
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  uint32_t rounds = 40;
  for (int i = 1; i < argc; ++i)
    if (!strncmp(argv[i], "--rounds=", 9)) rounds = atoi(argv[i] + 9);
  {
    Bench b;
    printf("%u warps, %u units, %u collectors, %u packets\n", b.warps(), b.units(), b.opcs(), b.packets());
  }
  test_single_warp();
  test_rate();
  for (uint64_t stop : {0, 50, 101, 202, 303})
    test_isolation(stop);
  uint32_t warps = Bench().warps();
  for (uint32_t other = 1; other < warps; ++other)
    for (uint32_t offset = 0; offset < 16; ++offset)
      test_meeting(other, offset);
  for (uint32_t r = 0; r < rounds; ++r)
    test_dependent(r);
  for (uint32_t r = 0; r < rounds; ++r)
    test_random(r, (r % 4 == 0) ? 100 : 20 + 20 * (r % 4), r % 5 == 4);
  printf("%lu checks, %u errors\n", checks, errors);
  printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
