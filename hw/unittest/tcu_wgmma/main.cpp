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

// The order and the distance of the micro-ops that the WGMMA sequencer gives the
// tensor blocks, while other users take cycles of the shared memory's row port.
//
// A micro-op of cycle T reads its accumulator's word in T+1 and writes it in
// T+LAT. The register file has no defined data for a word that is read in the
// cycle of its write, whichever half is written. So for any two micro-ops of the
// same register: never LAT-1 cycles apart, and at least LAT if they share a half.
//
//   gap     one f16 WGMMA with 8 registers, the row port taken away for d cycles
//           behind the first five reads. Its first micro-op has the A piece of
//           rows 0-7 and the first B piece; the second one needs the A piece of
//           rows 8-15, four reads later, and the third one writes the other half
//           of the first one's register. The third one comes 5+d cycles after the
//           first one, one cycle later only where that is the cycle of the write.
//   rate    WGMMAs back to back with a free port: the longer of micro-ops and
//           row reads
//   random  all accumulator formats and sizes back to back in up to four
//           warpgroups, under many patterns of a port taken away: the distances
//           above, the order of the micro-ops, and every WGMMA ends

#include "VVX_tcu_wgmma_top.h"
#include <verilated.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <vector>

double sc_time_stamp() { return 0; }

namespace {

uint64_t errors = 0, checks = 0;

struct Wgmma {
  bool f16 = false;
  uint32_t nregs = 0;                                    // 0..2: 8, 16, 32
  uint64_t da = 0, db = 0;
  uint32_t groups() const { return (8u << nregs) / (f16 ? 2 : 4); }  // of 8 columns
  uint32_t uops() const { return 2 * 4 * groups(); }
  uint32_t reads() const { return 2 * (8 + groups()); }  // 2 k-steps, A of 4 warps in two halves
};

struct Uop { uint32_t reg; bool high; };

// k-step by k-step, one group of 8 columns after the other, four micro-ops each.
Uop uop_of(const Wgmma& w, uint32_t n) {
  const uint32_t j = (n / 4) % w.groups(), x = n % 4;
  if (w.f16) return {2 * j + (x & 1), (x & 2) != 0};
  return {4 * j + x, false};
}

struct Port {              // who else uses the row port
  int ready = 100;         // percent of the cycles that are free
  int burst = 0;           // percent of the reads behind which it is gone for 1-12 cycles
  uint64_t gap_after = 0;  // gone once, after so many reads
  uint32_t gap = 0;
};

struct Taken { uint64_t t; uint32_t wis, reg; bool f16, high, last; };

using Program = std::vector<std::vector<Wgmma>>;         // [w]: the WGMMAs of warpgroup w

struct Bench {
  VerilatedContext ctx;
  VVX_tcu_wgmma_top dut{&ctx};
  std::mt19937 rng;
  uint32_t nw, lat, places;
  uint64_t other_half[3] = {0, 0, 0};  // the other half's read before, right behind, long behind the write

  explicit Bench(uint32_t seed) : rng(seed) {
    dut.clk = 0; dut.eval();
    nw = dut.num_warps; lat = dut.acc_latency; places = dut.places;
  }
  ~Bench() { dut.final(); }
  void tick() { dut.clk = 1; dut.eval(); ctx.timeInc(1); dut.clk = 0; dut.eval(); ctx.timeInc(1); }
  uint32_t rnd(uint32_t n) { return rng() % n; }

  void fail(const char* what, const Taken& op, int64_t a, int64_t b) {
    if (++errors <= 20)
      printf("ERROR %s: cycle %lu, warpgroup %u, f%u%s (%ld, %ld)\n", what, (unsigned long)op.t, op.wis, op.reg,
             op.f16 ? (op.high ? " high" : " low") : "", (long)a, (long)b);
  }

  // Returns the micro-ops in their order.
  std::vector<Taken> run(const Program& prog, const Port& port, uint32_t mem_lat, int issue) {
    dut.reset = 1; dut.cmd_valid = 0; dut.req_ready = 0; dut.rsp_valid = 0;
    for (int i = 0; i < 20; ++i) tick();
    dut.reset = 0; dut.eval();

    std::vector<Taken> ops;
    std::vector<std::array<size_t, 4>> issued(nw, {0, 0, 0, 0});
    std::vector<size_t> started(nw, 0), current(nw, 0);
    std::vector<uint32_t> n(nw, 0);
    std::deque<std::pair<uint64_t, uint32_t>> replies;
    uint64_t left = 0, reads = 0, blocked = 0, last_op = 0;
    for (auto& p : prog) for (auto& w : p) left += w.uops();

    for (uint64_t t = 0; left != 0; ++t) {
      if (t > last_op + 20000) {
        printf("ERROR no micro-op for 20000 cycles, %lu to come\n", (unsigned long)left);
        ++errors;
        break;
      }
      // each warp issues when it wants to, warp 0 as long as there is a place
      uint32_t valid = 0;
      for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t w = rnd(nw);
        auto& i = issued[w][b];
        if (i == prog[w].size() || (b == 0 && i - started[w] == places) || int(rnd(100)) >= issue) continue;
        const auto& g = prog[w][i++];
        valid |= 1u << b;
        const uint32_t s8 = 8 * b, s2 = 2 * b;
        dut.cmd_wis   = (dut.cmd_wis & ~(0xFFu << s8)) | (w << s8);
        dut.cmd_f16   = (dut.cmd_f16 & ~(1u << b)) | (uint32_t(g.f16) << b);
        dut.cmd_nregs = (dut.cmd_nregs & ~(3u << s2)) | (g.nregs << s2);
        for (int h = 0; h < 2; ++h) {
          dut.cmd_desc_a[2 * b + h] = uint32_t(g.da >> (32 * h));
          dut.cmd_desc_b[2 * b + h] = uint32_t(g.db >> (32 * h));
        }
      }
      dut.cmd_valid = valid;
      dut.req_ready = (blocked == 0) && int(rnd(100)) < port.ready;
      if (blocked) --blocked;
      dut.rsp_valid = !replies.empty() && replies.front().first == t;
      if (dut.rsp_valid) { dut.rsp_tag = replies.front().second; replies.pop_front(); }
      dut.eval();

      if (dut.req_valid && dut.req_ready) {
        replies.push_back({t + mem_lat, dut.req_tag});
        ++reads;
        if (port.gap && reads == port.gap_after) blocked = port.gap;
        if (int(rnd(100)) < port.burst) blocked = 1 + rnd(12);
      }
      if (dut.start_valid) ++started[dut.start_wis];
      if (dut.op_valid) {
        Taken op{t, dut.op_wis, dut.op_reg, bool(dut.op_f16), bool(dut.op_high), bool(dut.op_last)};
        last_op = t; --left;
        this->order(prog, current, n, op);
        this->distance(ops, op);
        ops.push_back(op);
      }
      tick();
    }
    return ops;
  }

  void order(const Program& prog, std::vector<size_t>& current, std::vector<uint32_t>& n, const Taken& op) {
    ++checks;
    if (op.wis >= nw || current[op.wis] == prog[op.wis].size()) { fail("a micro-op of no WGMMA", op, 0, 0); return; }
    const auto& w = prog[op.wis][current[op.wis]];
    auto& i = n[op.wis];
    const Uop u = uop_of(w, i);
    if (op.f16 != w.f16 || op.reg != u.reg || (w.f16 && op.high != u.high)) fail("another micro-op was due", op, u.reg, u.high);
    const bool last = (++i == w.uops());
    if (op.last != last) fail("the end of a WGMMA", op, op.last, last);
    if (last) { i = 0; ++current[op.wis]; }
  }

  void distance(const std::vector<Taken>& ops, const Taken& op) {
    for (auto o = ops.rbegin(); o != ops.rend() && op.t - o->t <= 2 * lat; ++o) {
      if (o->wis != op.wis || o->reg != op.reg) continue;
      ++checks;
      const uint64_t age = op.t - o->t;
      const bool share = !o->f16 || !op.f16 || o->high == op.high;
      if (age == lat - 1) fail("the register is read in the cycle of its write", op, age, share);
      else if (share && age < lat) fail("the accumulator is read before its write", op, age, lat);
      if (!share) ++other_half[age < lat ? 0 : (age == lat ? 1 : 2)];
    }
  }

  Wgmma random_wgmma() {
    Wgmma w;
    w.f16 = rnd(2);
    w.nregs = rnd(3);
    // 128-byte swizzled, K-major; where the operands lie is not the matter here
    w.da = (uint64_t(3) << 62) | (uint64_t(64) << 32) | rnd(1 << 12);
    w.db = (uint64_t(3) << 62) | (uint64_t(64) << 32) | rnd(1 << 12);
    return w;
  }

  void gaps() {
    Program prog(nw);
    prog[0].push_back(random_wgmma());
    prog[0][0].f16 = true; prog[0][0].nregs = 0;
    printf("gap: from the first to the third micro-op");
    for (uint32_t d = 0; d <= 16; ++d) {
      Port p; p.gap_after = 5; p.gap = d;
      const auto ops = run(prog, p, 2, 100);
      if (ops.size() < 3) { ++errors; continue; }
      const uint64_t is = ops[2].t - ops[0].t, free = 5 + d, want = free + (free == lat - 1);
      printf(" %lu", (unsigned long)is);
      ++checks;
      if (is != want) fail("gap: the third micro-op comes at another time", ops[2], is, want);
    }
    printf(" cycles for a port gone for 0-16\n");
  }

  void rates() {
    for (int f16 = 0; f16 < 2; ++f16) for (uint32_t nregs = 0; nregs < 3; ++nregs) {
      Program prog(nw);
      for (int i = 0; i < 24; ++i) {
        auto w = random_wgmma();
        w.f16 = f16; w.nregs = nregs;
        prog[0].push_back(w);
      }
      const auto& w = prog[0][0];
      const auto ops = run(prog, Port(), 2, 100);
      std::vector<uint64_t> ends;
      for (auto& o : ops) if (o.last) ends.push_back(o.t);
      if (ends.size() != 24) { ++errors; continue; }
      const double is = double(ends[23] - ends[7]) / 16;
      const uint32_t want = std::max(w.uops(), w.reads());
      printf("rate: %s, %2u registers: %.2f cycles per WGMMA, %u micro-ops, %u reads\n",
             f16 ? "f16" : "f32", 8u << nregs, is, w.uops(), w.reads());
      ++checks;
      if (is > want) fail("rate: too slow, in 1/100 cycles", ops.back(), int64_t(100 * is), 100 * want);
    }
  }

  void random(uint32_t phases) {
    static const Port ports[] = {{100}, {90}, {70}, {50}, {30}, {10}, {100, 5}, {100, 20}, {100, 60}, {80, 20}};
    uint64_t ops = 0;
    for (uint32_t p = 0; p < phases && errors == 0; ++p) {
      Program prog(nw);
      const uint32_t groups = 1 + rnd(std::min(nw, 4u)), same = rnd(3);
      for (uint32_t g = 0; g < groups; ++g) {
        auto& q = prog[rnd(nw)];
        const auto one = random_wgmma();
        for (uint32_t i = 5 + rnd(20); i > 0; --i) {
          auto w = random_wgmma();
          if (same == 0) w.nregs = 0;                            // the shortest distances
          if (same == 1) { w.f16 = one.f16; w.nregs = one.nregs; }
          q.push_back(w);
        }
      }
      ops += run(prog, ports[p % 10], 1 + rnd(8), rnd(2) ? 100 : 5).size();
    }
    printf("random: %u phases, %lu micro-ops; the other half of a register read %lu times before the write, %lu right behind, %lu later\n",
           phases, (unsigned long)ops, (unsigned long)other_half[0], (unsigned long)other_half[1], (unsigned long)other_half[2]);
  }
};

} // namespace

int main() {
  Bench b(1);
  printf("%u warpgroups, a result %u cycles after its micro-op\n", b.nw, b.lat);
  b.gaps();
  b.rates();
  b.random(2000);
  if (b.other_half[0] < 100 || b.other_half[1] < 100) { printf("ERROR a distance is not covered\n"); ++errors; }
  printf("%s: %lu checks, %lu errors\n", errors ? "FAILED" : "PASSED", (unsigned long)checks, (unsigned long)errors);
  return errors ? 1 : 0;
}
