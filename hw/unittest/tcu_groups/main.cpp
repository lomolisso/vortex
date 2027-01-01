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

// The commit and wait groups of one tensor block against their definition: a
// wait_group N returns once at most N of the warp's groups are unfinished, all
// groups counted, not only the 8 newest that the hardware keeps. Never early, and
// in the cycle that the module states when no other warp is released before.

#include "VVX_tcu_groups_top.h"
#include <verilated.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

double sc_time_stamp() { return 0; }

namespace {

struct Warp {
  uint64_t issued = 0, done = 0;
  std::vector<uint64_t> groups;  // the WGMMA in front of each commit_group
  bool waiting = false;
  uint32_t n = 0;
  uint64_t ready_at = 0;         // first cycle in which it may be released, 0: not yet
  size_t pending() const {
    size_t c = 0;
    for (auto g : groups) c += (g > done);
    return c;
  }
};

struct Mix { const char* name; int issue, done, commit, wait, burst; };

uint64_t errors = 0, checks = 0;
void fail(const char* what, uint64_t t, uint32_t w) {
  if (++errors <= 20) printf("ERROR cycle %lu warp %u: %s\n", (unsigned long)t, w, what);
}

void run(const Mix& mix, uint32_t seed, uint64_t cycles, uint64_t cover[4]) {
  VerilatedContext ctx;
  VVX_tcu_groups_top dut(&ctx);
  std::mt19937 rng(seed);
  auto pct = [&](int p) { return int(rng() % 100) < p; };
  auto tick = [&]() { dut.clk = 1; dut.eval(); ctx.timeInc(1); dut.clk = 0; dut.eval(); ctx.timeInc(1); };

  dut.clk = 0; dut.reset = 1;
  dut.grp_valid = dut.done_valid = dut.wait_valid = 0;
  for (int i = 0; i < 4; ++i) tick();
  dut.reset = 0; dut.eval();

  const uint32_t nw = dut.num_warps;
  std::vector<Warp> warps(nw);
  uint64_t releases = 0;

  for (uint64_t t = 0; t < cycles || [&]{ for (auto& w : warps) if (w.waiting) return true; return false; }(); ++t) {
    if (t > cycles + 100000) { printf("ERROR a warp is never released\n"); ++errors; break; }
    // What the module shows in this cycle.
    if (dut.unlock_valid) {
      uint32_t w = dut.unlock_wis;
      ++checks; ++releases;
      if (w >= nw || !warps[w].waiting) {
        fail("released without a wait", t, w);
      } else {
        auto& wp = warps[w];
        if (wp.ready_at == 0 || t < wp.ready_at) fail("released early", t, w);
        // one release per cycle: at most the other warps are in front
        uint64_t others = 0;
        for (auto& o : warps) others += (&o != &wp) && o.waiting;
        if (wp.ready_at != 0 && t > wp.ready_at + nw - 1 && others == 0) fail("released late", t, w);
        if (nw == 1 && t != wp.ready_at) fail("released in another cycle", t, w);
        cover[3] += (t == wp.ready_at);
        wp.waiting = false;
        wp.ready_at = 0;
      }
    }
    // The events of this cycle. WGMMAs issue without the module seeing it.
    for (auto& w : warps) {
      if (!w.waiting) for (int b = 0; b < mix.burst; ++b) if (pct(mix.issue) && w.issued - w.done < 255) ++w.issued;
    }
    uint32_t dw = rng() % nw, gw = pct(50) ? dw : rng() % nw, ww = rng() % nw;
    bool drain = (t >= cycles);
    bool done = warps[dw].issued != warps[dw].done && (drain || pct(mix.done));
    bool grp  = !warps[gw].waiting && !drain && pct(mix.commit);
    bool wait = !warps[ww].waiting && !(grp && gw == ww) && !drain && pct(mix.wait);
    dut.done_valid = done; dut.done_wis = dw;
    dut.grp_valid  = grp;  dut.grp_wis  = gw; dut.grp_number = uint8_t(warps[gw].issued);
    dut.wait_valid = wait; dut.wait_wis = ww;
    uint32_t n = pct(40) ? 0 : rng() % 8;
    dut.wait_n = n;
    if (grp) {
      auto& w = warps[gw];
      cover[0] += done && gw == dw && w.issued == w.done + 1;  // the boundary is reached in this cycle
      w.groups.push_back(w.issued);
      cover[1] += (w.pending() > 8);
    }
    if (done) ++warps[dw].done;
    if (wait) { warps[ww].waiting = true; warps[ww].n = n; cover[2] += (warps[ww].pending() > n); }
    // True after this cycle: compared in the next, released in the one after.
    for (auto& w : warps) {
      if (w.waiting && w.ready_at == 0 && w.pending() <= w.n) w.ready_at = t + 2;
      while (!w.groups.empty() && w.groups.front() <= w.done) w.groups.erase(w.groups.begin());
    }
    tick();
  }
  printf("%-10s seed %u: %u warps, %lu releases\n", mix.name, seed, nw, (unsigned long)releases);
  dut.final();
}

} // namespace

int main() {
  const Mix mixes[] = {
    {"steady",  3, 20, 10, 10, 1},
    {"behind", 40, 20, 20,  5, 1},
    {"ahead",   2, 90, 30, 30, 1},
    {"groups", 10, 15, 60,  4, 1},
    {"bursts",  5, 60, 10, 10, 8},
  };
  uint64_t cover[4] = {0, 0, 0, 0};
  for (auto& m : mixes) for (uint32_t s = 1; s <= 4; ++s) run(m, s, 50000, cover);
  printf("covered: %lu commits in the cycle in which their WGMMA is done, %lu with more than 8 groups open, "
         "%lu waits that wait, %lu releases in the first possible cycle\n",
         (unsigned long)cover[0], (unsigned long)cover[1], (unsigned long)cover[2], (unsigned long)cover[3]);
  for (auto c : cover) if (c < 100) { printf("ERROR a case is not covered\n"); ++errors; }
  printf("%s: %lu checks, %lu errors\n", errors ? "FAILED" : "PASSED", (unsigned long)checks, (unsigned long)errors);
  return errors ? 1 : 0;
}
