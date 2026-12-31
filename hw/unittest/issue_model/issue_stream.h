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

// The instruction streams, the units' stalls and the log that the RTL issue stage
// (main.cpp) and the SimX core (simx_main.cpp) share. All times are cycles of the
// RTL bench. Nothing here depends on what a model does: an instruction is offered at a
// given cycle, a unit accepts or not as a function of the cycle. Only a result comes
// back a given time after the unit took the instruction.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace issue_model {

enum Unit { ALU, LSU, SFU, FPU, TCU, UNITS }; // VX_gpu_pkg's EX_*
static const char* const UNIT_NAME[UNITS] = {"ALU", "LSU", "SFU", "FPU", "TCU"};
constexpr uint32_t SLICES = 4;

struct Op {
  uint32_t tag, unit;
  bool lock, unlock, conflict;
  uint32_t rs, rd;     // register it waits for, register it writes; 0: none
  uint32_t latency;    // from the unit's acceptance to the writeback
  uint64_t at;         // offered from this cycle on
};

struct Case {
  std::string name;
  std::vector<std::vector<Op>> warps; // by warp id: slice = id % SLICES
  uint32_t seed = 0;
  uint32_t open[UNITS] = {100, 100, 100, 100, 100}; // percent of the time a unit accepts
  uint32_t scale = 0;                               // log2 of the stalls' granularity
  uint64_t stop_from[UNITS] = {}, stop_to[UNITS] = {}; // a unit accepts nothing in this interval
  bool sequences = false;
  uint32_t fill = UNITS;   // unit whose queue must fill to its last place in the interval,
  uint64_t again = 0;      // which comes a second time so many cycles later
  uint32_t third = UNITS;  // unit that must keep its rate while two others stand still
  uint32_t rate = UNITS;   // unit that all independent instructions are for
  uint32_t tags = 0;

  bool ready(uint32_t unit, uint32_t block, uint64_t cycle) const {
    if (cycle >= stop_from[unit] && cycle < stop_to[unit]) return false;
    if (unit == fill && cycle >= stop_from[unit] + again && cycle < stop_to[unit] + again) return false;
    if (open[unit] >= 100) return true;
    auto roll = [&](uint64_t slot, uint32_t salt) {
      uint64_t x = (uint64_t(seed) << 40) ^ (uint64_t(unit) << 36) ^ (uint64_t(block) << 32) ^ (slot * 0x9e3779b97f4a7c15ull) ^ (uint64_t(salt) << 20);
      x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; x ^= x >> 31;
      return uint32_t(x % 100);
    };
    return roll(cycle >> scale, 1) < open[unit];
  }

  void add(uint32_t warp, uint32_t unit, uint32_t len, uint64_t at, bool conflict = false,
           uint32_t rs = 0, uint32_t rd = 0, uint32_t latency = 0) {
    for (uint32_t i = 0; i < len; ++i)
      warps[warp].push_back({++tags, unit, i == 0, i == len - 1, conflict, rs, rd, latency, at});
    sequences |= (len > 1);
  }
};

// Results of a slice come back one per cycle, the earliest due first.
struct Result { uint32_t warp, rd, tag; };
using Results = std::multimap<uint64_t, Result>;

struct Log {
  std::map<uint32_t, uint64_t> issue;               // tag -> cycle
  std::map<uint32_t, std::vector<uint64_t>> accept; // tag -> cycle of every packet
};

inline std::vector<Case> cases(uint32_t warps, uint32_t rounds) {
  std::vector<Case> out;
  auto start = [&](std::string name, uint32_t seed = 0) -> Case& {
    out.emplace_back();
    out.back().name = name;
    out.back().seed = seed;
    out.back().warps.resize(warps);
    return out.back();
  };
  const uint32_t per_slice = warps / SLICES;

  // One instruction at a time, then one that waits for its result: the constants
  // between the two models' cycle counts. Everything after this uses them.
  {
    auto& c = start("calibrate");
    for (uint32_t u = 0; u < UNITS; ++u) {
      c.add(0, u, 1, 100 + 200 * u, false, 0, 20, 30);
      c.add(0, ALU, 1, 101 + 200 * u, false, 20);
    }
  }
  // Independent instructions of all warps of all slices for one unit.
  for (uint32_t u = 0; u < UNITS; ++u) {
    auto& c = start(std::string("rate-") + UNIT_NAME[u]);
    c.rate = u;
    for (uint32_t i = 0; i < 100 * warps; ++i) c.add(i % warps, u, 1, 50);
  }
  // One unit stops, then a second one while a third goes on at its full rate; later the
  // first unit is alone and stops again, so that a credit lost or won in the first round
  // shows in the second.
  for (uint32_t u = 0; u < UNITS; ++u) {
    for (uint32_t v = 0; v < UNITS; ++v) {
      if (v == u) continue;
      auto& c = start(std::string("stop-") + UNIT_NAME[u] + "-" + UNIT_NAME[v], u * UNITS + v);
      c.fill = u;
      c.stop_from[u] = 400;
      c.stop_to[u] = 2400;
      c.again = 2200;
      c.stop_from[v] = 600;
      c.stop_to[v] = 900;
      uint32_t other = ALU;
      for (uint32_t x : {FPU, LSU})
        if (other == u || other == v) other = x;
      // Of a slice's warps half work for the first unit, the others for the second and
      // the third, which has work left until the second runs again.
      const uint32_t rest = per_slice / 2, second = rest / 2, third = rest - second;
      for (uint32_t w = 0; w < warps; ++w) {
        uint32_t k = w / SLICES;
        if (k % 2 == 0)
          for (uint32_t i = 0; i < 1000 / rest; ++i) c.add(w, u, 1, 50);
        else if (k / 2 < second)
          for (uint32_t i = 0; i < 600 / second; ++i) c.add(w, v, 1, 50);
        else
          for (uint32_t i = 0; i < 1000 / third; ++i) c.add(w, other, 1, 50);
      }
      c.third = other;
    }
  }
  // A sequence longer than the whole way behind a unit that stands still: the way fills
  // up to the issue, then drains.
  for (uint32_t u = 0; u < UNITS; ++u) {
    auto& c = start(std::string("long-") + UNIT_NAME[u]);
    c.stop_to[u] = 400;
    for (uint32_t w = 0; w < warps; ++w) c.add(w, u, 64, 50);
  }
  // Mixes. Offered faster than, about as fast as, and slower than the issue.
  for (uint32_t r = 0; r < rounds; ++r) {
    std::mt19937 rng(1000 + r);
    auto pct = [&](uint32_t p) { return rng() % 100 < p; };
    const uint32_t kind = r % 4; // 0: singles, 1: sequences too, 2: results waited for, 3: both
    static const char* const KIND[4] = {"mix", "mix-seq", "mix-dep", "mix-seq-dep"};
    auto& c = start(std::string(KIND[kind]) + "-" + std::to_string(r), r);
    static const uint32_t OPEN[4] = {100, 85, 50, 25};
    c.scale = (r / 4) % 3 * 2;
    for (uint32_t u = 0; u < UNITS; ++u) c.open[u] = OPEN[(r / 4 + (pct(50) ? u : 0)) % 4];
    const uint32_t gap = (r / 16) % 3 * (per_slice * 2);
    const uint32_t favourite = rng() % UNITS;
    for (uint32_t w = 0; w < warps; ++w) {
      uint64_t at = 50;
      for (uint32_t i = 0; i < 60; ++i) {
        if (gap) at += rng() % gap;
        if (pct(3)) at += rng() % 200;
        uint32_t unit = pct(40) ? favourite : rng() % UNITS;
        uint32_t len = ((kind & 1) && pct(20)) ? 2 + rng() % 16 : 1;
        uint32_t rs = 0, rd = 0, latency = 0;
        if ((kind & 2) && len == 1) {
          if (pct(50)) rs = 16 + rng() % 8;
          if (pct(50)) { rd = 16 + rng() % 8; latency = pct(10) ? 200 : 2 + rng() % 30; }
        }
        c.add(w, unit, len, at, pct(20), rs, rd, latency);
      }
    }
  }
  return out;
}

} // namespace issue_model
