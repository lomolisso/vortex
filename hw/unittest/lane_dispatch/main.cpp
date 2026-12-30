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

// VX_lane_dispatch testbench. Instructions enter on every issue slot and leave
// as packets of NUM_LANES threads. Each instruction must come out once, whole,
// in its slot's order, with its own operands, as one packet per group of lanes
// that has an active thread, its packets back to back. The patterns differ in
// which groups are active: an instruction whose first packet is also its last,
// followed at once by the next one, is the case that once lost instructions.

#include "vl_simulator.h"
#include "VVX_lane_dispatch_top.h"
#include "VX_config.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>

constexpr uint32_t SLOTS   = VX_CFG_ISSUE_WIDTH;
constexpr uint32_t BLOCKS  = BLOCK_SIZE;
constexpr uint32_t LANES   = NUM_LANES;
constexpr uint32_t THREADS = VX_CFG_NUM_THREADS;
constexpr uint32_t PACKETS = THREADS / LANES;
constexpr uint32_t ALL     = ~0u >> (32 - THREADS);
constexpr uint32_t GROUP   = ~0u >> (32 - LANES);
constexpr uint32_t DRAIN   = 1000; // cycles without a packet before the run counts as stuck

struct Instr {
  uint32_t tag;
  uint32_t tmask;
};

enum class Mask { Full, OneThread, FirstGroup, LastGroup, Random };

struct Pattern {
  const char* name;
  Mask mask;
  uint32_t valid_pct;
  uint32_t ready_pct;
};

static uint32_t make_mask(Mask kind, std::mt19937& rng) {
  switch (kind) {
  case Mask::Full:       return ALL;
  case Mask::OneThread:  return 1u << (rng() % THREADS);
  case Mask::FirstGroup: return GROUP;
  case Mask::LastGroup:  return GROUP << ((PACKETS - 1) * LANES);
  case Mask::Random:     break;
  }
  uint32_t mask = 0;
  while (mask == 0) {
    for (uint32_t p = 0; p < PACKETS; ++p) {
      if (rng() % 2) {
        mask |= (rng() & GROUP) << (p * LANES);
      }
    }
  }
  return mask;
}

static bool run(const Pattern& pat, uint32_t count, uint32_t seed) {
  vl_simulator<VVX_lane_dispatch_top> top;
  std::mt19937 rng(seed);
  uint64_t ticks = 0;

  std::deque<Instr> source[SLOTS], expected[SLOTS];
  uint32_t next_tag = 1;
  for (uint32_t i = 0; i < count; ++i) {
    for (uint32_t s = 0; s < SLOTS; ++s) {
      Instr instr{next_tag++, make_mask(pat.mask, rng)};
      source[s].push_back(instr);
      expected[s].push_back(instr);
    }
  }

  top->clk = 0;
  top->in_valid = 0;
  top->out_ready = 0;
  ticks = top.reset(ticks);

  bool offered[SLOTS] = {};
  uint32_t open_tag[BLOCKS] = {}; // instruction whose packets are on their way
  uint32_t done_mask[SLOTS] = {};
  uint32_t remaining = SLOTS * count;
  uint32_t idle = 0;
  uint64_t cycles = 0, packets = 0;

  while (remaining != 0) {
    uint32_t valid = 0;
    for (uint32_t s = 0; s < SLOTS; ++s) {
      offered[s] = !source[s].empty() && (offered[s] || rng() % 100 < pat.valid_pct);
      top->in_tag[s]   = offered[s] ? source[s].front().tag : 0xdead00;
      top->in_tmask[s] = offered[s] ? source[s].front().tmask : ALL;
      valid |= uint32_t(offered[s]) << s;
    }
    uint32_t ready = 0;
    for (uint32_t b = 0; b < BLOCKS; ++b) {
      ready |= uint32_t(rng() % 100 < pat.ready_pct) << b;
    }
    top->in_valid = valid;
    top->out_ready = ready;
    top->eval();

    ++idle;
    for (uint32_t b = 0; b < BLOCKS; ++b) {
      if (!((top->out_valid & ready) >> b & 1))
        continue;
      idle = 0;
      ++packets;
      uint32_t tag = top->out_tag[b], mask = top->out_tmask[b];
      uint32_t s = top->out_wid[b] % SLOTS;
      bool sop = top->out_sop >> b & 1, eop = top->out_eop >> b & 1;
      if (s % BLOCKS != b || expected[s].empty()) {
        std::printf("  cycle %" PRIu64 ": block %u: unexpected packet of slot %u, tag %u\n", cycles, b, s, tag);
        return false;
      }
      const Instr& want = expected[s].front();
      if (tag != want.tag) {
        std::printf("  cycle %" PRIu64 ": block %u: slot %u: instruction %u came out, %u was next\n",
                    cycles, b, s, tag, want.tag);
        return false;
      }
      if (!(top->out_data_ok >> b & 1)) {
        std::printf("  cycle %" PRIu64 ": block %u: instruction %u has another one's operands\n", cycles, b, tag);
        return false;
      }
      if (open_tag[b] != (sop ? 0 : tag)) {
        std::printf("  cycle %" PRIu64 ": block %u: instruction %u sop=%d inside instruction %u\n",
                    cycles, b, tag, sop, open_tag[b]);
        return false;
      }
      if (mask == 0 || (mask & ~want.tmask) || (mask & done_mask[s])) {
        std::printf("  cycle %" PRIu64 ": block %u: instruction %u: threads %08x of %08x, sent before %08x\n",
                    cycles, b, tag, mask, want.tmask, done_mask[s]);
        return false;
      }
      done_mask[s] |= mask;
      if (eop != (done_mask[s] == want.tmask)) {
        std::printf("  cycle %" PRIu64 ": block %u: instruction %u: eop=%d with threads %08x of %08x sent\n",
                    cycles, b, tag, eop, done_mask[s], want.tmask);
        return false;
      }
      open_tag[b] = eop ? 0 : tag;
      if (eop) {
        done_mask[s] = 0;
        expected[s].pop_front();
        --remaining;
      }
    }
    if (idle > DRAIN) {
      std::printf("  %u instruction(s) never came out\n", remaining);
      return false;
    }

    uint32_t taken = valid & top->in_ready;
    ticks = top.step(ticks, 2);
    for (uint32_t s = 0; s < SLOTS; ++s) {
      if (taken >> s & 1) {
        source[s].pop_front();
        offered[s] = false;
      }
    }
    ++cycles;
  }
  std::printf("  %s: %u instructions, %" PRIu64 " packets, %.2f packets per cycle and block\n",
              pat.name, SLOTS * count, packets, double(packets) / double(cycles) / BLOCKS);
  return true;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  std::printf("lane_dispatch: %u threads, %u lanes, %u slots, %u blocks\n", THREADS, LANES, SLOTS, BLOCKS);
  static const Pattern patterns[] = {
    {"full warps",              Mask::Full,       100, 100},
    {"one thread",              Mask::OneThread,  100, 100},
    {"first group only",        Mask::FirstGroup, 100, 100},
    {"last group only",         Mask::LastGroup,  100, 100},
    {"random",                  Mask::Random,     100, 100},
    {"random, gaps",            Mask::Random,      40, 100},
    {"random, stalls",          Mask::Random,     100,  40},
    {"random, gaps and stalls", Mask::Random,      50,  50},
    {"one thread, stalls",      Mask::OneThread,  100,  40},
  };
  uint32_t failed = 0, seed = 1;
  for (auto& pat : patterns) {
    if (!run(pat, 2000, seed++)) {
      std::printf("  %s: FAILED\n", pat.name);
      ++failed;
    }
  }
  if (failed != 0) {
    std::printf("FAILED: %u pattern(s)\n", failed);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
