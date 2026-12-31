// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// Lockstep check of SimX's arbiters (sim/simx/arbiter.h) against VX_stream_arb:
// both see the same random requests and output stalls, and must move the same
// packets in every cycle. Requests stay up until they are served, except for a
// small share that is withdrawn.

#include "vl_simulator.h"
#include "VVX_stream_arb_model_top.h"
#include <arbiter.h>
#include <cstdio>
#include <random>
#include <vector>

using vortex::ArbiterType;

double sc_time_stamp() { return 0; }
bool   sim_trace_enabled() { return false; }
void   sim_trace_enable(bool) {}

namespace {
struct Shape { ArbiterType type; uint32_t I, O; };
const Shape kShapes[] = {
  {ArbiterType::RoundRobin, 2, 1}, {ArbiterType::RoundRobin, 3, 1}, {ArbiterType::RoundRobin, 4, 1},
  {ArbiterType::RoundRobin, 7, 1}, {ArbiterType::RoundRobin, 12, 1}, {ArbiterType::RoundRobin, 4, 2},
  {ArbiterType::RoundRobin, 8, 2}, {ArbiterType::RoundRobin, 5, 2}, {ArbiterType::RoundRobin, 6, 3},
  {ArbiterType::RoundRobin, 16, 4}, {ArbiterType::Priority, 4, 1}, {ArbiterType::Priority, 8, 2},
  {ArbiterType::GTO, 8, 1}, {ArbiterType::GTO, 16, 1},
};
constexpr uint32_t kNumShapes = sizeof(kShapes) / sizeof(kShapes[0]);
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  vl_simulator<VVX_stream_arb_model_top> sim;
  std::mt19937 rng(1);
  constexpr uint32_t kCycles = 200000;

  std::vector<vortex::StreamArbiter> model;
  for (auto& s : kShapes)
    model.emplace_back(s.type, s.I, s.O);

  uint32_t valid[kNumShapes] = {}, taken[kNumShapes] = {};
  uint64_t moved[kNumShapes] = {}, wrong[kNumShapes] = {}, contested[kNumShapes] = {};
  for (uint32_t c = 0; c < kNumShapes; ++c) {
    sim->valid_in[c] = 0;
    sim->ready_out[c] = 0;
  }
  uint64_t tick = sim.reset(0);

  for (uint32_t cycle = 0; cycle < kCycles; ++cycle) {
    // phases of light and heavy load, with free and with mostly blocked outputs
    const uint32_t load  = (cycle >> 10) & 3;
    const uint32_t stall = (cycle >> 12) & 3;
    for (uint32_t c = 0; c < kNumShapes; ++c) {
      for (uint32_t i = 0; i < kShapes[c].I; ++i) {
        if (rng() % 8 <= 2 * load) valid[c] |= 1u << i;
        if (rng() % 64 == 0) valid[c] &= ~(1u << i);
      }
      uint32_t ready = 0;
      for (uint32_t o = 0; o < kShapes[c].O; ++o)
        ready |= uint32_t(rng() % 4 >= stall) << o;
      sim->valid_in[c] = valid[c];
      sim->ready_out[c] = ready;
    }
    sim->eval();
    for (uint32_t c = 0; c < kNumShapes; ++c) {
      const uint32_t ready = sim->ready_out[c];
      const uint32_t rtl = valid[c] & sim->ready_in[c];
      uint32_t simx = 0;
      model[c].arbitrate(
        [&](uint32_t i) { return ((valid[c] >> i) & 1) != 0; },
        [&](uint32_t o) { return ((ready >> o) & 1) != 0; },
        [&](uint32_t i, uint32_t) { simx |= 1u << i; });
      if (rtl != simx) {
        if (wrong[c]++ == 0)
          std::printf("shape %u: cycle %u, valid 0x%x ready 0x%x: the RTL moves 0x%x, SimX 0x%x\n",
                      c, cycle, valid[c], ready, rtl, simx);
      }
      moved[c] += __builtin_popcount(rtl);
      contested[c] += (rtl != 0) && (valid[c] != rtl);
      taken[c] = rtl;
    }
    tick = sim.step(tick, 2);
    // the inputs change only after the clock edge that took them
    for (uint32_t c = 0; c < kNumShapes; ++c)
      valid[c] &= ~taken[c];
  }

  bool ok = true;
  for (uint32_t c = 0; c < kNumShapes; ++c) {
    std::printf("shape %2u: %2u to %u, moved %lu, with others waiting in %lu cycles, wrong cycles %lu\n",
                c, kShapes[c].I, kShapes[c].O, (unsigned long)moved[c], (unsigned long)contested[c], (unsigned long)wrong[c]);
    ok &= (wrong[c] == 0) && (contested[c] != 0);
  }
  std::printf("%s\n", ok ? "PASSED!" : "FAILED!");
  return ok ? 0 : 1;
}
