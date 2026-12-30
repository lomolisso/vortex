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

#include "vl_simulator.h"
#include "Vram_bench.h"
#include <cstdlib>
#include <iostream>
#include <vector>

#ifndef TRACE_START_TIME
#define TRACE_START_TIME 0ull
#endif

#ifndef TRACE_STOP_TIME
#define TRACE_STOP_TIME -1ull
#endif

static uint64_t timestamp = 0;
static bool trace_enabled = false;
static uint64_t trace_start_time = TRACE_START_TIME;
static uint64_t trace_stop_time  = TRACE_STOP_TIME;

double sc_time_stamp() {
  return timestamp;
}

static vl_simulator<Vram_bench> sim;
static const int RAMS   = sizeof(sim->reads) / sizeof(uint32_t);
static const int QUEUES = sizeof(sim->compared) / sizeof(uint32_t);
static int failures = 0;

static void cycles(int n) {
  timestamp = sim.step(timestamp, 2 * n);
}

static void check(bool ok, const char* what, int which, uint32_t value) {
  if (!ok) {
    std::cout << "FAILED: " << what << " of number " << which << " in ram_bench.sv (counted from 0): " << value << std::endl;
    ++failures;
  }
}

static uint32_t rng() {
  static uint32_t s = 0x1234567;
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

// The bench's own view of both queues, to push and pop only when allowed.
static int held[2];
static const int depth[2] = {128, 256};

static void traffic(const bool push[2], const bool pop[2]) {
  int pu = 0, po = 0;
  for (int q = 0; q < 2; ++q) {
    // A full queue takes a push only beside a pop. A push and a pop of an empty one cancel.
    bool o = pop[q] && (held[q] != 0 || push[q]);
    bool u = push[q] && (held[q] != depth[q] || o);
    held[q] += u - o;
    pu |= u << q;
    po |= o << q;
  }
  sim->push = pu;
  sim->pop  = po;
  cycles(1);
}

static void queue_traffic() {
  // every pattern from every fill level
  const int fills[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 60, 100, 126, 127, 128};
  const int periods[] = {1, 2, 3, 4, 7, 0};
  for (int from_full = 0; from_full < 2; ++from_full)
  for (int fill : fills)
  for (int pu : periods)
  for (int po : periods)
  for (int shift = 0; shift < 2; ++shift) {
    const int goal[2] = {fill, (fill > 12) ? 2 * fill : fill};
    for (bool there : {false, true}) {
      for (;;) {
        bool push[2], pop[2], done = true;
        for (int q = 0; q < 2; ++q) {
          int to = there ? goal[q] : from_full * depth[q];
          push[q] = held[q] < to;
          pop[q]  = held[q] > to;
          done &= held[q] == to;
        }
        if (done)
          break;
        traffic(push, pop);
      }
    }
    for (int t = 0; t < 150; ++t) {
      bool u = pu && (t + shift) % pu == 0, o = po && t % po == 0;
      const bool push[2] = {u, u}, pop[2] = {o, o};
      traffic(push, pop);
    }
  }
  // random, with the balance of pushes and pops changing
  for (int phase = 0; phase < 200; ++phase) {
    uint32_t a[2] = {rng() % 9, rng() % 9}, b[2] = {rng() % 9, rng() % 9};
    for (int t = 0; t < 1000; ++t) {
      const bool push[2] = {rng() % 8 < a[0], rng() % 8 < a[1]}, pop[2] = {rng() % 8 < b[0], rng() % 8 < b[1]};
      traffic(push, pop);
    }
  }
  sim->push = 0;
  sim->pop = 0;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  enum { FILL, RANDOM, NEAR, RATE, SPARSE };

  sim->mode = FILL;
  sim->push = 0;
  sim->pop  = 0;
  timestamp = sim.reset(0);
  cycles(2100); // 1000 words at interval 2
  for (int mode : {(int)RANDOM, (int)NEAR, (int)SPARSE, (int)RANDOM, (int)NEAR}) {
    sim->mode = mode;
    cycles(20000);
  }

  sim->mode = RATE;
  cycles(4);
  std::vector<uint32_t> reads(RAMS), writes(RAMS);
  for (int i = 0; i < RAMS; ++i) {
    reads[i]  = sim->reads[i];
    writes[i] = sim->writes[i];
  }
  const uint32_t window = 1000;
  cycles(window);
  for (int i = 0; i < RAMS; ++i) {
    bool one_port = (sim->one_port >> i) & 1;
    uint32_t r = sim->reads[i] - reads[i], w = sim->writes[i] - writes[i];
    check(r == window / sim->interval[i], "reads per 1000 cycles", i, r);
    check(w == (one_port ? 0 : window / sim->interval[i]), "writes per 1000 cycles", i, w);
    check(one_port || sim->hits[i] > 300, "collisions seen", i, sim->hits[i]);
    check(sim->ram_errors[i] == 0, "wrong reads", i, sim->ram_errors[i]);
  }
  std::cout << RAMS << " memories checked" << std::endl;

  sim->mode = SPARSE;
  queue_traffic();
  for (int i = 0; i < QUEUES; ++i) {
    check(sim->queue_errors[i] == 0, "wrong queue cycles", i, sim->queue_errors[i]);
    check(sim->compared[i] > 100000, "compared queue cycles", i, sim->compared[i]);
  }
  std::cout << QUEUES << " queues checked, " << sim->compared[0] << " cycles each" << std::endl;

  std::cout << (failures ? "FAILED" : "PASSED") << std::endl;
  return failures ? 1 : 0;
}
