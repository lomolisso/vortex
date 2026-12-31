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
// The hub (VX_hub.sv) with the lanes of all slices: random reads and writes,
// at most VX_CFG_L2_SLICE_IOS open per slice, with stalls at every side. Each
// request gets exactly its answers, a read the bytes that memory had, and the
// memory bus never waits for a slice.

#include "VVX_hub_top.h"
#include "twin.h"

#include <VX_config.h>
#include <verilated.h>
#include <vl_simulator.h>

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <random>
#include <vector>

double sc_time_stamp() { return 0; }

namespace {

constexpr uint32_t LANES   = VX_CFG_NUM_SLICES;
constexpr uint32_t IOS     = VX_CFG_L2_SLICE_IOS;
constexpr uint32_t BLOCKS  = 128 / VX_CFG_L2_SLICE_MEM_BYTES;
constexpr uint32_t SECTORS = 4 / BLOCKS;

struct Env {
  const char* name;
  uint32_t load, bus_stall, back_stall, rsp_stall;   // percent
  uint32_t stopped;                                  // slices that take no answer for the first half
};

struct Open {
  bool     used = false, write = false;
  uint32_t smask = 0, line = 0;
};

struct Flit { bool head, tail, write; uint32_t smask, line, index; uint64_t word; };

struct Back { uint32_t tag; uint64_t word; };

uint32_t errors = 0;
uint64_t checks = 0;

void check(bool ok, const char* what, uint64_t cycle) {
  ++checks;
  if (!ok && ++errors <= 20)
    std::printf("ERROR at %lu: %s\n", (unsigned long)cycle, what);
}

// A block of equal words, as run() uses it.
template <typename T>
void put_words(T& wide, uint64_t word) {
  for (uint32_t k = 0; k < VX_CFG_L2_SLICE_MEM_BYTES / 4; ++k)
    wide[k] = uint32_t(word >> (32 * (k & 1)));
}

template <typename T>
bool same_words(const T& wide, uint64_t word) {
  for (uint32_t k = 0; k < VX_CFG_L2_SLICE_MEM_BYTES / 4; ++k) {
    if (wide[k] != uint32_t(word >> (32 * (k & 1))))
      return false;
  }
  return true;
}

template <typename T>
uint64_t first_word(const T& wide) { return (uint64_t(wide[1]) << 32) | wide[0]; }

uint32_t block_mask(uint32_t b) { return ((1u << SECTORS) - 1) << (b * SECTORS); }

void run(const Env& env, uint32_t cycles, uint32_t seed) {
  vl_simulator<VVX_hub_top> sim;
  std::mt19937_64 rng(seed);
  auto chance = [&](uint32_t p) { return rng() % 100 < p; };

  std::map<uint64_t, uint64_t> mem;                 // by block
  std::vector<std::vector<Open>> open(LANES, std::vector<Open>(IOS));
  std::vector<std::deque<Flit>> out(LANES);
  std::vector<Back> back;
  int offer = -1;
  uint64_t requests = 0, answers = 0, waits = 0, longest = 0;

  sim->req_valid = 0;
  sim->rsp_ready = 0;
  sim->bus_ready = 0;
  sim->back_valid = 0;
  sim.reset(0);

  bool bus_held = false;
  uint64_t held_block = 0, held_tag = 0;

  uint64_t now = 0, moved = 0;
  for (;; ++now) {
    bool feed = now < cycles;
    uint64_t busy = 0;
    // New packets: the slice's line is its own, so a read's value is known.
    for (uint32_t i = 0; i < LANES; ++i) {
      for (uint32_t e = 0; e < IOS; ++e) {
        busy += open[i][e].used;
        if (!feed || open[i][e].used || out[i].size() >= 2 * BLOCKS || !chance(env.load))
          continue;
        auto& o = open[i][e];
        o.used  = true;
        o.write = rng() & 1;
        o.smask = 1 + rng() % 15;
        o.line  = (0x100 + i * IOS + e) * 8 + rng() % 8;
        ++requests;
        ++busy;
        if (!o.write) {
          out[i].push_back({true, true, false, o.smask, o.line, e, 0});
          continue;
        }
        bool head = true;
        for (uint32_t b = 0; b < BLOCKS; ++b) {
          if ((o.smask & block_mask(b)) == 0)
            continue;
          bool tail = (o.smask >> ((b + 1) * SECTORS)) == 0;
          out[i].push_back({head, tail, true, o.smask, o.line, e, (uint64_t(rng()) & ~uint64_t(0xff)) | b});
          head = false;
        }
      }
    }
    if (!feed && busy == 0)
      break;
    if (now - moved > 20000) {
      check(false, "nothing moves", now);
      break;
    }

    uint64_t valid = 0, ready = 0;
    for (uint32_t i = 0; i < LANES; ++i) {
      if (!out[i].empty()) {
        const auto& f = out[i].front();
        valid |= uint64_t(1) << i;
        auto put = [&](auto& bits, bool v) { bits = (bits & ~(uint64_t(1) << i)) | (uint64_t(v) << i); };
        put(sim->req_head, f.head);
        put(sim->req_tail, f.tail);
        put(sim->req_write, f.write);
        sim->req_smask[i]  = f.smask;
        sim->req_line[i]   = f.line;
        sim->req_index[i]  = f.index;
        put_words(sim->req_block[i], f.word);
        sim->req_byteen[i] = ~uint64_t(0);
      }
      bool stopped = i < env.stopped && now < cycles / 2;
      ready |= uint64_t(!stopped && !chance(env.rsp_stall)) << i;
    }
    sim->req_valid = valid;
    sim->rsp_ready = ready;
    sim->bus_ready = !chance(env.bus_stall);
    if (offer < 0 && !back.empty() && !chance(env.back_stall))
      offer = rng() % back.size();
    sim->back_valid = (offer >= 0);
    if (offer >= 0) {
      sim->back_tag  = back[offer].tag;
      put_words(sim->back_block, back[offer].word);
    }
    sim->eval();

    for (uint32_t i = 0; i < LANES; ++i) {
      if (((valid >> i) & 1) && ((sim->req_ready >> i) & 1)) {
        out[i].pop_front();
        moved = now;
      }
      if (((sim->rsp_valid >> i) & 1) && ((ready >> i) & 1)) {
        moved = now;
        ++answers;
        uint32_t tag = sim->rsp_tag[i], e = tag >> 2;
        check((tag & 3) == 2 && e < IOS, "an answer's tag", now);
        auto& o = open[i][e % IOS];
        check(o.used, "an answer nobody waits for", now);
        bool ack = (sim->rsp_ack >> i) & 1;
        check(ack == o.write, "the kind of an answer", now);
        if (ack) {
          o.used = false;
          continue;
        }
        uint32_t smask = sim->rsp_smask[i];
        uint32_t b = 0;
        while (b < BLOCKS && (smask & block_mask(b)) == 0)
          ++b;
        check(b < BLOCKS && smask == (o.smask & block_mask(b)), "the sectors of an answer", now);
        auto it = mem.find(uint64_t(o.line) * BLOCKS + b);
        check(same_words(sim->rsp_block[i], it == mem.end() ? 0 : it->second), "the bytes of a read", now);
        o.smask &= ~smask;
        o.used = (o.smask != 0);
      }
    }

    if (bus_held)
      check(sim->bus_valid && sim->bus_addr == held_block && sim->bus_tag == held_tag, "a request on the bus stays", now);
    bus_held   = sim->bus_valid && !sim->bus_ready;
    held_block = sim->bus_addr;
    held_tag   = sim->bus_tag;
    if (sim->back_valid) {
      waits = sim->back_ready ? 0 : waits + 1;
      longest = std::max(longest, waits);
      // Answers of memory and ACKs take turns, nothing else is before them.
      check(waits <= 1, "memory waits for the hub", now);
      if (sim->back_ready) {
        back.erase(back.begin() + offer);
        offer = -1;
        moved = now;
      }
    }
    if (sim->bus_valid && sim->bus_ready) {
      moved = now;
      if (sim->bus_write)
        mem[sim->bus_addr] = first_word(sim->bus_block);
      else
        back.push_back({uint32_t(sim->bus_tag), mem.count(sim->bus_addr) ? mem[sim->bus_addr] : 0});
    }
    sim.step(0, 2);
  }
  check(back.empty(), "answers left", now);
  check(requests != 0 && answers >= requests, "nothing was tested", now);
  std::printf("%-10s %8lu requests, %8lu answers, %8lu cycles, the bus waited at most %lu, %u errors\n", env.name,
              (unsigned long)requests, (unsigned long)answers, (unsigned long)now, (unsigned long)longest, errors);
}

template <typename T>
twin::Block block_of(const T& wide) {
  twin::Block d;
  for (uint32_t b = 0; b < twin::BYTES; ++b)
    d[b] = uint8_t(wide[b / 4] >> (8 * (b % 4)));
  return d;
}

template <typename T>
void put_block(T& wide, const twin::Block& d) {
  for (uint32_t k = 0; k < twin::BYTES / 4; ++k)
    wide[k] = d[4 * k] | (d[4 * k + 1] << 8) | (d[4 * k + 2] << 16) | (uint32_t(d[4 * k + 3]) << 24);
}

void run_rtl(twin::Loop& loop) {
  vl_simulator<VVX_hub_top> sim;
  sim->req_valid  = 0;
  sim->rsp_ready  = 0;
  sim->bus_ready  = 0;
  sim->back_valid = 0;
  sim.reset(0);
  for (uint64_t now = 0; loop.drive(now); ++now) {
    uint64_t valid = 0, head = 0, tail = 0, write = 0, ready = 0;
    for (uint32_t i = 0; i < LANES; ++i) {
      ready |= uint64_t(loop.rsp_ready(i)) << i;
      const auto* f = loop.offer(i);
      if (f == nullptr)
        continue;
      valid |= uint64_t(1) << i;
      head  |= uint64_t(f->head) << i;
      tail  |= uint64_t(f->tail) << i;
      write |= uint64_t(f->write) << i;
      sim->req_smask[i]  = f->smask;
      sim->req_line[i]   = f->line;
      sim->req_index[i]  = f->index;
      sim->req_byteen[i] = f->bytes;
      put_block(sim->req_block[i], f->data);
    }
    sim->req_valid  = valid;
    sim->req_head   = head;
    sim->req_tail   = tail;
    sim->req_write  = write;
    sim->rsp_ready  = ready;
    sim->bus_ready  = loop.bus_ready();
    sim->back_valid = (loop.back() != nullptr);
    if (loop.back()) {
      sim->back_tag = loop.back()->tag;
      put_block(sim->back_block, loop.back()->data);
    }
    sim->eval();
    for (uint32_t i = 0; i < LANES; ++i) {
      if ((valid & sim->req_ready) >> i & 1)
        loop.flit_taken(i);
    }
    const bool back = sim->back_valid && sim->back_ready;
    if (sim->bus_valid && sim->bus_ready)
      loop.bus({bool(sim->bus_write), bool(sim->bus_io), sim->bus_addr, block_of(sim->bus_block), sim->bus_byteen}, sim->bus_tag);
    if (back)
      loop.back_taken();
    for (uint32_t i = 0; i < LANES; ++i) {
      if ((ready & sim->rsp_valid) >> i & 1)
        loop.answer(i, {bool((sim->rsp_ack >> i) & 1), sim->rsp_smask[i], sim->rsp_tag[i], block_of(sim->rsp_block[i])});
    }
    sim.step(0, 2);
  }
  loop.finish();
}

void lockstep(const twin::Env& env, uint32_t cycles, uint32_t seed) {
  twin::Loop rtl("RTL", env, cycles, seed), simx("SimX", env, cycles, seed);
  run_rtl(rtl);
  twin::run_simx(simx);
  checks += rtl.checks + simx.checks;
  errors += rtl.errors + simx.errors;
  uint64_t n = 0;
  while (n < rtl.log.size() && n < simx.log.size() && rtl.log[n] == simx.log[n])
    ++n;
  checks += n;
  const bool equal = (n == rtl.log.size() && n == simx.log.size());
  std::printf("%-10s %8lu requests, %8lu answers in the RTL and %8lu in SimX, %lu events %s, %u errors\n", env.name,
              (unsigned long)rtl.requests, (unsigned long)rtl.answers, (unsigned long)simx.answers, (unsigned long)n,
              equal ? "equal in both" : "equal before they part", errors);
  if (equal)
    return;
  ++errors;
  for (uint64_t k = n; k < n + 3; ++k) {
    for (auto* l : {&rtl, &simx}) {
      if (k >= l->log.size())
        continue;
      const auto& e = l->log[k];
      std::printf("ERROR %s cycle %lu kind %u lane %u: %lx %lx %lx\n", l == &rtl ? "RTL " : "SimX", (unsigned long)e.cycle, e.kind, e.lane,
                  (unsigned long)e.a, (unsigned long)e.b, (unsigned long)e.c);
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  const Env envs[] = {
    {"free",     100,  0,  0,  0, 0},
    {"sparse",     2,  0,  0,  0, 0},
    {"stalls",    50, 50, 50, 50, 0},
    {"slow-bus", 100, 90, 80,  0, 0},
    {"stopped",  100,  0,  0,  0, std::max(1u, LANES / 2)},
    {"all-stop", 100,  0,  0,  0, LANES},
  };
  uint32_t seed = 1;
  for (const auto& e : envs)
    run(e, 20000, seed++);
  const twin::Env pairs[] = {
    {"free",      100,  0,  0,  1, 0, 0},
    {"sparse",      2,  0,  0, 30, 0, 0},
    {"stalls",     50, 50, 50, 10, 0, 0},
    {"slow-bus",  100, 90,  0, 20, 0, 0},
    {"far",       100,  0,  0, 200, 0, 0},
    {"stopped",   100,  0,  0,  5, std::max(1u, LANES / 2), 0},
    {"mem-stops", 100, 10, 10, 20, 0, 700},
  };
  for (const auto& e : pairs)
    lockstep(e, 20000, seed++);
  std::printf("%lu checks, %u errors\n", (unsigned long)checks, errors);
  std::printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
