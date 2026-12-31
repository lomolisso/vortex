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

// The RTL half: runs every case, checks the limits that follow from the design, and
// writes the cycle of every issue and every acceptance for the SimX half.
//
// The limits. A queue of Q instructions has Q places, and an instruction on its way to
// it has reserved one: without a uop sequence never more than Q of a slice are between
// issue and the queue's exit, and the operand path of the slice never stands still. A unit that
// stops gets exactly Q: each place is used, and the credits still count Q after the
// queue has emptied. (The gate closes at Q-1 already, so a queue that the shared SFU
// left with Q-1 stays there.) From issue to the queue's exit an instruction takes `way` cycles.
// The gate closes at Q-1 on their way, BACK cycles late: with way < Q-1 it never does
// and the rate is 1; else Q instructions go, and the next after the second of them has
// left, Q in 1 + way + BACK cycles. The SFU serves the slices in turn, one queue's Q
// instructions and one cycle for the choice of the next.
//
// A unit with fewer lanes than threads takes P packets per instruction, and the packet
// iterator in front of it (VX_nz_iterator with its output register, more than 12 threads)
// is empty for one cycle after the last: P + 1 cycles. Known loss, decisions.md 2026-12-29,
// package lsuq; the limit here only keeps it from growing. Such a unit empties its queue
// slower than the issue fills it, so the gate can close at Q-1 like the shared SFU's.

#include "VVX_issue_model_top.h"
#include "issue_stream.h"
#include <verilated.h>
#include <cstring>

using namespace issue_model;

double sc_time_stamp() { return 0; }

template <typename T> static T* words(T& s) { return &s; }
template <std::size_t N> static uint32_t* words(VlWide<N>& s) { return s.data(); }

template <typename T> static void put(T& s, uint32_t width, uint32_t i, uint32_t v) {
  auto p = reinterpret_cast<uint8_t*>(words(s));
  if (width == 1)
    p[i / 8] = uint8_t((p[i / 8] & ~(1u << (i % 8))) | ((v & 1) << (i % 8)));
  else
    memcpy(p + i * (width / 8), &v, width / 8);
}
template <typename T> static uint32_t get(T& s, uint32_t width, uint32_t i) {
  auto p = reinterpret_cast<const uint8_t*>(words(s));
  if (width == 1) return (p[i / 8] >> (i % 8)) & 1;
  uint32_t v = 0;
  memcpy(&v, p + i * (width / 8), width / 8);
  return v;
}

static uint32_t errors = 0;
static void check(bool ok, const std::string& name, const char* what, uint64_t a = 0, uint64_t b = 0) {
  if (!ok && ++errors <= 30)
    printf("ERROR: %s: %s (%lu, %lu)\n", name.c_str(), what, a, b);
}

class Bench {
public:
  Bench() : top_(&context_) {
    top_.in_valid = 0;
    top_.out_ready = 0;
    top_.wb_valid = 0;
    top_.reset = 1;
    for (int i = 0; i < 4; ++i) edge();
    top_.reset = 0;
    edge();
  }
  uint32_t warps() const { return top_.num_warps * SLICES; }
  uint32_t opcs() const { return top_.num_opcs; }
  uint32_t queue(uint32_t u) { return get(top_.queue_size, 32, u); }
  uint32_t blocks(uint32_t u) { return get(top_.num_blocks, 32, u); }
  uint32_t packets(uint32_t u) { return get(top_.num_packets, 32, u); }

  Log run(const Case& c) {
    const uint32_t nw = top_.num_warps;
    Log log;
    std::vector<std::size_t> next(warps(), 0), issued(warps(), 0);
    Results results[SLICES];
    std::map<uint32_t, const Op*> ops;
    std::size_t total = 0, done = 0;
    uint64_t last = 0;
    for (auto& w : c.warps) {
      total += w.size();
      for (auto& op : w) { ops[op.tag] = &op; last = std::max(last, op.at); }
    }
    uint32_t held[SLICES][UNITS] = {}, most[SLICES][UNITS] = {};
    uint64_t stalls = 0, third = 0;
    std::map<uint32_t, uint32_t> before; // the last instruction of a warp a unit took
    const uint64_t limit = last + 200 * total + 5000;
    uint64_t moved = last; // nothing issued or taken for 5000 cycles: the case is lost
    for (uint64_t cycle = 0; cycle < limit && done < total && cycle < moved + 5000; ++cycle) {
      for (uint32_t w = 0; w < warps(); ++w) {
        const uint32_t i = (w % SLICES) * nw + w / SLICES;
        const bool v = next[w] < c.warps[w].size() && cycle >= c.warps[w][next[w]].at;
        put(top_.in_valid, 1, i, v);
        if (!v) continue;
        auto& op = c.warps[w][next[w]];
        put(top_.in_tag, 32, i, op.tag);
        put(top_.in_unit, 8, i, op.unit);
        put(top_.in_lock, 1, i, op.lock);
        put(top_.in_unlock, 1, i, op.unlock);
        put(top_.in_conflict, 1, i, op.conflict);
        put(top_.in_rs, 8, i, op.rs);
        put(top_.in_rd, 8, i, op.rd);
      }
      for (uint32_t s = 0; s < SLICES; ++s) {
        const bool v = !results[s].empty() && results[s].begin()->first <= cycle;
        put(top_.wb_valid, 1, s, v);
        if (!v) continue;
        put(top_.wb_warp, 8, s, results[s].begin()->second.warp / SLICES);
        put(top_.wb_rd, 8, s, results[s].begin()->second.rd);
        results[s].erase(results[s].begin());
      }
      for (uint32_t u = 0; u < UNITS; ++u)
        for (uint32_t b = 0; b < SLICES; ++b) put(top_.out_ready, 1, u * SLICES + b, c.ready(u, b, cycle));
      top_.eval();
      for (uint32_t w = 0; w < warps(); ++w) {
        const uint32_t i = (w % SLICES) * nw + w / SLICES;
        next[w] += get(top_.in_valid, 1, i) && get(top_.in_ready, 1, i);
      }
      for (uint32_t s = 0; s < SLICES; ++s) {
        stalls += get(top_.path_stall, 1, s);
        if (get(top_.iss_valid, 1, s)) {
          const uint32_t w = get(top_.iss_warp, 8, s) * SLICES + s;
          const Op& op = c.warps[w].at(issued[w]++);
          log.issue[op.tag] = cycle;
          moved = std::max(moved, cycle);
          third += (op.unit == c.third && cycle >= 620 && cycle < 890);
          most[s][op.unit] = std::max(most[s][op.unit], ++held[s][op.unit]);
        }
        for (uint32_t u = 0; u < UNITS; ++u) {
          if (!get(top_.left, 1, s * UNITS + u)) continue;
          check(held[s][u] != 0, c.name, "a credit returned twice", s, u);
          held[s][u] -= (held[s][u] != 0);
        }
        // The stopped unit's queues: the other units' work is done by then.
        const bool slow = c.fill < UNITS && (blocks(c.fill) < SLICES || packets(c.fill) > 1);
        if (c.fill < UNITS && (cycle == c.stop_to[c.fill] - 10 || cycle == c.stop_to[c.fill] + c.again - 10))
          check(held[s][c.fill] == queue(c.fill) || (slow && held[s][c.fill] + 1 == queue(c.fill)), c.name, "a stopped unit's instructions, and its queue's places", held[s][c.fill], queue(c.fill));
      }
      for (uint32_t u = 0; u < UNITS; ++u) {
        for (uint32_t b = 0; b < blocks(u); ++b) {
          const uint32_t i = u * SLICES + b;
          if (!get(top_.out_valid, 1, i) || !get(top_.out_ready, 1, i)) continue;
          const uint32_t tag = get(top_.out_tag, 32, i);
          auto it = ops.find(tag);
          check(it != ops.end() && it->second->unit == u, c.name, "an instruction nobody sent to this unit", u, tag);
          if (it == ops.end()) continue;
          log.accept[tag].push_back(cycle);
          moved = std::max(moved, cycle);
          if (!get(top_.out_eop, 1, i)) continue;
          check(log.accept[tag].size() == packets(u), c.name, "packets of an instruction", log.accept[tag].size(), packets(u));
          ++done;
          const uint32_t w = get(top_.out_wid, 8, i);
          auto& b4 = before[w * UNITS + u];
          check(tag > b4, c.name, "a warp's instructions reach a unit out of order", tag, b4);
          b4 = tag;
          if (it->second->rd) results[w % SLICES].insert({cycle + 1 + it->second->latency, {w, it->second->rd, tag}});
        }
      }
      edge();
    }
    top_.in_valid = 0;
    check(done == total, c.name, "instructions finished", done, total);
    if (c.third < UNITS)
{
      const uint32_t want = 270 * SLICES / step(packets(c.third));
      check(third >= want * 95 / 100, c.name, "instructions of the running unit while two stand still, and its rate", third, want);
    }
    if (!c.sequences) {
      check(stalls == 0, c.name, "cycles in which a full queue held a slice's operand path", stalls);
      for (uint32_t s = 0; s < SLICES; ++s)
        for (uint32_t u = 0; u < UNITS; ++u)
          check(most[s][u] <= queue(u), c.name, "more instructions than places for a unit", most[s][u], queue(u));
    } else if (c.name.compare(0, 5, "long-") == 0) {
      // One warp's uops fill its collector's 4 places, the 5 around the collectors and the queue.
      for (uint32_t s = 0; s < SLICES; ++s)
        for (uint32_t u = 0; u < UNITS; ++u)
          if (most[s][u]) check(most[s][u] > queue(u) && most[s][u] <= 4 * opcs() + 5 + queue(u), c.name, "uops on a full way, and what the count can hold", most[s][u], 4 * opcs() + 5 + queue(u));
    }
    return log;
  }

  static uint32_t step(uint32_t packets) { return packets > 1 ? packets + 1 : 1; } // cycles per instruction

private:
  void edge() {
    for (int c = 0; c < 2; ++c) {
      top_.clk = !c;
      top_.eval();
      context_.timeInc(1);
    }
    top_.eval();
  }
  VerilatedContext context_;
  VVX_issue_model_top top_;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  uint32_t rounds = 96;
  uint32_t late = 0; // instructions arrive that much later: how far a small push moves a mix
  const char* path = "rtl.log";
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--rounds=", 9)) rounds = atoi(argv[i] + 9);
    if (!strncmp(argv[i], "--log=", 6)) path = argv[i] + 6;
    if (!strncmp(argv[i], "--late=", 7)) late = atoi(argv[i] + 7);
  }
  uint32_t warps, queue[UNITS], blocks[UNITS], packets[UNITS], opcs;
  {
    Bench b;
    warps = b.warps();
    opcs = b.opcs();
    for (uint32_t u = 0; u < UNITS; ++u) {
      queue[u] = b.queue(u);
      blocks[u] = b.blocks(u);
      packets[u] = b.packets(u);
      printf("%s: queue %u, %u blocks, %u packets\n", UNIT_NAME[u], queue[u], blocks[u], packets[u]);
    }
    printf("%u warps, %u collectors per slice\n", warps, opcs);
  }
  FILE* f = fopen(path, "w");
  if (!f) return 1;
  auto all = cases(warps, rounds);
  for (auto& c : all)
    for (auto& w : c.warps)
      for (auto& op : w) op.at += late;
  std::size_t instrs = 0;
  for (auto& c : all) {
    Bench b;
    auto log = b.run(c);
    instrs += log.issue.size();
    if (c.rate < UNITS) {
      // VX_scoreboard to VX_dispatcher: issue, collector 3 stages, merge 1 with several
      // collectors, queue; back: the count, the limit, the warp's copy of it.
      constexpr uint32_t BACK = 2;
      const uint32_t way = (opcs > 1) ? 6 : 5, u = c.rate;
      double want = (way < queue[u] - 1) ? 1.0 : double(queue[u]) / (1 + way + BACK);
      const uint32_t step = Bench::step(packets[u]);
      want = (blocks[u] == SLICES) ? std::min(want * SLICES, double(SLICES) / step) : double(queue[u]) / (queue[u] * step + 1);
      uint64_t first = UINT64_MAX, last = 0, n = 0;
      std::vector<uint64_t> ends;
      for (auto& a : log.accept) ends.push_back(a.second.back());
      std::sort(ends.begin(), ends.end());
      first = ends[ends.size() / 10], last = ends[ends.size() * 8 / 10];
      for (auto e : ends) n += (e >= first && e < last);
      double r = double(n) / double(last - first);
      printf("%s alone, all slices: %.3f instructions per cycle, design %.3f\n", UNIT_NAME[u], r, want);
      if (step > packets[u]) printf("  known loss: %u packets take %u cycles\n", packets[u], step);
      check(r >= 0.95 * want, c.name, "per mille of the design's rate", uint64_t(1000 * r / want), 950);
    }
    fprintf(f, "C %s\n", c.name.c_str());
    for (auto& i : log.issue) fprintf(f, "I %u %lu\n", i.first, i.second);
    for (auto& a : log.accept)
      for (auto t : a.second) fprintf(f, "A %u %lu\n", a.first, t);
  }
  fclose(f);
  printf("%zu cases, %zu instructions, %u errors\n", all.size(), instrs, errors);
  printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
