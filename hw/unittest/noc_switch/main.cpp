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

// One VX_noc_switch alone, against xbar_ref::SwitchRef in every cycle: the sizes of
// the SM-to-SM network, whose far buffers may be shorter than a packet and are
// emptied while the packet still arrives. A scoreboard that knows nothing of the
// model checks that every packet leaves once, whole, undivided, at its output and
// in the order of its source.

#include <cstdio>
#include <deque>
#include <map>
#include <random>
#include <vector>

#include "vl_simulator.h"
#include "VVX_noc_switch_top.h"
#include "xbar_ref.h"

using Data   = uint32_t;                      // output [4:0], input [9:5], flit [12:10], number [31:13]
using Switch = xbar_ref::SwitchRef<Data>;
using Flit   = xbar_ref::Flit<Data>;

struct Load {
  const char* name;
  double   send, take;                        // chance per cycle
  uint32_t stop_from, stop_len, stop_every;   // output 0 returns nothing for a while
  bool     to_one;                            // every packet to output 0
  bool     broken;                            // a reset in the middle
};

static uint32_t errors = 0;
#define CHECK(c, ...) do { if (!(c) && ++errors <= 20) { printf("MISMATCH "); printf(__VA_ARGS__); printf("\n"); } } while (0)

class Bench {
public:
  void run(const Load& load, uint32_t seed) {
    auto* t = sim_.operator->();
    t->eval();
    ni_ = t->inputs; no_ = t->outputs; len_ = t->max_len; depth_ = t->depth; credits_ = t->credits;
    xbar_ref::SwitchCfg cfg;
    cfg.inputs = ni_; cfg.outputs = no_; cfg.blocks = t->blocks; cfg.in_depth = depth_; cfg.sram = t->sram;
    xbar_ref::LinkCfg in, out;
    in.credits[0]  = depth_;
    out.credits[0] = credits_;
    Switch ref(cfg, in, out, [](uint32_t, uint32_t dst) { return dst; });
    std::mt19937 rng(seed);
    this->phase(load, ref, rng, load.broken ? 300 : 20000, load.broken);
    if (load.broken) {
      ref.reset();
      this->phase(load, ref, rng, 5000, false);
    }
  }

private:
  struct Wire { bool valid = false, tail = false; Data data = 0; };

  void phase(const Load& load, Switch& ref, std::mt19937& rng, uint64_t cycles, bool abandon) {
    auto* t = sim_.operator->();
    auto chance = [&](double p) { return std::uniform_real_distribution<>(0, 1)(rng) < p; };
    t->in_valid = 0; t->in_tail = 0; t->out_credit = 0;
    for (uint32_t i = 0; i < 32; ++i) t->in_data[i] = 0;
    ticks_ = sim_.reset(ticks_);

    std::vector<uint32_t> places(ni_, depth_), left(ni_, 0), dst(ni_, 0), number(ni_, 0);
    std::vector<uint32_t> held(no_, 0);                       // flits in the far buffer
    std::vector<std::vector<uint32_t>> next(ni_, std::vector<uint32_t>(no_, 0));    // number expected by the scoreboard
    std::map<uint32_t, std::deque<uint32_t>> sent;            // per (input, output): packet numbers and lengths
    std::vector<int> open(no_, -1);
    std::vector<uint32_t> part(no_, 0);
    std::vector<Wire> ins(ni_);
    std::vector<uint8_t> back(no_, 0);
    struct Due { uint64_t at; uint32_t out; Flit flit; };
    std::deque<Due> due;
    xbar_ref::Sent<Data> step;
    uint64_t in_flits = 0, out_flits = 0, waited = 0;

    uint64_t now = 0;
    auto unsent = [&]() { uint32_t n = 0; for (auto l : left) n += l; return n != 0; };
    for (; now < cycles || (!abandon && (in_flits != out_flits || unsent())); ++now) {
      // What was on the wires in the last cycle.
      for (uint32_t i = 0; i < ni_; ++i) {
        if (ins[i].valid) {
          Flit f;
          f.data = ins[i].data; f.dst = ins[i].data & 31; f.tail = ins[i].tail;
          ref.push(i, f);
        }
      }
      for (uint32_t o = 0; o < no_; ++o) {
        if (back[o]) ref.credit(o);
      }
      step.clear();
      ref.tick(now, step);
      for (auto& f : step.flits) due.push_back({now + f.late, f.output, f.flit});
      uint32_t credit = 0;
      for (auto& c : step.credits) credit |= 1u << c.input;

      // This cycle's.
      uint32_t valid = 0, tail = 0, taken = 0;
      for (uint32_t i = 0; i < ni_; ++i) {
        ins[i].valid = false;
        // Once the traffic has ended only the open packets go on.
        bool send = left[i] != 0 || (now < cycles && chance(load.send));
        if (send && places[i] != 0) {
          if (left[i] == 0) {
            left[i] = 1 + rng() % len_;
            dst[i]  = load.to_one ? 0 : rng() % no_;
            sent[i * 32 + dst[i]].push_back(number[i]);
            sent[i * 32 + dst[i]].push_back(left[i]);
            part_[i] = 0;
          }
          ins[i] = {true, left[i] == 1, dst[i] | (i << 5) | (part_[i] << 10) | (number[i] << 13)};
          ++part_[i];
          if (--left[i] == 0) number[i] = (number[i] + 1) & 0x7ffff;
          --places[i];
          ++in_flits;
        }
        valid |= uint32_t(ins[i].valid) << i;
        tail  |= uint32_t(ins[i].valid && ins[i].tail) << i;
        t->in_data[i] = ins[i].data;
      }
      for (uint32_t o = 0; o < no_; ++o) {
        bool stopped = load.stop_len != 0 && o == 0 && now >= load.stop_from && (now - load.stop_from) % load.stop_every < load.stop_len;
        back[o] = held[o] != 0 && !stopped && chance(load.take);
        held[o] -= back[o];
        taken |= uint32_t(back[o]) << o;
      }
      t->in_valid = valid; t->in_tail = tail; t->out_credit = taken;
      t->eval();

      CHECK((t->in_credit & ((ni_ == 32) ? ~0u : ((1u << ni_) - 1))) == credit, "%s: cycle %lu: credits %x, model %x", load.name, now, t->in_credit, credit);
      for (uint32_t i = 0; i < ni_; ++i) places[i] += (t->in_credit >> i) & 1;
      uint32_t want = 0;
      for (size_t k = 0; k < due.size();) {
        if (due[k].at != now) { ++k; continue; }
        uint32_t o = due[k].out;
        want |= 1u << o;
        CHECK(((t->out_valid >> o) & 1) && t->out_data[o] == due[k].flit.data && ((t->out_tail >> o) & 1) == due[k].flit.tail,
              "%s: cycle %lu: output %u: flit %08x, model %08x", load.name, now, o, t->out_data[o], due[k].flit.data);
        due.erase(due.begin() + k);
      }
      CHECK(t->out_valid == want, "%s: cycle %lu: valid %x, model %x", load.name, now, t->out_valid, want);
      bool some = false;
      for (uint32_t o = 0; o < no_; ++o) {
        if (((t->out_valid >> o) & 1) == 0) { some |= held[o] != 0; continue; }
        some = true;
        Data d = t->out_data[o];
        uint32_t from = (d >> 5) & 31;
        bool head = (t->out_head >> o) & 1, last = (t->out_tail >> o) & 1;
        ++held[o]; ++out_flits;
        CHECK(held[o] <= credits_, "%s: cycle %lu: output %u has no place", load.name, now, o);
        CHECK((d & 31) == o, "%s: cycle %lu: flit for %u at output %u", load.name, now, d & 31, o);
        CHECK(head == (open[o] < 0) && (open[o] < 0 || open[o] == int(from)), "%s: cycle %lu: output %u: packets mixed", load.name, now, o);
        auto& q = sent[from * 32 + o];
        if (q.size() < 2) { CHECK(false, "%s: cycle %lu: output %u: a packet nobody sent", load.name, now, o); continue; }
        CHECK((d >> 13) == q[0] && ((d >> 10) & 7) == part[o] && last == (part[o] + 1 == q[1]), "%s: cycle %lu: output %u: lost or out of order", load.name, now, o);
        ++part[o];
        open[o] = last ? -1 : int(from);
        if (last) { part[o] = 0; q.pop_front(); q.pop_front(); }
      }
      if (some || step.flits.size()) waited = 0;
      if (t->empty) CHECK(!some, "%s: cycle %lu: empty with a flit outside", load.name, now);
      ticks_ = sim_.step(ticks_, 2);
      ++checks_;
      if (++waited > 5000 || errors > 20) {
        CHECK(false, "%s: nothing moves, %lu flits in, %lu out", load.name, in_flits, out_flits);
        break;
      }
    }
    if (!abandon) {
      CHECK(in_flits == out_flits, "%s: %lu flits in, %lu out", load.name, in_flits, out_flits);
      printf("%-28s %lu cycles, %.3f flits per output and cycle\n", load.name, now, double(out_flits) / now / no_);
    }
  }

  vl_simulator<VVX_noc_switch_top> sim_;
  uint64_t ticks_ = 0;
  uint32_t ni_ = 0, no_ = 0, len_ = 0, depth_ = 0, credits_ = 0;
  uint32_t part_[32] = {};

public:
  uint64_t checks_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench bench;
  const Load loads[] = {
    {"full load",                1.0, 1.0,   0,    0,    1, false, false},
    {"random gaps and stalls",   0.5, 0.5,   0,    0,    1, false, false},
    {"slow outputs",             1.0, 0.1,   0,    0,    1, false, false},
    {"output 0 stops at times",  1.0, 1.0, 100, 1000, 3000, false, false},
    {"all to one output",        1.0, 1.0,   0,    0,    1, true,  false},
    {"one output, slow",         1.0, 0.3,   0,    0,    1, true,  false},
    {"cut off by a reset",       0.7, 0.5,   0,    0,    1, false, true},
  };
  for (auto& l : loads) {
    for (uint32_t seed = 1; seed <= 3; ++seed) {
      bench.run(l, seed);
      if (errors > 20) break;
    }
  }
  if (errors) {
    printf("FAILED: %u errors in %lu cycles\n", errors, bench.checks_);
    return 1;
  }
  printf("PASSED: %lu cycles equal to the model\n", bench.checks_);
  return 0;
}
