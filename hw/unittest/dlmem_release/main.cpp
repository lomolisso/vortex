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

// VX_dlmem_release and VX_dlmem_acks against dsm_release_ref.h in every cycle,
// and both against what they are for: when a release goes on, every store the SM
// sent before it is performed, and it goes on in bounded time however much is
// stored meanwhile. The bench is the network between the two ends.

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <deque>
#include <random>
#include <vector>

#include "vl_simulator.h"
#include "VVX_dlmem_release_top.h"
#include "dsm_release_ref.h"

using namespace dsm_ref;

struct Case {
  const char* name;
  uint32_t cycles;
  uint32_t store;       // probabilities in percent, per cycle
  uint32_t other;       // a store of another SM at the same target
  uint32_t release;
  uint32_t exit;
  uint32_t leave;       // a granted release goes on
  uint32_t ready;       // the target's way out takes an acknowledgement
  uint32_t delay;       // each way, with up to as much again at random for stores
  bool     bounded;     // checks how long a release waits
};

static const Case CASES[] = {
  {"sparse",     200000,   3,  0,  2,  1,  50, 100, 20, false},
  {"mixed",      200000,  40, 30,  5,  2,  50,  80, 30, false},
  {"no wait",    100000,  50, 40, 50, 20, 100, 100,  0, false},
  {"slow way",   200000,  60,  5,  5,  2,  70,  10, 40, false},
  {"busy",       200000, 100,  0, 10,  0, 100, 100, 30, true},
  {"busy others", 200000, 60, 40, 10,  5, 100, 100, 30, true},
};

class Bench {
public:
  Bench() { ticks_ = sim_.reset(0); }

  int run() {
    std::printf("dlmem_release: %u SMs, %u warps, %u requesters, threshold %u, flush %u\n",
                sim_->num_srcs, sim_->num_warps, sim_->num_reqs, sim_->threshold, sim_->flush);
    for (auto& c : CASES)
      this->one(c);
    std::printf("dlmem_release: %llu checks, %u errors\n", (unsigned long long)checks_, errors_);
    return errors_ ? 1 : 0;
  }

private:
  struct Store { uint64_t due; uint64_t seq; uint32_t phase; };
  struct Ack   { uint64_t due; uint32_t phase, count; };
  struct Requester { bool open = false; uint64_t since = 0; uint64_t before = 0; };

  bool chance(uint32_t percent) { return rng_() % 100 < percent; }

  void check(bool ok, const char* format, ...) {
    ++checks_;
    if (ok || ++errors_ > 20)
      return;
    std::printf("ERROR %s cycle %u: ", case_, sim_->cycle);
    va_list args;
    va_start(args, format);
    std::vprintf(format, args);
    va_end(args);
    std::printf("\n");
  }

  void one(const Case& c) {
    case_ = c.name;
    ticks_ = sim_.reset(ticks_);
    const uint32_t R = sim_->num_reqs, W = sim_->num_warps, S = sim_->num_srcs;
    const uint32_t self = S - 1;
    ReleaseRef rel(R, W);
    AckCfg cfg;
    cfg.sources = S; cfg.threshold = sim_->threshold; cfg.flush = sim_->flush;
    AcksRef acks(cfg);

    std::deque<Store> net;                  // ours, on their way to the target
    std::deque<Ack>   back;
    std::vector<Requester> req(R);
    std::vector<uint64_t> unperformed;      // sequence numbers, ascending
    std::vector<std::deque<uint64_t>> of_warp(W);
    int32_t  leaving = -1;                  // the warp that waits to leave
    uint64_t exit_since = 0, seq = 0, releases = 0, exits = 0, longest = 0, sum = 0, ack_packets = 0;
    uint64_t performed = 0;

    // What one phase can wait for: the way there with its queue, two epochs
    // until the rest is due, every other due count first, and the way back.
    // The release before may just have begun: twice.
    const uint64_t bound = 2 * (3 * c.delay + 2 * cfg.flush + 2 * S + 40);

    const uint64_t drain = c.cycles + 2000 + 200000 / c.ready;
    for (uint64_t t = 0; t < drain; ++t) {
      const bool on = t < c.cycles;
      ReleaseRef::In in;

      for (uint32_t r = 0; r < R; ++r) {
        auto& q = req[r];
        if (!q.open && on && this->chance(c.release)) {
          q.open = true; q.since = t; q.before = seq;
        }
        if (!q.open)
          continue;
        in.request |= 1u << r;
        if (rel.granted(r) && this->chance(c.leave)) {
          in.leave |= 1u << r;
          q.open = false;
          this->check(unperformed.empty() || unperformed.front() >= q.before,
                      "requester %u goes on before store %llu is performed", r,
                      (unsigned long long)(unperformed.empty() ? 0 : unperformed.front()));
          ++releases;
          sum += t - q.since;
          longest = std::max(longest, t - q.since);
        }
      }
      if (leaving < 0 && on && this->chance(c.exit)) {
        leaving = rng_() % W;
        exit_since = t;
      }
      if (leaving >= 0) {
        if (rel.warp_clean(leaving)) {
          this->check(of_warp[leaving].empty(), "warp %d is clean with a store unperformed", leaving);
          ++exits;
          longest = std::max(longest, t - exit_since);
          leaving = -1;
        } else {
          in.exiting = true;
        }
      }
      if (on && this->chance(c.store)) {
        // a warp that leaves stores no more
        const uint32_t w = rng_() % W;
        if (int32_t(w) != leaving) {
          in.sent = true;
          in.sent_warp = w;
          uint64_t due = t + 1 + c.delay + (c.delay ? rng_() % c.delay : 0);
          net.push_back({due, seq, rel.phase()});
          unperformed.push_back(seq);
          of_warp[w].push_back(seq);
          ++seq;
        }
      }
      if (!back.empty() && back.front().due <= t) {
        in.ack = true;
        in.ack_phase = back.front().phase;
        in.ack_count = back.front().count;
        back.pop_front();
      }

      // The target: our stores in the order of their arrival, others between them.
      auto first = net.end();
      for (auto it = net.begin(); it != net.end(); ++it) {
        if (it->due <= t && (first == net.end() || it->due < first->due))
          first = it;
      }
      bool     store = false;
      uint32_t src = 0, phase = 0;
      if (S > 1 && on && this->chance(c.other)) {
        store = true; src = rng_() % (S - 1); phase = rng_() % 2;
        first = net.end();
      } else if (first != net.end()) {
        store = true; src = self; phase = first->phase;
      }
      const int32_t due   = acks.due();
      const bool    ready = this->chance(c.ready);
      const bool    room  = !store || acks.room(src, phase);

      sim_->request = in.request;       sim_->leave = in.leave;
      sim_->exiting = in.exiting;
      sim_->sent_valid = in.sent;       sim_->sent_wid = in.sent_warp;
      sim_->rel_ack_valid = in.ack;     sim_->rel_ack_phase = in.ack_phase;
      sim_->rel_ack_count = in.ack_count;
      sim_->store_valid = store;        sim_->store_src = src;
      sim_->store_phase = phase;        sim_->ack_ready = ready;
      sim_->eval();

      uint32_t granted = 0, clean = 0;
      for (uint32_t r = 0; r < R; ++r) granted |= uint32_t(rel.granted(r)) << r;
      for (uint32_t w = 0; w < W; ++w) clean |= uint32_t(rel.warp_clean(w)) << w;
      this->check(sim_->granted == granted, "granted %x, golden %x", sim_->granted, granted);
      this->check(sim_->warp_clean == clean, "warp_clean %x, golden %x", sim_->warp_clean, clean);
      this->check(sim_->phase == rel.phase(), "phase %u", sim_->phase);
      this->check(sim_->rel_empty == rel.idle(), "sender empty %u", sim_->rel_empty);
      this->check(sim_->acks_empty == acks.empty(), "target empty %u", sim_->acks_empty);
      this->check(!store || sim_->store_ready == room, "store_ready %u", sim_->store_ready);
      this->check(sim_->ack_valid == (due >= 0), "ack_valid %u", sim_->ack_valid);
      if (due >= 0) {
        this->check(sim_->ack_dst == AcksRef::src_of(due) && sim_->ack_phase == AcksRef::phase_of(due)
                 && sim_->ack_count == acks.count(due),
                    "acknowledges %u of phase %u to %u, golden %u of %u to %u", sim_->ack_count, sim_->ack_phase,
                    sim_->ack_dst, acks.count(due), AcksRef::phase_of(due), AcksRef::src_of(due));
      }

      const bool taken = due >= 0 && ready;
      if (taken && AcksRef::src_of(due) == self) {
        back.push_back({t + 1 + c.delay, AcksRef::phase_of(due), acks.count(due)});
        ++ack_packets;
      }
      if (store && room && src == self) {
        const uint64_t s = first->seq;
        unperformed.erase(std::lower_bound(unperformed.begin(), unperformed.end(), s));
        for (auto& w : of_warp) {
          auto it = std::find(w.begin(), w.end(), s);
          if (it != w.end()) { w.erase(it); break; }
        }
        net.erase(first);
        ++performed;
      }
      acks.eval(sim_->cycle, taken, store && room, src, phase);
      this->check(rel.eval(in), "more stores acknowledged than sent");
      ticks_ = sim_.step(ticks_, 2);
      if (errors_ > 20)
        return;
    }

    bool open = leaving >= 0;
    for (auto& q : req) open |= q.open;
    this->check(!open, "a release or an exit waits for ever");
    this->check(rel.idle() && acks.empty() && net.empty() && performed == seq, "%llu of %llu stores performed at the end",
                (unsigned long long)performed, (unsigned long long)seq);
    this->check(releases > 100, "only %llu releases", (unsigned long long)releases);
    if (c.bounded)
      this->check(longest <= bound, "a release waited %llu cycles, at most %llu", (unsigned long long)longest, (unsigned long long)bound);
    std::printf("  %-12s %8llu stores in %7llu acknowledgements, %6llu releases, %5llu exits, wait mean %6.1f longest %llu\n",
                c.name, (unsigned long long)seq, (unsigned long long)ack_packets, (unsigned long long)releases,
                (unsigned long long)exits, releases ? double(sum) / releases : 0.0, (unsigned long long)longest);
  }

  vl_simulator<VVX_dlmem_release_top> sim_;
  uint64_t     ticks_ = 0;
  const char*  case_ = "";
  std::mt19937 rng_{12345};
  uint64_t     checks_ = 0;
  uint32_t     errors_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench bench;
  return bench.run();
}
