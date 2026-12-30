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

#pragma once

#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <string>
#include <vector>

#include "link_ref.h"

// The link bench's configurations, stimulus and checks, shared by the RTL
// bench (hw/unittest/noc_link) and its SimX twin (tests/unittest/noc_link).
// Every output of every cycle is compared with link_ref::LinkRef; a scoreboard
// that knows nothing of the golden checks that each packet arrives once, whole
// and in order; rates are compared with numbers worked out by hand.

namespace link_cases {

using link_ref::LinkCfg;
using link_ref::MAX_CLASSES;
using Ref = link_ref::LinkRef<uint32_t>;

struct Case {
  const char* name;
  LinkCfg cfg;
  uint32_t dataw;    // bits of a flit in the RTL bench
  bool     full;     // the buffer the full-rate formula asks for
  // Flits per `period` cycles when input and output never stall, by hand;
  // flits 0: no closed form, compared with the golden only.
  uint32_t flits;
  uint32_t period;
};

// The same list, in the same order, as VX_noc_link_top.sv, which returns its
// settings for comparison. {classes, ser, clk_div, clk_mul, stages, credits, max_len}
inline std::vector<Case> cases() {
  return {
    // stages x serialisation, two classes, packets of up to 5 flits
    {"1:1 0 stages",  {2, 1, 1, 1, 0, {8, 8},   {5, 5}}, 433, true, 1, 1},
    {"1:1 1 stage",   {2, 1, 1, 1, 1, {8, 8},   {5, 5}}, 433, true, 1, 1},
    {"1:1 3 stages",  {2, 1, 1, 1, 3, {16, 16}, {5, 5}}, 433, true, 1, 1},
    {"1:1 7 stages",  {2, 1, 1, 1, 7, {32, 32}, {5, 5}}, 433, true, 1, 1},
    {"2:1 0 stages",  {2, 2, 1, 1, 0, {8, 8},   {5, 5}}, 433, true, 1, 2},
    {"2:1 1 stage",   {2, 2, 1, 1, 1, {8, 8},   {5, 5}}, 433, true, 1, 2},
    {"2:1 3 stages",  {2, 2, 1, 1, 3, {16, 16}, {5, 5}}, 433, true, 1, 2},
    {"2:1 7 stages",  {2, 2, 1, 1, 7, {16, 16}, {5, 5}}, 433, true, 1, 2},
    {"4:1 0 stages",  {2, 4, 1, 1, 0, {8, 8},   {5, 5}}, 433, true, 1, 4},
    {"4:1 1 stage",   {2, 4, 1, 1, 1, {8, 8},   {5, 5}}, 433, true, 1, 4},
    {"4:1 3 stages",  {2, 4, 1, 1, 3, {8, 8},   {5, 5}}, 433, true, 1, 4},
    {"4:1 7 stages",  {2, 4, 1, 1, 7, {16, 16}, {5, 5}}, 433, true, 1, 4},
    // reply width, one-flit packets
    {"reply 1:1 1 stage",  {1, 1, 1, 1, 1, {4},  {1}}, 1172, true, 1, 1},
    {"reply 2:1 7 stages", {1, 2, 1, 1, 7, {16}, {1}}, 1172, true, 1, 2},
    {"reply 4:1 3 stages", {1, 4, 1, 1, 3, {4},  {1}}, 1172, true, 1, 4},
    // too few credits: credits over round trip
    {"short: 4 credits, round trip 8",  {1, 1, 1, 1, 3, {4}, {1}}, 64, false, 4, 8},
    {"short: 1 credit, round trip 5",   {1, 2, 1, 1, 1, {1}, {1}}, 64, false, 1, 5},
    {"short: 8 credits, round trip 64", {1, 1, 4, 1, 7, {8}, {1}}, 64, false, 8, 64},
    // slower link clock
    {"clock 1/2, 1 stage",       {2, 1, 2, 1, 1, {8, 8},   {5, 5}}, 64, true, 1, 2},
    {"clock 1/2, 2:1, 3 stages", {2, 2, 2, 1, 3, {16, 16}, {5, 5}}, 64, true, 1, 4},
    {"clock 1/4, 7 stages",      {2, 1, 4, 1, 7, {32, 32}, {5, 5}}, 64, true, 1, 4},
    // faster link clock
    {"clock x2, 2:1, 2 stages",  {2, 2, 1, 2, 2, {8, 8},   {5, 5}}, 65, true, 1, 1},
    {"clock x4, 4:1, 4 stages",  {2, 4, 1, 4, 4, {8, 8},   {5, 5}}, 65, true, 1, 1},
    {"clock x2, 4:1, 6 stages",  {2, 4, 1, 2, 6, {16, 16}, {5, 5}}, 65, true, 1, 2},
    // more classes
    {"3 classes",                {3, 1, 1, 1, 1, {8, 4, 4},      {5, 1, 1}},    64, true, 1, 1},
    {"4 classes, 2:1, 3 stages", {4, 2, 1, 1, 3, {16, 8, 8, 8},  {5, 4, 1, 1}}, 64, true, 1, 2},
    {"short with long packets",  {1, 1, 1, 1, 7, {8}, {5}}, 64, false, 0, 1},
    // more settings between the tables' corners
    {"short: 4 credits, round trip 6", {1, 1, 1, 1, 2, {4}, {1}}, 64, false, 4, 6},
    {"short: 2:1, 5 stages, round trip 13", {1, 2, 1, 1, 5, {4}, {1}}, 64, false, 4, 13},
    {"short: 4:1, 1 stage, round trip 7", {1, 4, 1, 1, 1, {1}, {1}}, 64, false, 1, 7},
    {"short: clock 1/2, 2:1, round trip 18", {1, 2, 2, 1, 3, {2}, {1}}, 64, false, 2, 18},
    {"short: clock x2, 2:1, round trip 6", {1, 2, 1, 2, 4, {2}, {1}}, 64, false, 2, 6},
    {"short: clock 1/4, 2:1, round trip 20", {1, 2, 4, 1, 1, {1}, {1}}, 64, false, 1, 20},
    {"short: clock 1/3, round trip 12", {1, 1, 3, 1, 1, {1}, {1}}, 64, false, 1, 12},
  };
}

struct Report {
  uint32_t checks = 0;
  uint32_t errors = 0;

  void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++errors <= 20)
      std::printf("  MISMATCH %s\n", what.c_str());
  }
};

// The golden against cycles written down by hand.
inline void hand_checks(Report& rep) {
  struct Hand {
    LinkCfg cfg;
    std::vector<uint64_t> taken;     // cycles in which the sender's input is taken
    std::vector<uint64_t> arrives;   // cycles in which the receiver shows a flit
  };
  const Hand hands[] = {
    // Sent in 0-3, on 3 stages for 3 cycles, shown from 4; the credit of the
    // flit taken in 4 needs 1 + 3 cycles, so the fifth flit leaves in 8.
    {{1, 1, 1, 1, 3, {4}, {1}}, {0, 1, 2, 3, 8, 9, 10, 11, 16}, {4, 5, 6, 7, 12, 13, 14, 15, 20}},
    // Two phits in 0-1, one stage, shown in 3; credit after 1 + 1 cycles: 5.
    {{1, 2, 1, 1, 1, {1}, {1}}, {1, 6, 11, 16}, {3, 8, 13, 18}},
    // Link cycles of 4: flits leave at 0, 4, ... 28, each shown 4 + 28 later;
    // the first credit goes out at the edge in 32 and counts from 64.
    {{1, 1, 4, 1, 7, {8}, {1}}, {3, 7, 11, 15, 19, 23, 27, 31, 67, 71}, {32, 36, 40, 44, 48, 52, 56, 60, 96}},
    // A packet of 3 flits is shown when its tail is there: 0-2 plus 1 + 1.
    {{1, 1, 1, 1, 1, {4}, {3}}, {0, 1, 2}, {4, 5, 6}},
  };
  uint32_t h = 0;
  for (auto& hand : hands) {
    Ref ref(hand.cfg);
    uint32_t len = hand.cfg.max_len[0];
    uint32_t sent = 0;
    size_t a = 0, b = 0;
    bool ok = true;
    while (a < hand.taken.size() || b < hand.arrives.size()) {
      Ref::In in;
      in.valid = sent < hand.taken.size();
      in.flit[0] = {sent, sent % len == 0, sent % len == len - 1};
      in.out_ready = 1;
      uint64_t now = ref.now();
      auto out = ref.tick(in);
      ok &= bool(out.in_ready & 1) == (a < hand.taken.size() && hand.taken[a] == now);
      if (b < hand.arrives.size())
        ok &= bool(out.valid & 1) == (hand.arrives[b] == now);
      a += out.in_ready & 1;
      b += out.valid & 1;
      sent += out.in_ready & 1;
      if (now > 1000) {
        ok = false;
        break;
      }
    }
    rep.check(ok, "golden against hand cycles, case " + std::to_string(h++));
  }
  rep.check(LinkCfg{1, 1, 1, 1, 0, {4}, {5}}.refused() != nullptr, "fewer credits than a packet accepted");
  rep.check(LinkCfg{1, 3, 1, 2, 0, {4}, {1}}.refused() != nullptr, "a flit of 1.5 cycles accepted");
}

// Drives one link through random stalls, a drain and a saturated stretch.
//   while (run.next(in)) { <apply in, read out, clock>; run.observe(out); }
class Run {
public:
  Run(const Case& c, uint32_t seed, Report& rep) : case_(c), rep_(rep), ref_(c.cfg), rng_(seed) {
    rep_.check(c.cfg.refused() == nullptr, std::string(c.name) + ": refused");
    if (c.full) {
      for (uint32_t k = 0; k < c.cfg.classes; ++k)
        rep_.check(c.cfg.credits[k] == c.cfg.full_rate_credits(c.cfg.max_len[k]),
                   std::string(c.name) + ": credits are not those of the full-rate formula");
    }
    uint32_t t = c.cfg.flit_cycles();
    stall_ = 2000 * t;
    settle_ = 20 * c.cfg.round_trip();
    window_ = 8 * c.period * c.cfg.round_trip();
  }

  bool next(Ref::In& in) {
    // Three stretches of random stalls, a drain, and no stalls at all.
    static const uint32_t P_IN[3] = {80, 30, 95}, P_OUT[3] = {80, 95, 30};
    uint64_t now = cycle_;
    bool drain = (now >= 3 * stall_) && (now < 3 * stall_ + settle_);
    bool full  = (now >= 3 * stall_ + settle_) && (now < end());
    if (now == end() + settle_)
      return false;
    uint32_t p_in = 0, p_out = 100;
    if (now < 3 * stall_) {
      p_in  = P_IN[now / stall_];
      p_out = P_OUT[now / stall_];
    } else if (full) {
      p_in = 100;
    }
    if (drain && now + 1 == 3 * stall_ + settle_)
      this->empty("after the stalls");
    in_.out_ready = 0;
    for (uint32_t c = 0; c < case_.cfg.classes; ++c) {
      if (!((in_.valid >> c) & 1)) {
        // A packet once begun is finished, also in a drain.
        bool go = (left_[c] != 0 && p_in == 0) || (rng_() % 100 < p_in);
        if (go) {
          bool head = (left_[c] == 0);
          if (head)
            left_[c] = 1 + rng_() % case_.cfg.max_len[c];
          --left_[c];
          in_.flit[c] = {uint32_t(rng_()), head, left_[c] == 0};
          in_.valid |= 1u << c;
        }
      }
      in_.out_ready |= uint32_t(rng_() % 100 < p_out) << c;
    }
    in = in_;
    return true;
  }

  void observe(const Ref::Out& dut) {
    const std::string at = std::string(case_.name) + ", cycle " + std::to_string(cycle_);
    auto ref = ref_.tick(in_);
    rep_.check(dut.empty == ref.empty, at + ": link empty differs from the golden");
    for (uint32_t c = 0; dut.empty && c < case_.cfg.classes; ++c)
      rep_.check(sent_[c].empty(), at + ": called empty with a flit inside");
    empty_ = dut.empty;
    rep_.check(dut.in_ready == ref.in_ready, at + ": input taken differs from the golden");
    rep_.check(dut.valid == ref.valid, at + ": output valid differs from the golden");
    for (uint32_t c = 0; c < case_.cfg.classes; ++c) {
      if ((dut.in_ready >> c) & 1) {
        rep_.check((in_.valid >> c) & 1, at + ": took an input that was not there");
        sent_[c].push_back(in_.flit[c]);
        in_.valid &= ~(1u << c);
        if (cycle_ >= begin() && cycle_ < end())
          ++count_;
      }
      if ((dut.valid & in_.out_ready) >> c & 1) {
        const auto& f = dut.flit[c];
        rep_.check(!sent_[c].empty() && same(f, sent_[c].front()), at + ": wrong flit out");
        rep_.check(!((ref.valid >> c) & 1) || same(f, ref.flit[c]), at + ": flit differs from the golden");
        if (!sent_[c].empty())
          sent_[c].pop_front();
      }
    }
    ++cycle_;
    if (cycle_ == end() + settle_)
      this->finish();
  }

private:
  // The window starts once the saturated stretch is steady.
  uint64_t begin() const { return 3 * stall_ + 2 * settle_; }
  uint64_t end() const { return this->begin() + window_; }

  static bool same(const Ref::Flit& a, const Ref::Flit& b) {
    return a.data == b.data && a.head == b.head && a.tail == b.tail;
  }

  void empty(const char* when) {
    for (uint32_t c = 0; c < case_.cfg.classes; ++c)
      rep_.check(sent_[c].empty(), std::string(case_.name) + ": flits left in the link " + when);
  }

  void finish() {
    this->empty("at the end");
    rep_.check(empty_, std::string(case_.name) + ": not empty at the end");
    double rate = double(count_) / double(window_);
    std::printf("  %-34s %8.4f flits/cycle", case_.name, rate);
    if (case_.flits != 0) {
      uint64_t exp = window_ / case_.period * case_.flits;
      rep_.check(count_ == exp, std::string(case_.name) + ": rate is not the one worked out by hand");
      std::printf(", by hand %.4f", double(case_.flits) / case_.period);
    }
    std::printf("\n");
  }

  Case     case_;
  Report&  rep_;
  Ref      ref_;
  std::mt19937 rng_;
  Ref::In  in_;
  uint32_t left_[MAX_CLASSES] = {};
  std::deque<Ref::Flit> sent_[MAX_CLASSES];
  uint64_t cycle_ = 0;
  uint64_t stall_, settle_, window_;
  uint64_t count_ = 0;
  bool     empty_ = false;
};

} // namespace link_cases
