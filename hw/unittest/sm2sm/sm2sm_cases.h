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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "VX_config.h"
#include "sm2sm_ref.h"
#include "vx_hash.h"
#include "vx_hier.h"

// Stimulus and checks of the network between the SMs of a GPC, shared by the RTL
// bench (hw/unittest/sm2sm) and its SimX twin (tests/unittest/sm2sm). The network
// is the one this build is configured for. Every output of every cycle is compared
// with sm2sm_ref::NetRef; a scoreboard that knows nothing of the golden checks
// that each packet arrives once, whole, at its SM, and in the promised order.

namespace sm2sm_cases {

using sm2sm_ref::CLASSES;
using Net = sm2sm_ref::NetRef<uint32_t>;

struct Report {
  uint32_t checks = 0;
  uint32_t errors = 0;

  void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++errors <= 20)
      std::printf("  MISMATCH %s\n", what.c_str());
  }
};

// What one SM offers in one class for one cycle, as the hardware needs it.
struct Offer {
  Net::F   flit;            // dst: {CPC, TPC, SM in TPC}
  uint32_t sm   = 0;        // the target's global index
  uint32_t line = 0;        // a request's line, a reply's tag
};
using Offers = std::vector<std::array<Offer, CLASSES>>;

struct Dut {
  virtual ~Dut() {}
  // One cycle: the outputs for these inputs, then the clock edge.
  virtual Net::Out tick(const Net::In& in, const Offers& offers) = 0;
  // Bits of a line, and of a tag.
  virtual std::array<uint32_t, CLASSES> key_bits() const = 0;
};

// The rates this network must reach with whole lines that never pause,
// in flits per SM and cycle: every SM to its own partner in another CPC, and every
// SM to random SMs. Wider flits make the packets shorter, which must not cost flits.
struct Target { uint32_t cpcs, tpcs, sms, topology, uplinks, depth; double perm, random; };
constexpr Target TARGETS[] = {
  {4, 2, 2, sm2sm_ref::PLANES, 4, 16, 0.75, 0.70},
  {4, 2, 2, sm2sm_ref::PLANES, 8, 16, 0.95, 0.88},
  {4, 2, 2, sm2sm_ref::FLAT,   4, 16, 1.00, 0.75},
};

class Bench {
public:
  Bench(Dut& dut, Report& rep)
    : dut_(dut), rep_(rep), cfg_(sm2sm_ref::built()), ref_(cfg_), n_(cfg_.ends()), rng_(7)
    , in_(n_), offers_(n_), left_(n_), pkt_(n_), arriving_(n_), got_from_(n_) {
    for (uint32_t c = 0; c < CLASSES; ++c)
      keys_[c] = 1u << std::min(dut.key_bits()[c], 20u);
    vortex::hier::Shape shape{1, 1, cfg_.cpcs, cfg_.tpcs, cfg_.sms};
    for (uint32_t p = 0; p < n_; ++p)
      sm_of_.push_back(vortex::hier::encode(shape, {0, 0, p / cfg_.cpc_sms(), p / cfg_.sms % cfg_.tpcs, p % cfg_.sms}));
  }

  void run() {
    rep_.check(cfg_.refused() == nullptr, "this configuration should not build");
    if (rep_.errors)
      return;
    std::printf("  %s, %u x %u x %u SMs, %u uplinks per CPC of %u-byte flits, %u flits per input, path hash %u\n",
                cfg_.topology == sm2sm_ref::FLAT ? "flat" : "planes", cfg_.cpcs, cfg_.tpcs, cfg_.sms,
                cfg_.uplinks, uint32_t(VX_CFG_SM2SM_FLIT_BYTES), cfg_.depth[0], uint32_t(VX_CFG_HASH_SM2SM_PATH));
    this->paths();
    this->alone();
    this->stalls();
    this->same_line();
    for (uint32_t c = 0; c < CLASSES; ++c)
      this->blocked(c);
    this->rates();
    this->all_to_one();
  }

private:
  struct Packet {
    uint32_t src = 0, dst = 0, cls = 0, line = 0, len = 0;
    uint64_t number = 0, born = 0;
  };
  struct Load {
    uint32_t p_in[CLASSES]  = {100, 100};   // chance per cycle that a flit is there
    uint32_t p_out[CLASSES] = {100, 100};   // chance per cycle that an SM takes one
    std::function<bool(uint32_t src, uint32_t cls)> start;      // instead of p_in: begin a packet
    std::function<uint32_t(uint32_t src, uint32_t cls)> dst;
    std::function<uint32_t(uint32_t src, uint32_t cls)> line;
    std::function<uint32_t(uint32_t cls)> len;
  };

  uint32_t dice(uint32_t n) { return rng_() % n; }

  // Every log2(paths) neighbouring line bits reach all paths, whatever the target.
  void paths() {
    uint32_t paths = cfg_.uplinks;
    for (uint32_t target = 0; target < n_; ++target) {
      for (uint32_t base = 0; base < 20; ++base) {
        uint32_t seen = 0;
        for (uint32_t k = 0; k < paths; ++k)
          seen |= 1u << vx_hash_sm2sm_path(k << base, target, paths);
        if (VX_CFG_HASH_SM2SM_PATH != 0 || base == 0)
          rep_.check(seen == (1ull << paths) - 1, "neighbouring line bits miss a path");
      }
    }
  }

  void offer(const Load& load) {
    for (uint32_t i = 0; i < n_; ++i) {
      in_.out_ready[i] = 0;
      for (uint32_t c = 0; c < CLASSES; ++c) {
        in_.out_ready[i] |= uint32_t(this->dice(100) < load.p_out[c]) << c;
        if ((in_.valid[i] >> c) & 1)
          continue;
        // A packet once begun is finished.
        bool head = (left_[i][c] == 0);
        bool go = head ? (load.start ? load.start(i, c) : this->dice(100) < load.p_in[c])
                       : this->dice(100) < (load.p_in[c] ? load.p_in[c] : 100);
        if (!go)
          continue;
        auto& o = offers_[i][c];
        if (head) {
          Packet p;
          p.src  = i;
          p.cls  = c;
          p.dst  = load.dst(i, c);
          p.line = load.line(i, c) % keys_[c];
          p.len  = load.len(c);
          p.born = ref_.now();
          p.number = begun_++;
          pkt_[i][c]  = p;
          left_[i][c] = p.len;
          o.flit.dst = p.dst;
          o.sm       = sm_of_[p.dst];
          o.line     = p.line;
        }
        --left_[i][c];
        o.flit.head = head;
        o.flit.tail = (left_[i][c] == 0);
        o.flit.data = ++flits_ * 0x9e3779b1u;     // odd: every flit another number
        sent_[o.flit.data] = {pkt_[i][c], pkt_[i][c].len - 1 - left_[i][c]};
        in_.valid[i] |= 1u << c;
        in_.flit[i][c] = o.flit;
        in_.path[i][c] = vx_hash_sm2sm_path(o.line, o.flit.dst, cfg_.uplinks);
      }
    }
  }

  void cycle(const Load& load) {
    this->offer(load);
    const std::string at = std::string(what_) + ", cycle " + std::to_string(ref_.now());
    uint64_t now = ref_.now();
    auto dut = dut_.tick(in_, offers_);
    auto& ref = ref_.tick(in_);
    for (uint32_t i = 0; i < n_; ++i) {
      rep_.check(dut.in_ready[i] == ref.in_ready[i], at + ": input taken differs from the golden, SM " + std::to_string(i));
      rep_.check(dut.valid[i] == ref.valid[i], at + ": output valid differs from the golden, SM " + std::to_string(i));
      in_.valid[i] &= ~dut.in_ready[i];
      for (uint32_t c = 0; c < CLASSES; ++c) {
        if (!((dut.valid[i] >> c) & 1))
          continue;
        auto& f = dut.flit[i][c];
        if ((ref.valid[i] >> c) & 1) {
          auto& g = ref.flit[i][c];
          rep_.check(f.data == g.data && f.head == g.head && f.tail == g.tail, at + ": flit differs from the golden");
        }
        if ((in_.out_ready[i] >> c) & 1)
          this->arrive(at, now, i, c, f);
      }
    }
  }

  void arrive(const std::string& at, uint64_t now, uint32_t sm, uint32_t c, const Net::F& f) {
    auto it = sent_.find(f.data);
    rep_.check(it != sent_.end(), at + ": a flit nobody sent, or twice");
    if (it == sent_.end())
      return;
    auto p = it->second.first;
    uint32_t k = it->second.second;
    sent_.erase(it);
    rep_.check(p.dst == sm && p.cls == c, at + ": flit at the wrong SM or class");
    rep_.check(f.head == (k == 0) && f.tail == (k + 1 == p.len), at + ": wrong ends of a packet");
    auto& a = arriving_[sm][c];
    rep_.check(k == 0 ? a.second == 0 : (a.first == p.number && a.second == k), at + ": packets mixed or cut");
    a = {p.number, f.tail ? 0 : k + 1};
    ++got_;
    ++got_from_[p.src];
    if (!f.tail)
      return;
    took_ = now - p.born;
    if (c == 0) {
      auto& last = order_[(uint64_t(p.src) << 40) | (uint64_t(p.dst) << 32) | p.line];
      rep_.check(p.number + 1 > last, at + ": two requests for one line changed places");
      last = p.number + 1;
      auto& pair = pair_[p.src * n_ + p.dst];
      overtaken_ += (p.number + 1 < pair);
      pair = std::max(pair, p.number + 1);
    }
  }

  // Nothing more comes in, the SMs take everything.
  void drain() {
    Load quiet;
    quiet.p_in[0] = quiet.p_in[1] = 0;
    for (uint32_t t = 0; t < 20000 && !(sent_.empty() && this->all_whole()); ++t)
      this->cycle(quiet);
    rep_.check(sent_.empty(), std::string(what_) + ": flits left in the network");
    for (uint32_t t = 0; t < 100; ++t)
      this->cycle(quiet);
  }
  bool all_whole() const {
    for (auto& l : left_) if (l[0] || l[1]) return false;
    return true;
  }

  // One packet in an empty network, against cycles counted by hand: a link takes
  // one and its stages, a switch three. Every switch, and the SM, waits for the
  // whole packet before it passes it on.
  void alone() {
    what_ = "alone";
    uint32_t wires    = 2 * cfg_.stages[0] + 2 * cfg_.stages[1];
    uint32_t switches = cfg_.topology == sm2sm_ref::FLAT ? 1 : 3;
    std::set<uint32_t> lens = {1, cfg_.max_len[1]};
    for (uint32_t len : lens) {
      for (uint32_t c = 0; c < CLASSES; ++c) {
        bool done = false;
        Load load = this->uniform();
        load.dst   = [&](uint32_t, uint32_t) { return n_ - 1; };
        load.len   = [&](uint32_t) { return len; };
        load.start = [&](uint32_t src, uint32_t cls) { return src == 0 && cls == c && !done && (done = true); };
        for (uint32_t t = 0; t < 100; ++t)
          this->cycle(load);
        uint32_t hand = (switches + 1) + wires + 3 * switches + (len - 1) * (switches + 2);
        rep_.check(took_ == hand, "alone: " + std::to_string(took_) + " cycles, by hand " + std::to_string(hand));
        std::printf("  alone, class %u, %u flits: %u cycles\n", c, len, took_);
        this->drain();
      }
    }
  }

  void stalls() {
    static const uint32_t P_IN[]  = {80, 30, 95, 100};
    static const uint32_t P_OUT[] = {80, 95, 30, 100};
    for (uint32_t k = 0; k < 4; ++k) {
      what_ = "stalls";
      Load load = this->uniform();
      for (uint32_t c = 0; c < CLASSES; ++c) {
        load.p_in[c]  = P_IN[k];
        load.p_out[c] = P_OUT[k];
      }
      for (uint32_t t = 0; t < 3000; ++t)
        this->cycle(load);
      this->drain();
    }
    // The order is per line only: with several paths, packets for different lines
    // must have overtaken each other, or nothing here tested the promise.
    if (cfg_.topology == sm2sm_ref::PLANES && cfg_.uplinks > 1)
      rep_.check(overtaken_ != 0, "no packet of an SM pair overtook another");
    std::printf("  stalls: %llu packets, %llu overtaken by a later one of their pair\n",
                (unsigned long long)begun_, (unsigned long long)overtaken_);
  }

  // All SMs write few lines of two SMs, short packets after long ones.
  void same_line() {
    what_ = "same line";
    Load load = this->uniform();
    load.dst  = [&](uint32_t, uint32_t) { return this->dice(std::min(n_, 2u)); };
    load.line = [&](uint32_t, uint32_t) { return this->dice(3); };
    for (uint32_t t = 0; t < 3000; ++t)
      this->cycle(load);
    this->drain();
  }

  // Nobody takes one class: the other must go on as if that one were not there.
  void blocked(uint32_t cls) {
    what_ = "one class blocked";
    Load load = this->uniform();
    load.p_out[cls] = 0;
    for (uint32_t t = 0; t < 2000; ++t)
      this->cycle(load);
    uint64_t before = got_;
    for (uint32_t t = 0; t < 2000; ++t)
      this->cycle(load);
    double rate = double(got_ - before) / n_ / 2000;
    rep_.check(rate > 0.5, "with one class blocked the other gets only " + std::to_string(rate));
    std::printf("  class %u blocked: the other moves %.3f flits per SM and cycle\n", cls, rate);
    this->drain();
  }

  double rate(Load load, uint32_t span) {
    load.p_in[1] = 0;
    for (uint32_t t = 0; t < 500; ++t)
      this->cycle(load);
    uint64_t before = got_;
    got_from_.assign(n_, 0);
    for (uint32_t t = 0; t < span; ++t)
      this->cycle(load);
    double r = double(got_ - before) / n_ / span;
    slowest_ = double(*std::min_element(got_from_.begin(), got_from_.end())) / span;
    this->drain();
    return r;
  }

  void rates() {
    what_ = "rates";
    Load load = this->uniform();
    load.len = [this](uint32_t) { return cfg_.max_len[1]; };
    double random = this->rate(load, 30000);     // 6000 leave the mean uncertain by 0.01
    // Every SM offers the same, so every SM must get the same; 10 % for the dice.
    rep_.check(slowest_ >= 0.9 * random, "an SM falls behind the others: " + std::to_string(slowest_));
    std::printf("  whole lines to random SMs: the slowest SM sends %.3f flits per cycle\n", slowest_);
    double perm = 0;
    const uint32_t PERMS = 8;
    std::vector<uint32_t> to(n_);
    load.dst = [&](uint32_t src, uint32_t) { return to[src]; };
    for (uint32_t k = 0; k < PERMS; ++k) {
      for (uint32_t i = 0; i < n_; ++i)
        to[i] = i;
      bool away;
      do {
        std::shuffle(to.begin(), to.end(), rng_);
        away = true;
        for (uint32_t i = 0; i < n_ && cfg_.cpcs > 1; ++i)
          away = away && to[i] / cfg_.cpc_sms() != i / cfg_.cpc_sms();
      } while (!away);
      perm += this->rate(load, 3000) / PERMS;
    }
    std::printf("  whole lines: one partner %.3f, random %.3f flits per SM and cycle", perm, random);
    bool known = false;
    for (auto& t : TARGETS) {
      if (t.cpcs != cfg_.cpcs || t.tpcs != cfg_.tpcs || t.sms != cfg_.sms || t.topology != cfg_.topology
       || t.uplinks != cfg_.uplinks || t.depth != cfg_.depth[0])
        continue;
      known = true;
      std::printf(", targets %.2f and %.2f\n", t.perm, t.random);
      rep_.check(perm + 0.005 >= t.perm && random + 0.005 >= t.random, "rate below its target");
    }
    if (!known)
      std::printf(", no target for this shape\n");
  }

  // All SMs write whole lines into one. Its port takes a flit per cycle and must
  // never idle. The round robins divide it evenly over planes, over the links into
  // each, and the SMs of a CPC share its links evenly, so each has 1/n.
  void all_to_one() {
    if (n_ == 1)
      return;
    what_ = "all to one";
    Load load = this->uniform();
    load.dst = [](uint32_t, uint32_t) { return 0u; };
    load.len = [this](uint32_t) { return cfg_.max_len[1]; };
    double port = this->rate(load, 4000 * n_) * n_;
    rep_.check(port >= 0.99, "all write one SM, but its port idles: " + std::to_string(port));
    rep_.check(slowest_ * n_ >= 0.8, "all write one SM, one of them is starved: " + std::to_string(slowest_));
    std::printf("  all to one: its port takes %.3f flits per cycle, the slowest sender has %.2f of an equal share\n",
                port, slowest_ * n_);
    std::printf("  shares:");
    for (auto g : got_from_)
      std::printf(" %.2f", double(g) / 4000);
    std::printf("\n");
  }

  Load uniform() {
    Load load;
    load.dst  = [this](uint32_t, uint32_t) { return this->dice(n_); };
    load.line = [this](uint32_t, uint32_t) { return uint32_t(rng_()); };
    load.len  = [this](uint32_t c) { return 1 + this->dice(cfg_.max_len[c]); };
    return load;
  }

  Dut&        dut_;
  Report&     rep_;
  sm2sm_ref::NetCfg cfg_;
  Net         ref_;
  uint32_t    n_;
  std::mt19937 rng_;
  const char* what_ = "";
  std::array<uint32_t, CLASSES> keys_{};
  std::vector<uint32_t> sm_of_;                       // global index of an SM
  Net::In     in_;
  Offers      offers_;
  std::vector<std::array<uint32_t, CLASSES>> left_;   // flits of the open packet still to offer
  std::vector<std::array<Packet, CLASSES>>   pkt_;
  std::unordered_map<uint32_t, std::pair<Packet, uint32_t>> sent_;     // flits on their way
  std::vector<std::array<std::pair<uint64_t, uint32_t>, CLASSES>> arriving_;
  std::unordered_map<uint64_t, uint64_t> order_;      // last request per source, target and line
  std::unordered_map<uint64_t, uint64_t> pair_;       // last request per source and target
  std::vector<uint64_t> got_from_;                    // flits arrived, per source
  double      slowest_ = 0;                           // of the last rate(): flits per cycle of its slowest source
  uint64_t    begun_ = 0, overtaken_ = 0, got_ = 0;
  uint32_t    flits_ = 0;
  uint32_t    took_ = 0;
};

} // namespace sm2sm_cases
