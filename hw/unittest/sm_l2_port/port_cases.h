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
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include <VX_config.h>
#include <VX_types.h>
#include "sm_l2_port_ref.h"

// What the RTL bench (main.cpp) and the SimX twin (tests/unittest/sm_l2_port)
// do to an SM's port, and what it must answer in every cycle. The numbers in
// the cases are counted by hand; the golden only says how a cycle looks.

namespace port_cases {

namespace pr = packet_ref;
using sm_l2_port_ref::Ask;

constexpr uint32_t SRCS    = 3;          // the L1, the copy engine, the shared caches: half lines
constexpr uint32_t ENTRIES = VX_CFG_SM_L2_ENTRIES;
constexpr uint32_t THREADS = VX_CFG_NUM_THREADS;
constexpr uint32_t WARPS   = VX_CFG_NUM_WARPS;
constexpr uint64_t LINES   = (uint64_t(1) << VX_CFG_MEM_ADDR_WIDTH) / pr::LINE_SIZE;

struct Asked {
  Ask      ask;
  bool     is_unsigned = false;
  pr::Line data{};
  uint32_t tag = 0;        // of the source, 10 bits

  uint64_t uuid() const { return ((ask.line & 0xffffff) << 16) | tag; }
  bool fence() const { return ask.op == pr::FENCE || ask.op == pr::FLUSH; }
  bool io() const {
    if (this->fence())
      return false;
    uint64_t at = ask.line * pr::LINE_SIZE + pr::kth_sector(pr::code_bytes(ask.bytes).smask, 0) * pr::SECTOR_SIZE;
    return at >= VX_MEM_IO_BASE_ADDR && at < VX_MEM_IO_END_ADDR;
  }
};
using AskedPtr = std::shared_ptr<const Asked>;

struct Reply {
  uint32_t tag = 0, smask = 0;
  pr::Line data{};
};
using ReplyPtr = std::shared_ptr<const Reply>;

// How often of 8 cycles each side does its part; `cycles` 0: until all is done.
struct Phase {
  uint32_t cycles = 0;
  uint32_t offer[SRCS] = {8, 8, 8};
  uint32_t lane = 8;
  uint32_t back = 8;              // an answer that is due starts
  uint32_t taker[SRCS] = {8, 8, 8};
};

struct Case {
  std::string name;
  std::deque<AskedPtr> asks[SRCS];
  uint32_t latency = 1;           // from a request's last flit to its answer's first chance
  bool shuffle = false;           // answers in any order
  std::vector<Phase> phases = {Phase{}};
};

// What happened, by cycle.
struct Log {
  std::vector<uint64_t> head[SRCS], answer[SRCS];
  std::vector<uint32_t> head_src;
  uint64_t first_flit = 0, last_flit = 0, flits = 0, first_push = 0, pushes = 0, reply_bytes = 0;
  uint64_t max_open = 0;          // answers owed by the L2
};

class World {
public:
  using Ref = sm_l2_port_ref::PortRef<AskedPtr, ReplyPtr>;

  World(const pr::Node& self, uint32_t seed)
    : self(self)
    , ref({SRCS, ENTRIES})
    , rng_(seed) {}

  const pr::Node self;
  Ref  ref;
  Log  log;
  uint64_t checks = 0, errors = 0;

  void load(Case c) {
    case_ = std::move(c);
    ref.reset();
    log = Log{};
    now_ = phase_at_ = 0;
    phase_ = 0;
    open_.clear();
    expect_.clear();
    reply_.reset();
    std::fill(offer_, offer_ + SRCS, false);
    left_ = 0;
    for (auto& q : case_.asks)
      left_ += q.size();
  }

  void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++errors <= 20)
      std::printf("ERROR: %s, cycle %lu: %s\n", case_.name.c_str(), (unsigned long)now_, what.c_str());
  }
  void compare(uint64_t got, uint64_t want, const char* what) {
    ++checks;
    if (got != want && ++errors <= 20)
      std::printf("ERROR: %s, cycle %lu: %s is 0x%lx, not 0x%lx\n", case_.name.c_str(), (unsigned long)now_, what,
                  (unsigned long)got, (unsigned long)want);
  }

  bool done() const {
    return left_ == 0 && open_.empty() && ref.req_idle() && ref.rsp_idle() && !reply_;
  }

  // This cycle's inputs.
  void begin() {
    while (phase_ + 1 < case_.phases.size() && now_ - phase_at_ >= case_.phases[phase_].cycles) {
      ++phase_;
      phase_at_ = now_;
    }
    auto& p = case_.phases[phase_];
    std::vector<bool> valid(SRCS);
    for (uint32_t s = 0; s < SRCS; ++s) {
      const bool before = offer_[s];
      offer_[s] = before || (!case_.asks[s].empty() && this->often(p.offer[s]));
      fresh_[s] = offer_[s] && !before;
      taker_[s] = this->often(p.taker[s]);
      valid[s] = offer_[s];
    }
    lane_ = this->often(p.lane);
    if (!reply_ && this->often(p.back)) {
      uint32_t due = 0;
      while (due < open_.size() && open_[due].due <= now_)
        ++due;
      if (due != 0) {
        const uint32_t i = case_.shuffle ? rng_() % due : 0;
        auto r = std::make_shared<Reply>();
        r->tag   = open_[i].tag;
        r->smask = open_[i].smask;
        for (auto& b : r->data)
          b = rng_();
        reply_ = std::move(r);
        reply_of_ = open_[i].asked;
        open_.erase(open_.begin() + i);
      }
    }
    pushed_ = ref.pick(valid);
  }

  const Asked* offered(uint32_t s) const { return offer_[s] ? case_.asks[s].front().get() : nullptr; }
  bool fresh(uint32_t s) const { return fresh_[s]; }     // offered for the first time
  bool lane() const { return lane_; }
  bool taker(uint32_t s) const { return taker_[s]; }
  const ReplyPtr& reply() const { return reply_; }
  int  pushed() const { return pushed_; }

  // The payload that belongs into the flit.
  void flit_data(uint8_t* out) const {
    auto& e = ref.req();
    std::fill(out, out + pr::SECTOR_SIZE, 0);
    const uint32_t mask = pr::has_mask_flit(e.hdr.op, e.hdr.bytes);
    if (mask && ref.seq() == 0) {
      for (uint32_t b = 0; b < pr::LINE_SIZE; ++b)
        out[b / 8] |= uint8_t(e.req->ask.bytes[b]) << (b % 8);
    } else {
      const uint32_t k = pr::kth_sector(e.hdr.smask, ref.seq() - mask);
      std::copy_n(e.req->data.begin() + k * pr::SECTOR_SIZE, pr::SECTOR_SIZE, out);
    }
  }

  // The cycle passes.
  void end() {
    if (pushed_ >= 0) {
      auto a = case_.asks[pushed_].front();
      if (log.pushes++ == 0)
        log.first_push = now_;
      ref.push(pushed_, sm_l2_port_ref::header(a->ask, self), a);
      case_.asks[pushed_].pop_front();
      offer_[pushed_] = false;
      --left_;
    }
    if (ref.req_valid() && lane_) {
      auto& e = ref.req();
      if (log.flits++ == 0)
        log.first_flit = now_;
      log.last_flit = now_;
      if (ref.seq() == 0) {
        log.head[e.src].push_back(now_);
        log.head_src.push_back(e.src);
      }
      if (ref.seq() + 1 == ref.len() && sm_l2_port_ref::answered(e.hdr.op)) {
        for (auto& o : open_)
          this->check(o.tag != ref.tag(), "a tag in use twice");
        open_.push_back({now_ + case_.latency, ref.tag(), e.hdr.smask, e.req});
        log.max_open = std::max<uint64_t>(log.max_open, open_.size());
      }
      ref.take_req();
    }
    if (reply_ && ref.rsp_ready()) {
      ref.arrive(reply_->tag, reply_);
      expect_.push_back({reply_of_, reply_});
      log.reply_bytes += pr::sectors_of(reply_->smask) * pr::SECTOR_SIZE;
      reply_.reset();
    }
    if (auto& a = ref.answer(); a && taker_[a->to.src]) {
      this->check(!expect_.empty() && expect_.front().first == a->to.req && expect_.front().second == a->rsp,
                  "an answer for another request");
      if (!expect_.empty())
        expect_.pop_front();
      log.answer[a->to.src].push_back(now_);
      ref.take_rsp();
    }
    ref.edge();
    ++now_;
  }

private:
  struct Open {
    uint64_t due;
    uint32_t tag, smask;
    AskedPtr asked;
  };

  bool often(uint32_t of8) { return of8 >= 8 || (rng_() % 8) < of8; }

  Case case_;
  std::mt19937 rng_;
  uint64_t now_ = 0, phase_at_ = 0, left_ = 0;
  uint32_t phase_ = 0;
  bool offer_[SRCS] = {}, fresh_[SRCS] = {}, taker_[SRCS] = {}, lane_ = false;
  int  pushed_ = -1;
  std::deque<Open> open_;
  std::deque<std::pair<AskedPtr, ReplyPtr>> expect_;
  ReplyPtr reply_;
  AskedPtr reply_of_;
};

///////////////////////////////////////////////////////////////////////////////

class Cases {
public:
  // `play` takes a loaded World to its end in the design under test.
  Cases(World& w, std::function<void()> play) : w_(w), play_(std::move(play)), rng_(5) {}

  void all() {
    this->reads();
    this->stores();
    this->single_flits();
    this->two_sources();
    this->three_sources();
    this->full_table();
    this->stopped_taker();
    this->stopped_lane();
    this->random();
  }

private:
  uint32_t rnd(uint32_t n) { return rng_() % n; }

  std::shared_ptr<Asked> ask(uint32_t op, const pr::ByteMask& bytes) {
    auto a = std::make_shared<Asked>();
    a->ask.op     = op;
    a->ask.line   = (rnd(8) == 0) ? rnd(64) : ((uint64_t(rng_()) << 32) | rng_()) % LINES;
    a->ask.bytes  = bytes;
    a->ask.warp   = rnd(WARPS);
    a->ask.thread = rnd(THREADS);
    a->tag        = rnd(1024);
    for (auto& b : a->data)
      b = rng_();
    return a;
  }

  static pr::ByteMask run_of(uint32_t first, uint32_t len) {
    pr::ByteMask m;
    for (uint32_t b = 0; b < len; ++b)
      m.set(first + b);
    return m;
  }
  static pr::ByteMask every(uint32_t step, uint32_t smask) {
    pr::ByteMask m;
    for (uint32_t b = 0; b < pr::LINE_SIZE; b += step)
      m[b] = (smask >> (b / pr::SECTOR_SIZE)) & 1;
    return m;
  }
  static pr::ByteMask sectors(uint32_t smask) { return every(1, smask); }

  AskedPtr atomic() {
    struct Op { uint32_t aop, kind; };   // kind 0: signed or unsigned
    static const std::vector<Op> ops = {
      {0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0},
    #ifdef VX_CFG_EXT_ZACAS_ENABLE
      {9, 0},
    #endif
    #ifdef VX_CFG_EXT_FPAMO_ENABLE
      {0x12, pr::ELEM_FLOAT}, {0x14, pr::ELEM_FLOAT}, {0x16, pr::ELEM_FLOAT}, {0x17, pr::ELEM_FLOAT},
      {0x13, pr::ELEM_BFLOAT}, {0x15, pr::ELEM_BFLOAT}, {0x18, pr::ELEM_BFLOAT}, {0x19, pr::ELEM_BFLOAT},
    #endif
    };
    static_assert(pr::ELEM_FLOAT != 0 && pr::ELEM_BFLOAT != 0);
    auto& op = ops[rnd(ops.size())];
    const uint32_t size = (VX_CFG_XLEN == 64 && rnd(2)) ? 8 : 4;
    auto a = this->ask(pr::AT_RET, run_of(rnd(pr::LINE_SIZE / size) * size, size));
    a->is_unsigned = (op.kind == 0) && rnd(2);
    a->ask.aop   = op.aop;
    a->ask.esize = (size == 8) ? 2 : 1;
    a->ask.ekind = op.kind ? op.kind : a->is_unsigned ? uint32_t(pr::ELEM_UNSIGNED) : uint32_t(pr::ELEM_SIGNED);
    return a;
  }

  AskedPtr any(uint32_t src) {
    if (src == 2)
      return this->ask(pr::RD, sectors(rnd(2) ? 3 : 12));
    const uint32_t some = 1 + rnd(15);
    switch (rnd(12)) {
    case 0:  return this->ask(pr::FENCE, {});
    case 1:  return this->ask(pr::FLUSH, {});
    case 2:
    case 3:  return this->atomic();
    case 4:  return this->ask(pr::WR, sectors(15));
    case 5:  return this->ask(pr::WR, sectors(some));
    case 6:  return this->ask(pr::WR, every(4, some));
    case 7: {
      const uint32_t a = rnd(pr::LINE_SIZE), b = rnd(pr::LINE_SIZE);
      return this->ask(pr::WR, run_of(std::min(a, b), std::max(a, b) - std::min(a, b) + 1));
    }
    case 8:  return this->ask(pr::RD, sectors(15));
    default: return this->ask(pr::RD, sectors(some));
    }
  }

  void play(Case c) {
    w_.load(std::move(c));
    play_();
    if (w_.errors >= 20) {     // the case did not end: its log is of no use
      std::printf("FAILED: %lu errors\n", (unsigned long)w_.errors);
      std::exit(1);
    }
  }

  template <typename F>
  static std::deque<AskedPtr> many(uint32_t n, F&& one) {
    std::deque<AskedPtr> q;
    for (uint32_t i = 0; i < n; ++i)
      q.push_back(one(i));
    return q;
  }

  // Cycles from the first to the last of n requests of one flit: the table lets
  // ENTRIES of them out, and an entry serves again after the L2's time, the
  // cycle in the reply queue and the one in which the entry is freed.
  static uint64_t span(uint64_t n, uint64_t latency) {
    return (n - 1) / ENTRIES * std::max<uint64_t>(latency + 2, ENTRIES) + (n - 1) % ENTRIES;
  }

  void reads() {
    static const char* const names[SRCS] = {"the L1", "the engine", "the shared caches"};
    const uint32_t masks[3][4] = {{1, 2, 4, 8}, {3, 12, 5, 10}, {15, 15, 15, 15}};
    for (uint32_t k = 0; k < 3; ++k) {
      const uint32_t n = 2048, latency = 100, bytes = 32u << k;
      for (uint32_t s = 0; s < SRCS; ++s) {
        if (s == 2 && bytes != 64)
          continue;
        Case c;
        c.name = std::to_string(bytes) + "-byte reads of " + names[s];
        c.latency = latency;
        c.asks[s] = many(n, [&](uint32_t i) { return this->ask(pr::RD, sectors(masks[k][i % (s == 2 ? 2 : 4)])); });
        const std::string name = c.name;
        this->play(std::move(c));
        auto& l = w_.log;
        w_.compare(l.flits, n, "the flits of the requests");
        w_.compare(l.reply_bytes, uint64_t(n) * bytes, "the bytes of the replies");
        w_.compare(l.head[s].back() - l.head[s].front(), span(n, latency), "the time of all requests");
        w_.compare(l.answer[s].back() - l.answer[s].front(), span(n, latency), "the time of all answers");
        // The request queue, the L2, the reply queue, the table.
        w_.compare(l.answer[s].front() - l.first_push, 1 + latency + 1 + 1, "the first answer's time");
        const double rate = double(l.reply_bytes) / (l.answer[s].back() - l.answer[s].front() + 1);
        std::printf("  %-32s %6.1f B/cycle\n", name.c_str(), rate);
        if (bytes == 128 && ENTRIES >= latency + 2)
          w_.check(rate >= 0.9 * 128, "less than 0.9 of 128 B/cycle");
      }
    }
  }

  void stores() {
    const struct { const char* name; pr::ByteMask bytes; uint32_t flits; } kinds[] = {
      {"whole-line stores",              sectors(15),    4},
      {"stores of two whole sectors",    sectors(10),    2},
      {"stores of a run in two sectors", run_of(10, 40), 2},
      {"stores of a word",               run_of(100, 4), 1},
      {"stores of scattered bytes",      every(4, 15),   5},
      {"scattered bytes in one sector",  every(4, 4),    2},
    };
    for (auto& k : kinds) {
      const uint32_t n = 500;
      Case c;
      c.name = k.name;
      c.asks[0] = many(n, [&](uint32_t) { return this->ask(pr::WR, k.bytes); });
      this->play(std::move(c));
      auto& l = w_.log;
      w_.compare(l.flits, n * k.flits, "the flits");
      w_.compare(l.last_flit - l.first_flit, n * k.flits - 1, "the time of all flits");
      w_.compare(l.answer[0].size(), 0, "answers to stores");
      std::printf("  %-32s %6.1f B/cycle\n", k.name, double(n * k.bytes.count()) / (l.last_flit - l.first_flit + 1));
    }
  }

  void single_flits() {
    for (uint32_t kind = 0; kind < 3; ++kind) {
      const uint32_t n = 1000;
      Case c;
      c.name = (kind == 0) ? "atomics" : (kind == 1) ? "fences" : "flushes";
      c.latency = 20;
      c.asks[0] = many(n, [&](uint32_t) {
        return (kind == 0) ? this->atomic() : AskedPtr(this->ask((kind == 1) ? pr::FENCE : pr::FLUSH, {}));
      });
      this->play(std::move(c));
      w_.compare(w_.log.flits, n, "the flits");
      w_.compare(w_.log.last_flit - w_.log.first_flit, span(n, 20), "the time of all flits");
      w_.compare(w_.log.answer[0].size(), n, "the answers");
    }
  }

  void two_sources() {
    const uint32_t n = 1024;
    for (uint32_t store = 0; store < 2; ++store) {
      Case c;
      c.name = store ? "stores of the L1, reads of the engine" : "reads of both";
      c.latency = 50;
      c.asks[0] = many(n, [&](uint32_t) { return this->ask(store ? pr::WR : pr::RD, sectors(15)); });
      c.asks[1] = many(n, [&](uint32_t) { return this->ask(pr::RD, sectors(15)); });
      this->play(std::move(c));
      auto& l = w_.log;
      bool turns = (l.head_src.size() == 2 * n);
      for (uint32_t i = 1; i < l.head_src.size(); ++i)
        turns = turns && l.head_src[i] != l.head_src[i - 1];
      w_.check(turns, "the sources do not take turns");
      if (!store) {
        w_.compare(l.last_flit - l.first_flit, span(2 * n, 50), "the time of all flits");
        continue;
      }
      // A store and a read are five flits; the table never fills.
      w_.compare(l.flits, 5 * n, "the flits");
      if (ENTRIES * 5 > 50 + 2 + 5)
        w_.compare(l.last_flit - l.first_flit, 5 * n - 1, "the time of all flits");
    }
  }

  void three_sources() {
    const uint32_t n = 1024;
    Case c;
    c.name = "reads of all";
    c.latency = 50;
    for (uint32_t s = 0; s < SRCS; ++s)
      c.asks[s] = many(n, [&](uint32_t i) { return this->ask(pr::RD, sectors(s == 2 ? (i % 2 ? 3 : 12) : 15)); });
    this->play(std::move(c));
    auto& l = w_.log;
    bool turns = (l.head_src.size() == SRCS * n);
    for (uint32_t i = 1; i < l.head_src.size(); ++i)
      turns = turns && l.head_src[i] == (l.head_src[i - 1] + 1) % SRCS;
    w_.check(turns, "the sources do not take turns");
    w_.compare(l.last_flit - l.first_flit, span(SRCS * n, 50), "the time of all flits");
    w_.compare(l.reply_bytes, uint64_t(n) * (128 + 128 + 64), "the bytes of the replies");
  }

  void full_table() {
    const uint32_t latency = 2 * ENTRIES;
    Case c;
    c.name = "a full table";
    c.latency = latency;
    c.asks[0] = many(4 * ENTRIES, [&](uint32_t) { return this->ask(pr::RD, sectors(15)); });
    this->play(std::move(c));
    auto& l = w_.log;
    w_.compare(l.max_open, ENTRIES, "the requests open at a time");
    w_.compare(l.last_flit - l.first_flit, 3 * (latency + 2) + ENTRIES - 1, "the time of all requests");

    // A store waits behind a read that finds no entry: the queue keeps its order.
    Case d;
    d.name = "a store behind a full table";
    d.latency = latency;
    d.asks[0] = many(ENTRIES + 2, [&](uint32_t i) { return this->ask(i <= ENTRIES ? pr::RD : pr::WR, sectors(1)); });
    this->play(std::move(d));
    w_.compare(l.head[0].at(ENTRIES) - l.head[0].front(), latency + 2, "the read that waits for an entry");
    w_.compare(l.head[0].at(ENTRIES + 1) - l.head[0].front(), latency + 3, "the store behind it");
  }

  // One source does not take its answers: the lane holds, the other sources'
  // answers wait behind, and requests leave until every entry is in use.
  void stopped_taker() {
    for (uint32_t s = 0; s < SRCS; ++s) {
      const uint32_t stop = 4 * ENTRIES + 200;
      Case c;
      c.name = "source " + std::to_string(s) + " takes no answer";
      c.latency = 10;
      for (auto& q : c.asks)
        q = many(2 * ENTRIES, [&](uint32_t) { return this->ask(pr::RD, sectors(3)); });
      Phase stopped;
      stopped.cycles = stop;
      stopped.taker[s] = 0;
      c.phases = {stopped, Phase{}};
      this->play(std::move(c));
      auto& l = w_.log;
      auto before = [&](const std::vector<uint64_t>& v) {
        return uint64_t(std::lower_bound(v.begin(), v.end(), stop) - v.begin());
      };
      uint64_t taken = 0, left = 0;
      for (uint32_t i = 0; i < SRCS; ++i) {
        w_.compare(l.answer[i].size(), 2 * ENTRIES, "the answers taken in all");
        taken += (i != s) ? before(l.answer[i]) : 0;
        left  += before(l.head[i]);
      }
      w_.check(taken < SRCS, "answers passed the one that waits");
      // The answer in front of its taker has given its entry back.
      w_.compare(left, ENTRIES + taken + 1, "the requests that left");
      w_.compare(l.answer[s].front(), stop, "the first answer's cycle");
    }
  }

  void stopped_lane() {
    const uint32_t n = 100, stop = 300;
    Case c;
    c.name = "the lane is stopped";
    c.asks[0] = many(n, [&](uint32_t) { return this->ask(pr::WR, sectors(15)); });
    Phase stopped;
    stopped.cycles = stop;
    stopped.lane = 0;
    c.phases = {stopped, Phase{}};
    this->play(std::move(c));
    w_.compare(w_.log.first_flit, stop, "the first flit's cycle");
    w_.compare(w_.log.last_flit - w_.log.first_flit, 4 * n - 1, "the time of all flits");
  }

  void random() {
    const struct { Phase p; uint32_t latency; } mixes[] = {
      {{0, {8, 8, 8}, 8, 8, {8, 8, 8}}, 40}, {{0, {8, 8, 1}, 6, 8, {8, 8, 8}}, 300}, {{0, {3, 5, 1}, 8, 8, {4, 8, 8}}, 10},
      {{0, {8, 8, 8}, 8, 4, {8, 4, 8}}, 1},  {{0, {1, 1, 1}, 8, 8, {8, 8, 8}}, 5},   {{0, {8, 2, 2}, 3, 6, {6, 6, 6}}, 80},
      {{0, {8, 8, 8}, 8, 8, {2, 2, 2}}, 1},  {{0, {5, 5, 5}, 5, 5, {5, 5, 5}}, 1},
    };
    for (auto& m : mixes) {
      for (uint32_t shuffle = 0; shuffle < 2; ++shuffle) {
        Case c;
        c.name = "random";
        c.latency = m.latency;
        c.shuffle = shuffle;
        c.phases = {m.p};
        for (uint32_t s = 0; s < SRCS; ++s)
          c.asks[s] = many(5000, [&](uint32_t) { return this->any(s); });
        this->play(std::move(c));
        w_.compare(w_.log.head_src.size(), 5000 * SRCS, "the requests that left");
      }
    }
  }

  World& w_;
  std::function<void()> play_;
  std::mt19937 rng_;
};

} // namespace port_cases
