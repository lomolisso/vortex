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

// The traffic of the slice benches: random mixes of every operation, lock
// loops, blocked links, and the loads whose rates count.

#include "l2_bench.h"

#include <numeric>
#include <unordered_set>

namespace l2_bench {

// Lines homed at the slice under test.
class Lines {
public:
  Lines(const Slice& s, uint64_t seed) : slice_(s), rng_(seed) {}

  uint64_t line(uint64_t n) const { return slice_.own_line(n); }

  // One that nobody had before.
  uint64_t fresh() {
    while (true) {
      uint64_t l = this->line(1024 + rng_() % (uint64_t(1) << 28));
      if (used_.insert(l).second)
        return l;
    }
  }

  std::vector<uint64_t> some(uint32_t n) {
    std::vector<uint64_t> out;
    while (out.size() < n)
      out.push_back(this->fresh());
    return out;
  }

  // `each` lines in every one of `sets` sets.
  std::vector<uint64_t> in_sets(uint32_t sets, uint32_t each) {
    std::map<uint32_t, uint32_t> have;
    while (have.size() < sets)
      have[rng_() % slice_.sets()] = 0;
    std::vector<uint64_t> out;
    while (out.size() < size_t(sets) * each) {
      uint64_t l = this->fresh();
      auto it = have.find(slice_.set_of(l));
      if (it != have.end() && it->second < each) {
        ++it->second;
        out.push_back(l);
      }
    }
    return out;
  }

private:
  const Slice& slice_;
  Rng   rng_;
  std::unordered_set<uint64_t> used_;
};

// SMs of this partition ask through the crossbar, others through the link. One
// partition alone splits its SMs, so that each still uses one input.
inline Node some_sm(const Slice& s, uint32_t side, Rng& rng) {
  Shape w = s.shape();
  Node n;
  if (w.parts > 1) {
    n.part = (side == XBAR) ? s.self().part : (s.self().part + 1 + rng() % (w.parts - 1)) % w.parts;
    n.index = rng() % w.part_sms;
  } else {
    uint32_t half = std::max(1u, w.part_sms / 2);
    n.index = rng() % half + (side == LINK ? w.part_sms - half : 0);
  }
  return n;
}

inline void push_target(const Shape& w, Packet& p, Rng& rng) {
  uint32_t groups = w.part_sms / w.group;
  p.push.group = {p.a.hdr.rqst.part, SM, uint32_t(rng() % groups) * w.group};
  p.push.rmask = 1 + rng() % ((uint64_t(1) << w.group) - 1);
  Ux::fields(w, p.push.ux, [&](auto& f, uint32_t bits) { f = rng() & ((uint64_t(1) << bits) - 1); });
}

///////////////////////////////////////////////////////////////////////////////

struct Mix {
  double rd = 0, push = 0, wr = 0, at = 0, lrsc = 0, fence = 0, inv = 0, flush = 0, io = 0;
  double foreign = 0;          // share of the above that belongs elsewhere
  double no_keep = 0;
  uint32_t burst = 1;          // an SM sends up to this many of a kind in a row
};

// Every operation, on lines of a pool.
class RandomGen : public Gen {
public:
  RandomGen(const Slice& s, const l2_ref::Golden& g, std::vector<uint64_t> pool, const Mix& m, uint64_t packets, uint64_t seed)
    : slice_(s), golden_(g), pool_(std::move(pool)), mix_(m), left_(packets), rng_(seed) {}

  bool finished() const override { return left_ == 0; }

  bool next(uint32_t side, Packet& p) override {
    if (left_ == 0)
      return false;
    --left_;
    auto& b = burst_[side];
    if (b.left == 0) {
      b.left = 1 + rng_() % mix_.burst;
      b.sm = some_sm(slice_, side, rng_);
      b.warp = rng_() % 64;
      b.kind = this->pick();
      b.foreign = chance(rng_, mix_.foreign);
      this->shape_of(b.op);
    }
    --b.left;
    auto& h = p.a.hdr;
    h = b.op;
    h.rqst = b.sm;
    h.aux.warp = b.warp;
    h.aux.thread = rng_() % 32;
    h.scope = rng_() % 4;
    h.home = {slice_.self().part, slice_.self().index};
    h.addr = pool_[rng_() % pool_.size()];
    switch (b.kind) {
    case 0: h.op = RD; h.smask = sectors(); h.hint = chance(rng_, mix_.no_keep); break;
    case 1: h.op = RD_PUSH; h.smask = sectors(); push_target(slice_.shape(), p, rng_); break;
    case 2: this->store(p); h.hint = chance(rng_, mix_.no_keep); break;
    case 3: this->atomic(p); break;
    case 4: this->reserved(p); break;
    case 8: this->io(p); break;
    default:
      h.op = (b.kind == 5) ? FENCE : (b.kind == 6) ? INV : FLUSH;
      h.smask = (rng_() % 3 == 0) ? sectors() : 0;
      if (rng_() % 8 == 0)
        this->low_line(h);
      b.left = 0;
      break;
    }
    if (b.foreign && h.op != FENCE && h.op != INV && h.op != FLUSH)
      this->send_away(side, h);
    return true;
  }

private:
  struct Burst {
    uint32_t left = 0, kind = 0, warp = 0;
    bool     foreign = false;
    Node     sm;
    ReqHdr   op;
  };

  uint32_t sectors() { return 1 + rng_() % 15; }

  uint32_t pick() {
    double w[] = {mix_.rd, mix_.push, mix_.wr, mix_.at, mix_.lrsc, mix_.fence, mix_.inv, mix_.flush, mix_.io};
    std::discrete_distribution<uint32_t> d(std::begin(w), std::end(w));
    return d(rng_);
  }

  // One instruction has one atomic operation for all its lanes.
  void shape_of(ReqHdr& h) {
    using namespace vortex;
    h = ReqHdr{};
    auto& x = h.aux;
    do {
      x.aop = rng_() % 25;
      x.esize = 1 + rng_() % 2;
    } while (x.aop < 2 || (x.aop > l2_ref::OP_MAX && !amo_ref::legal(x.aop, x.esize + 1)));
    bool bf = x.aop == amo_ref::OP_FADD2_BF || x.aop == amo_ref::OP_FMIN2_BF || x.aop == amo_ref::OP_FMAX2_BF;
    x.ekind = bf ? uint32_t(ELEM_BFLOAT) : amo_ref::is_fp(x.aop) ? uint32_t(ELEM_FLOAT) : uint32_t(rng_() % 2);
    h.op = rng_() % 2 ? AT : AT_RET;
  }

  void fill(Packet& p) {
    p.a.data = l2_ref::initial(rng_());
    p.a.hdr.ackw = rng_() % 2;
  }

  void store(Packet& p) {
    auto& h = p.a.hdr;
    auto& m = p.a.mask;
    h.op = WR;
    this->fill(p);
    uint32_t a = rng_() % LINE_SIZE, b = rng_() % LINE_SIZE;
    switch (rng_() % 7) {
    case 0: m.set(); break;
    case 1: m = byte_mask(sectors(), BYTES_SECTORS, 0, 0); break;
    case 2: for (uint32_t i = 0; i < 4; ++i) m.set((a & ~3u) + i); break;
    case 3: for (uint32_t i = std::min(a, b); i <= std::max(a, b); ++i) m.set(i); break;
    case 4: for (uint32_t i = 0; i < LINE_SIZE; ++i) m[i] = rng_() % 2; break;
    case 5:
      // Scattered bytes, with sectors named that get none.
      for (uint32_t i = 0; i < 6; ++i) m.set(rng_() % LINE_SIZE);
      h.bytes = BYTES_MASK;
      h.smask = code_bytes(m).smask | sectors();
      break;
    default:
      if (rng_() % 8)
        m = byte_mask(sectors(), BYTES_SECTORS, 0, 0);
      break;
    }
  }

  void atomic(Packet& p) {
    auto& x = p.a.hdr.aux;
    uint32_t bytes = 2u << x.esize, n = LINE_SIZE / bytes;
    this->fill(p);
    bool cas = (x.aop == vortex::amo_ref::OP_CAS);
    uint32_t one = rng_() % n, dense = rng_() % 3;
    for (uint32_t e = 0; e < n; ++e) {
      if (cas || dense == 0 ? e == one : dense == 1 || rng_() % 3 == 0) {
        for (uint32_t i = 0; i < bytes; ++i)
          p.a.mask.set(e * bytes + i);
      }
    }
    if (p.a.mask.none())
      p.a.mask = byte_mask(1, BYTES_RUN, 0, bytes - 1);
    if (cas && rng_() % 4) {
      const Line* now = golden_.mem.find(p.a.hdr.addr);
      Line first = now ? *now : l2_ref::initial(p.a.hdr.addr);
      std::copy_n(&first[one * bytes], bytes, &p.a.data[(one * bytes) ^ (SECTOR_SIZE / 2)]);
    }
  }

  // Load-reserved and store-conditional of the same few threads, most of them
  // in pairs.
  void reserved(Packet& p) {
    auto& h = p.a.hdr;
    auto& r = locks_[p.side][rng_() % 4];
    this->fill(p);
    h.op = AT_RET;
    bool sc = r.valid ? rng_() % 4 != 0 : rng_() % 8 == 0;
    if (!sc || !r.valid) {
      r.hdr = h;
      r.at = rng_() % (LINE_SIZE / 8) * 8;
    }
    h.rqst = r.hdr.rqst;
    h.addr = r.hdr.addr;
    h.aux = r.hdr.aux;
    h.aux.aop = sc ? l2_ref::OP_SC : l2_ref::OP_LR;
    h.aux.ekind = ELEM_SIGNED;
    r.valid = !sc;
    for (uint32_t i = 0; i < (2u << h.aux.esize); ++i)
      p.a.mask.set(r.at + i);
  }

  void io(Packet& p) {
    auto& h = p.a.hdr;
    Shape w = slice_.shape();
    uint64_t step = uint64_t(w.parts) * w.part_slices;
    uint64_t first = Lines(slice_, 0).line(0), end = VX_MEM_IO_END_ADDR / LINE_SIZE;
    first += (first == 0) ? step : 0;     // line 0 is only half I/O
    h.addr = first + step * (rng_() % std::min<uint64_t>(4, (end - first + step - 1) / step));
    p.io = true;
    if (rng_() % 2) {
      h.op = RD;
      h.smask = sectors();
    } else {
      this->store(p);
      h.bytes = BYTES_SECTORS;            // names only sectors that get bytes
      if (p.a.mask.none())
        p.a.mask.set(rng_() % LINE_SIZE);
    }
  }

  // A fence at an address of the I/O range is no I/O access. The sectors it
  // reads are memory's: line 0 is memory only below the range.
  void low_line(ReqHdr& h) {
    uint64_t line = Lines(slice_, 0).line(0);
    if (line == 0 && h.smask)
      h.smask = 1 + rng_() % 3;
    if (line == 0 || h.smask == 0)
      h.addr = line;
  }

  void send_away(uint32_t side, ReqHdr& h) {
    Shape w = slice_.shape();
    Node self = slice_.self();
    // What came over the link does not go back to where it came from.
    std::vector<uint32_t> to;
    for (uint32_t i = 0; i < w.parts; ++i) {
      if (i != self.part && (side == XBAR || i != h.rqst.part))
        to.push_back(i);
    }
    if (!to.empty())
      h.home.part = to[rng_() % to.size()];
  }

  struct Lock {
    bool     valid = false;
    uint32_t at = 0;
    ReqHdr   hdr;
  };

  const Slice& slice_;
  const l2_ref::Golden& golden_;
  std::vector<uint64_t> pool_;
  Mix      mix_;
  uint64_t left_;
  Rng      rng_;
  Burst    burst_[SIDES];
  Lock     locks_[SIDES][4];
};

class FlushGen : public Gen {
public:
  explicit FlushGen(const Slice& s) : self_(s.self()) {}
  bool finished() const override { return sent_; }
  bool next(uint32_t side, Packet& p) override {
    if (side != XBAR || sent_)
      return false;
    p.a.hdr.op = FLUSH;
    p.a.hdr.rqst = {self_.part, HUB, 0};
    p.a.hdr.home = {self_.part, self_.index};
    p.a.hdr.addr = 5;
    return sent_ = true;
  }

private:
  Node self_;
  bool sent_ = false;
};

// Threads that add one to a few counters with load-reserved and
// store-conditional, each trying until it has done its share.
class LockGen : public Gen {
public:
  // `together` threads in a row are one warp: its store-conditionals leave when
  // all its load-reserveds are answered, and the other way round. Beside them
  // the others go for the first line and nobody waits for them: `leave` threads
  // load-reserve once and go, `spin` threads do it for ever and never store, as
  // those that find a lock taken; both begin first. `busy` threads add for ever,
  // `quit` threads go after one try. A thread that is `slow` pauses after each
  // reply so many times as long as it waited for it.
  struct Others { uint32_t leave = 0, spin = 0, busy = 0, quit = 0, slow = 0; };

  LockGen(const Slice& s, std::vector<uint64_t> lines, uint32_t threads, uint32_t rounds, uint64_t seed, uint32_t together, Others o)
    : lines_(std::move(lines)), first_(o.leave + o.spin) {
    Rng rng(seed);
    uint32_t others = first_ + o.busy + o.quit;
    uint64_t adders = o.busy + o.quit + threads;
    most_tries_ = 8 * adders * adders * rounds * (1 + o.slow);
    for (uint32_t i = 0; i < others + threads; ++i) {
      Thread t;
      uint32_t k = i - others;
      if (i < others) {
        t.warp = i;
        t.needed = false;
        t.adds = (i >= first_);
        t.quits = (i >= first_ + o.busy);
        t.left = (i < o.leave) ? 1 : ~0u;
      } else {
        t.warp = i - k % together;
        t.size = together;
        t.left = rounds;
        t.slow = o.slow;
      }
      if (i > t.warp) {
        t.side = threads_[t.warp].side;
        t.sm = threads_[t.warp].sm;
      } else {
        t.side = (threads > 1) ? i / together % SIDES : XBAR;
        t.sm = some_sm(s, t.side, rng);
      }
      t.id = i;
      t.line = lines_[(i < others) ? 0 : (k + (others != 0)) % lines_.size()];
      threads_.push_back(t);
    }
    home_ = {s.self().part, s.self().index};
  }

  uint64_t tries = 0, added = 0;

  // An addition costs everybody a few tries at most, a certain one's has to wait
  // for as many of the others as there are.
  bool gave_up() const { return tries > most_tries_; }

  // Threads that did not get their share.
  std::string starved() const {
    uint64_t n = 0, least = ~uint64_t(0);
    for (auto& t : threads_) {
      if (t.needed && t.left != 0)
        ++n, least = std::min(least, t.tries);
    }
    return std::to_string(n) + " threads do not get through, one tried " + std::to_string(least) + " times; "
         + std::to_string(added) + " of " + std::to_string(tries) + " tries succeeded";
  }

  bool finished() const override {
    return this->gave_up() || std::all_of(threads_.begin(), threads_.end(), [](const Thread& t) { return !t.needed || t.left == 0; });
  }

  bool next(uint32_t side, Packet& p) override {
    if (this->finished())
      return false;
    ++now_[side];
    for (uint32_t k = 0; k < threads_.size(); ++k) {
      if (seen_ < first_ && (k + turn_[side]) % threads_.size() >= first_)
        continue;
      auto& t = threads_[(k + turn_[side]) % threads_.size()];
      if (t.side != side || t.waits || t.asked || t.left == 0 || now_[side] < t.next)
        continue;
      auto& h = p.a.hdr;
      h.op = AT_RET;
      h.rqst = t.sm;
      h.home = home_;
      h.addr = t.line;
      h.aux.warp = t.id / 32;
      h.aux.thread = t.id % 32;
      h.aux.esize = 1;
      h.aux.aop = t.held ? l2_ref::OP_SC : l2_ref::OP_LR;
      for (uint32_t i = 0; i < 4; ++i)
        p.a.mask.set(i);
      uint32_t v = t.value + 1;
      std::memcpy(p.a.data.data(), &v, 4);
      t.waits = t.asked = true;
      t.next = now_[side];
      turn_[side] = (turn_[side] + k + 1) % threads_.size();
      return true;
    }
    return false;
  }

  void reply(const Packet& p, const Line& data) override {
    auto& t = threads_[p.a.hdr.aux.warp * 32 + p.a.hdr.aux.thread];
    uint32_t v;
    std::memcpy(&v, data.data(), 4);
    t.waits = false;
    t.next = now_[t.side] + t.slow * (now_[t.side] - t.next);
    if (!t.adds) {
      seen_ += (seen_ < first_);
      t.asked = false;
      t.left -= (t.left == 1);
      return;
    }
    if (t.held) {
      ++tries;
      ++t.tries;
      added += (v == 0);
      t.left = t.quits ? 0 : t.left - (v == 0);
    }
    t.held = !t.held;
    t.value = v;
    this->step(p.a.hdr.aux.warp * 32 + p.a.hdr.aux.thread);
  }

private:
  struct Thread {
    uint32_t side = 0, id = 0, left = 0, value = 0;
    uint32_t warp = 0, size = 1;   // its first thread, and how many
    uint64_t line = 0, tries = 0;
    uint64_t next = 0;             // when it asked, then when it may again
    uint32_t slow = 0;
    Node     sm;
    bool     needed = true, adds = true, quits = false;
    bool     waits = false, asked = false, held = false;
  };

  void step(uint32_t id) {
    uint32_t from = threads_[id].warp, to = from + threads_[id].size;
    for (uint32_t i = from; i < to; ++i) {
      if (threads_[i].waits || (threads_[i].left != 0 && !threads_[i].asked))
        return;
    }
    for (uint32_t i = from; i < to; ++i)
      threads_[i].asked = false;
  }
  std::vector<uint64_t> lines_;
  std::vector<Thread> threads_;
  uint64_t most_tries_ = 0;
  uint32_t first_, seen_ = 0;
  Home     home_;
  uint32_t turn_[SIDES] = {};
  uint64_t now_[SIDES] = {};
};

///////////////////////////////////////////////////////////////////////////////

struct Case {
  const char* name;
  uint32_t sets, each;         // pool: lines per set in a few sets; 0 sets: `each` lines anywhere
  uint64_t packets;
  Mix      mix;
  Env      env;
};

inline Env env(double idle, double rsp, double fwd, double mem, double lrsp, double rate, uint32_t latency, uint32_t jitter) {
  Env e;
  e.idle = idle;
  e.rsp_stall[XBAR] = e.rsp_stall[LINK] = rsp;
  e.fwd_stall = fwd;
  e.mem_stall = mem;
  e.lrsp = lrsp;
  e.mem_rate = rate;
  e.mem_latency = latency;
  e.mem_jitter = jitter;
  return e;
}

inline std::vector<Case> random_cases() {
  Mix all;
  all.rd = 4; all.push = 1; all.wr = 4; all.at = 3; all.lrsc = 1; all.fence = 0.2; all.inv = 0.1; all.flush = 0.004;
  all.io = 0.3; all.foreign = 0.15; all.no_keep = 0.1;
  Mix warps = all;
  warps.burst = 32;
  Mix order = all;
  order.fence = 2; order.inv = 1; order.io = 2; order.flush = 0.05;
  Mix atomics;
  atomics.rd = 1; atomics.wr = 1; atomics.at = 6; atomics.lrsc = 2;
  Mix stores;
  stores.rd = 1; stores.wr = 6; stores.no_keep = 0.3;
  return {
    //                 sets each packets mix       idle rsp fwd mem lrsp rate  lat jitter
    {"few lines",         0,   3, 30000, all,     env(0,   0,   0,   0,   0,    64,   3,   0)},
    {"few lines, stalls", 0,   3, 30000, all,     env(0.3, 0.3, 0.5, 0.3, 0.1,  64,  40, 100)},
    {"few sets",          4,  13, 40000, all,     env(0,   0,   0,   0,   0,    64,   3,   0)},
    {"few sets, stalls",  4,  13, 40000, all,     env(0.1, 0.5, 0.9, 0.5, 0.2,  64, 100, 300)},
    {"few sets, slow",    2,  20, 20000, all,     env(0,   0.1, 0.1, 0,   0.05, 25.6, 327, 50)},
    {"many lines",        0, 9000, 60000, all,    env(0,   0,   0.2, 0,   0.05, 25.6, 327, 50)},
    {"warps",             0, 6000, 60000, warps,  env(0,   0.1, 0.2, 0.1, 0.05, 25.6, 327, 50)},
    {"warps, few sets",   3,  12, 40000, warps,   env(0,   0.3, 0.3, 0.3, 0.05, 25.6, 100, 90)},
    {"fences and I/O",    6,  10, 30000, order,   env(0.2, 0.2, 0.2, 0.2, 0.1,  25.6, 200, 200)},
    {"atomics",           2,  10, 40000, atomics, env(0,   0.1, 0,   0.1, 0,    64,  20,  40)},
    {"stores",            4,  12, 40000, stores,  env(0,   0,   0,   0.5, 0,    64,  20,  40)},
  };
}

// Flushes, compares the memory, and changes it behind the slice's back.
inline bool flush_and_compare(Slice& s, Bench& b, const std::vector<uint64_t>& pool) {
  FlushGen f(s);
  if (!b.run(f))
    return false;
  b.compare_memory();
  for (uint64_t l : pool) {
    if (b.rng() % 2)
      b.host_write(l);
  }
  return true;
}

inline void run_random(Slice& s, Report& rep, uint64_t seed, double scale = 1) {
  for (auto& c : random_cases()) {
    rep.where = c.name;
    Bench b(s, rep, seed);
    b.env = c.env;
    Lines lines(s, seed + 1);
    auto pool = c.sets ? lines.in_sets(c.sets, c.each) : lines.some(c.each);
    bool ok = true;
    for (uint32_t round = 0; round < 3 && ok; ++round) {
      RandomGen g(s, b.golden, pool, c.mix, uint64_t(c.packets * scale), seed * 100 + round);
      ok = b.run(g) && flush_and_compare(s, b, pool);
    }
    std::printf("%-20s %9llu cycles, %llu memory reads, %llu writes (KB)\n", c.name, (unsigned long long)b.count.cycles,
                (unsigned long long)b.count.mem_rd / 1024, (unsigned long long)b.count.mem_wr / 1024);
  }
}

// Every thread gets its counter up in the end; alone, at the first try.
inline void run_locks(Slice& s, Report& rep, uint64_t seed) {
  // Lines `near` each other share the place of a reservation.
  struct Run { uint32_t threads, lines, rounds; bool all, near; uint32_t together; LockGen::Others o; };
  std::vector<Run> runs = {
    {1, 1, 50, true, false, 1, {}},     {8, 8, 50, false, false, 1, {}},     {2, 1, 200, false, false, 1, {}},
    {64, 4, 20, false, false, 1, {}},   {256, 1, 1, false, false, 1, {}},    {32, 1, 4, false, false, 32, {}},
    {512, 1, 1, false, false, 32, {}},  {1024, 1, 1, false, false, 32, {}},  {512, 2, 1, false, true, 32, {}},
    {1, 1, 4, false, false, 1, {1, 0}}, {3, 1, 20, false, false, 1, {8, 0}}, {4, 1, 20, false, false, 1, {1, 0, 0, 16}},
    {1, 1, 20, false, false, 1, {0, 1}}, {8, 1, 20, false, false, 1, {0, 8}}, {1, 2, 20, false, true, 1, {0, 1}},
    {8, 2, 20, false, true, 1, {0, 8}}, {1, 2, 20, false, true, 1, {0, 0, 31}},
    {2, 2, 20, false, true, 1, {1, 1, 8, 32}},
    {4, 2, 20, false, true, 1, {0, 64, 16}},
    // Everybody wants another line, and all of them have one place.
    {64, 64, 4, false, true, 1, {}}, {256, 256, 1, false, true, 1, {}}, {512, 512, 1, false, true, 32, {}},
    {200, 200, 2, false, true, 1, {4, 4, 4, 40}},
  };
  // A few that take turns in a fixed rhythm may always miss the same one.
  for (uint32_t busy = 1; busy <= 9; ++busy)
    runs.push_back({1, 2, 20, false, true, 1, {0, 0, busy}});
  for (uint32_t busy : {1, 2, 3, 8, 32}) {
    for (uint32_t slow : {1, 4, 16})
      runs.push_back({1, 2, 10, false, true, 1, {0, 0, busy, 0, slow}});
  }
  for (auto& r : runs) {
    auto some = [](uint32_t n, const char* what) { return n ? ", " + std::to_string(n) + what : std::string(); };
    rep.where = "locks, " + std::to_string(r.threads) + " threads on " + std::to_string(r.lines) + (r.near ? " lines of one set" : " lines")
              + (r.together > 1 ? ", in warps" : "") + some(r.o.leave, " have left") + some(r.o.spin, " only reserve")
              + some(r.o.busy, " never stop") + some(r.o.quit, " try once") + some(r.o.slow, " times slower");
    Bench b(s, rep, seed);
    b.env.mem_latency = 20;
    auto lines = r.near ? Lines(s, seed).in_sets(1, r.lines) : Lines(s, seed).some(r.lines);
    uint64_t before = 0, after = 0;
    auto word = [&](uint64_t l) { uint32_t v; std::memcpy(&v, b.golden.mem.at(l).data(), 4); return v; };
    for (uint64_t l : lines)
      before += word(l);
    LockGen g(s, lines, r.threads, r.rounds, seed, r.together, r.o);
    if (!b.run(g))
      continue;
    if (!rep.check(!g.gave_up(), g.starved()))
      continue;
    for (uint64_t l : lines)
      after += word(l);
    rep.check(uint32_t(after - before) == uint32_t(g.added), "the counters are wrong");
    rep.check(!r.all || g.tries == g.added, "a store-conditional failed though nobody else was there");
    std::printf("%-62s %llu tries for %llu additions\n", rep.where.c_str(), (unsigned long long)g.tries, (unsigned long long)g.added);
  }
}

// Packets in a given order, as fast as each input takes them.
class ListGen : public Gen {
public:
  explicit ListGen(const Slice& s) : slice_(s) {}

  Packet& add(uint32_t side, uint32_t op, uint64_t line, uint32_t smask, uint32_t sm = 0) {
    Shape w = slice_.shape();
    Packet p;
    auto& h = p.a.hdr;
    h.op = op;
    h.rqst = {slice_.self().part, SM, sm % w.part_sms};
    if (side == LINK && w.parts > 1)
      h.rqst.part = (h.rqst.part + 1) % w.parts;
    h.home = {slice_.self().part, slice_.self().index};
    h.addr = line;
    h.smask = smask;
    h.scope = 1;
    h.aux.aop = l2_ref::OP_ADD;
    h.aux.esize = 1;
    if (has_payload(op)) {
      p.a.mask = byte_mask(smask, BYTES_SECTORS, 0, 0);
      p.a.data = l2_ref::initial(++values_);
    }
    list_[side].push_back(p);
    return list_[side].back();
  }

  uint32_t answered[SIDES] = {};

  bool finished() const override { return list_[XBAR].empty() && list_[LINK].empty(); }
  bool next(uint32_t side, Packet& p) override {
    if (list_[side].empty())
      return false;
    p = list_[side].front();
    p.side = side;
    list_[side].pop_front();
    return true;
  }
  void reply(const Packet& p, const Line&) override { ++answered[p.side]; }

private:
  const Slice& slice_;
  std::deque<Packet> list_[SIDES];
  uint64_t values_ = uint64_t(1) << 50;
};

// One program reserves and does not store, or stores what it has not reserved,
// and ends. After the flush each line is free for a hart that tries only once.
inline void run_next_program(Slice& s, Report& rep, uint64_t seed) {
  rep.where = "one try after another program";
  struct TryGen : public ListGen {
    using ListGen::ListGen;
    uint32_t failed = 0;
    void add(uint64_t line, uint32_t aop, uint32_t sm) {
      auto& p = ListGen::add(XBAR, AT_RET, line, 1, sm);
      p.a.hdr.aux.aop = aop;
      p.a.mask = byte_mask(1, BYTES_RUN, 0, 3);
    }
    void reply(const Packet& p, const Line& data) override {
      ListGen::reply(p, data);
      failed += (p.a.hdr.aux.aop == l2_ref::OP_SC && data[0] != 0);
    }
  };
  Bench b(s, rep, seed);
  auto lines = Lines(s, seed).some(256);
  for (uint32_t left = 1; left <= 3; ++left) {
    TryGen before(s), after(s);
    for (uint64_t l : lines) {
      if (left & 1)
        before.add(l, l2_ref::OP_LR, 0);
      if (left & 2)
        before.add(l, l2_ref::OP_SC, 1);
      after.add(l, l2_ref::OP_LR, 2);
      after.add(l, l2_ref::OP_SC, 2);
    }
    if (!b.run(before) || !flush_and_compare(s, b, {}) || !b.run(after))
      return;
    rep.check(after.failed == 0, std::to_string(after.failed) + " of 256 single tries failed after "
                               + (left == 1 ? "reservations" : left == 2 ? "failures" : "reservations and failures"));
  }
  flush_and_compare(s, b, {});
}

// A flush walks over the ways only if a line came in since the last one did.
inline void run_flush_again(Slice& s, Report& rep, uint64_t seed) {
  Bench b(s, rep, seed);
  Lines lines(s, seed);
  auto flush = [&](const std::string& what, bool nothing) {
    rep.where = "flush " + what;
    Counts before = b.count;
    bool ok = flush_and_compare(s, b, {});
    Counts c = b.count - before;
    // One that finds nothing goes through the queues and the tag pipe only.
    if (nothing)
      rep.check(c.cycles <= 64 && c.mem_wr == 0, "took " + std::to_string(c.cycles) + " cycles and wrote " + std::to_string(c.mem_wr) + " bytes");
    std::printf("flush %-42s %6llu cycles, %llu bytes written\n", what.c_str(), (unsigned long long)c.cycles, (unsigned long long)c.mem_wr);
    return ok;
  };
  auto one = [&](uint32_t op, uint64_t line, uint32_t bytes, bool no_keep) {
    ListGen g(s);
    auto& p = g.add(XBAR, op, line, 1);
    p.a.hdr.hint = no_keep;
    if (bytes)
      p.a.mask = byte_mask(1, BYTES_RUN, 0, bytes - 1);
    return b.run(g);
  };
  if (!flush("after reset", true))
    return;

  struct First { const char* name; uint32_t op, bytes; bool no_keep; };
  for (auto& f : std::vector<First>{{"a read", RD, 0, false}, {"a read that is not kept", RD, 0, true}, {"a store of a sector", WR, 0, false},
                                    {"a store of a word", WR, 4, false}, {"a store that is not kept", WR, 0, true}, {"an atomic", AT, 4, false}}) {
    uint64_t line = lines.fresh();
    std::string name = f.name;
    if (!one(f.op, line, f.bytes, f.no_keep) || !flush("after " + name, false) || !flush("right behind", true) || !flush("and once more", true))
      return;
    b.host_write(line);
    rep.where = "after a flush of " + name;
    if (!one(RD, line, 0, false) || !flush("after its line was read again", false))
      return;
  }

  // More lines than fit, so that every way is in use.
  ListGen all(s);
  auto many = lines.some(2 * s.sets() * s.ways());
  for (uint32_t n = 0; n < many.size(); ++n)
    all.add(n % 2, (n % 3) ? WR : RD, many[n], 1u << (n % 4));
  if (!b.run(all) || !flush("of a full slice", false) || !flush("right behind it", true))
    return;
  ListGen reads(s);
  for (uint32_t n = many.size() - 64; n < many.size(); ++n) {
    b.host_write(many[n]);
    reads.add(XBAR, RD, many[n], 15);
  }
  rep.where = "after the flush of a full slice";
  if (!b.run(reads) || !flush("after a few reads", false))
    return;

  // The first misses come straight behind a flush, and from the other side at
  // any time of it.
  for (uint32_t n = 0; n < 8; ++n) {
    ListGen g(s);
    for (uint32_t i = 0; i < n; ++i)
      g.add(XBAR, WR, lines.fresh(), 1);
    g.add(XBAR, FLUSH, 0, 0);
    g.add(XBAR, WR, lines.fresh(), 1);
    for (uint32_t i = 0; i < 40 * (n / 4); ++i)
      g.add(LINK, WR, lines.fresh(), 1);
    rep.where = "stores behind a flush";
    if (!b.run(g) || !flush("after stores straight behind one", false) || !flush("right behind that", true))
      return;
  }
}

// A read waits for one sector while another of its sectors is there: what
// comes later to the one that is there has to wait behind it.
inline void run_behind_waiting(Slice& s, Report& rep, uint64_t seed) {
  rep.where = "store behind a waiting read";
  for (uint32_t latency : {0, 3, 20, 100}) {
    Bench b(s, rep, seed);
    b.env.mem_latency = latency;
    ListGen g(s);
    Lines lines(s, seed);
    for (uint32_t n = 0; n < 64; ++n) {
      uint64_t x = lines.fresh();
      uint32_t here = 1u << (n % 4), away = 1u << ((n + 1 + n / 4 % 3) % 4);
      g.add(XBAR, WR, x, here);
      for (uint32_t gap = 0; gap < n % 7; ++gap)
        g.add(XBAR, RD, lines.fresh(), 15);
      g.add(XBAR, RD, x, here | away);
      g.add(XBAR, WR, x, here);
      g.add(XBAR, RD, x, here);
      g.add(XBAR, AT_RET, x, here | (n & 16 ? away : 0));
      g.add(XBAR, RD, x, 15);
    }
    b.run(g);
    flush_and_compare(s, b, {});
  }
}

// A whole store waits behind a read of another sector. A read of what it stores
// waits too, and must not send for the sector: memory's copy would come last.
inline void run_behind_store(Slice& s, Report& rep, uint64_t seed) {
  rep.where = "read behind a waiting store";
  for (uint32_t latency : {0, 3, 20, 100}) {
    Bench b(s, rep, seed);
    b.env.mem_latency = latency;
    ListGen g(s);
    Lines lines(s, seed);
    std::vector<uint64_t> pool;
    for (uint32_t n = 0; n < 256; ++n) {
      uint64_t x = lines.fresh();
      uint32_t first = 1u << (n % 4), other = 1u << ((n + 1 + n / 4 % 3) % 4);
      pool.push_back(x);
      g.add(XBAR, RD, x, first);
      g.add(XBAR, WR, x, first | other);
      for (uint32_t gap = 0; gap < n % 11; ++gap)
        g.add(LINK, RD, pool[(n * 7 + gap) % pool.size()], 15);
      g.add(XBAR, RD, x, other);
      g.add(XBAR, RD, x, 15);
    }
    b.run(g);
    flush_and_compare(s, b, pool);
  }
}

// A miss reads the rest of its block too: what comes next to the block sends
// nothing to memory, also while the block is on its way. A sector that was
// written before is not read, and one that is written meanwhile keeps its value.
inline void run_blocks(Slice& s, Report& rep, uint64_t seed) {
  rep.where = "blocks";
  const uint32_t bytes = s.fetch_bytes(), per = bytes / SECTOR_SIZE;
  enum Rest { LATER, AT_ONCE, SOON, STORED_AT_ONCE, WRITTEN };
  const uint32_t soon = 70;           // packets later, when one of two sectors may have come
  for (uint32_t latency : {0, 3, 20, 100}) {
    for (uint32_t rest : {LATER, AT_ONCE, SOON, STORED_AT_ONCE, WRITTEN}) {
      Bench b(s, rep, seed);
      b.env.mem_latency = latency;
      b.env.mem_jitter = (rest == SOON) ? latency : 0;
      ListGen g(s);
      Lines lines(s, seed);
      std::vector<uint64_t> pool;
      std::vector<uint32_t> block;
      uint64_t want = 0;
      const uint32_t n = 240;
      auto other = [&](uint32_t i) { return block[i] & ~(1u << (i % SECTORS)); };
      for (uint32_t i = 0; i < n; ++i) {
        pool.push_back(lines.fresh());
        block.push_back(((1u << per) - 1) << (i % SECTORS / per * per));
        if (rest == WRITTEN && other(i))
          g.add(XBAR, WR, pool[i], other(i));
      }
      b.run(g);
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t one = 1u << (i % SECTORS);
        if (i % 3 == 2) {
          g.add(XBAR, WR, pool[i], one).a.mask = byte_mask(one, BYTES_RUN, 4, 11);
        } else {
          g.add(XBAR, i % 3 ? AT_RET : RD, pool[i], one);
        }
        if (rest == AT_ONCE && other(i))
          g.add(i % 2 ? LINK : XBAR, RD, pool[i], other(i));
        if (rest == SOON && i >= soon && other(i - soon))
          g.add(XBAR, RD, pool[i - soon], other(i - soon));
        if (rest == STORED_AT_ONCE && other(i))
          g.add(XBAR, WR, pool[i], other(i));
        want += (rest == WRITTEN) ? SECTOR_SIZE : bytes;
      }
      b.run(g);
      for (uint32_t i = 0; i < n; ++i)
        g.add(XBAR, RD, pool[i], block[i]);
      b.run(g);
      rep.check(b.count.mem_rd == want, "memory sent " + std::to_string(b.count.mem_rd) + " bytes, not " + std::to_string(want));
      flush_and_compare(s, b, pool);
    }
  }
}

// Every line of a full set is dirty, and what leaves is asked for again at
// once: the fetch may not pass the write-back.
inline void run_victim_again(Slice& s, Report& rep, uint64_t seed) {
  rep.where = "victim asked for again";
  struct { double rate, stall; uint32_t sets; } runs[] = {{128, 0, 1}, {4, 0, 1}, {4, 0, 4}, {64, 0.8, 1}};
  for (auto& r : runs) {
    Bench b(s, rep, seed);
    b.env.mem_latency = 3;
    b.env.mem_rate = r.rate;
    b.env.mem_stall = r.stall;
    ListGen g(s);
    auto pool = Lines(s, seed).in_sets(r.sets, s.ways() + 1);
    for (uint32_t round = 0; round < 40; ++round) {
      for (uint64_t x : pool)
        g.add(XBAR, WR, x, round % 3 ? 15 : 1u << (round % 4));
      for (uint64_t x : pool)
        g.add(XBAR, RD, x, 15);
    }
    b.run(g);
    flush_and_compare(s, b, pool);
  }
}

// A memory that takes nothing more until its one or two open reads are over,
// and writes slowly. Every miss drives out a dirty line, so a slice that takes
// a fill only when a write can leave waits for ever.
inline void run_few_reads(Slice& s, Report& rep, uint64_t seed) {
  rep.where = "few open reads";
  struct { uint32_t reads, latency; double rate, stall; } runs[] = {
    {1, 100, 4, 0.8}, {2, 100, 4, 0.8}, {1, 0, 64, 0}, {2, 3, 1, 0},
  };
  for (auto& r : runs) {
    Bench b(s, rep, seed);
    b.env.mem_reads = r.reads;
    b.env.mem_latency = r.latency;
    b.env.mem_rate = r.rate;
    b.env.mem_stall = r.stall;
    // Each input goes round more lines of a set than it has ways, so that it
    // misses however far one input runs ahead of the other.
    auto pool = Lines(s, seed).in_sets(std::min(4u, s.sets()), 2 * (s.ways() + 5));
    std::map<uint32_t, uint32_t> seen;
    std::vector<uint32_t> sides;
    for (uint64_t l : pool)
      sides.push_back(seen[s.set_of(l)]++ % 2);
    ListGen g(s);
    for (uint32_t round = 0; round < 6; ++round) {
      for (uint32_t n = 0; n < pool.size(); ++n) {
        uint32_t side = sides[n];
        switch ((n + round) % 3) {
        case 0:
          g.add(side, AT_RET, pool[n], 15);
          break;
        case 1: {
          // A byte is missing in each sector, so all four have to be fetched.
          auto& mask = g.add(side, WR, pool[n], 15).a.mask;
          for (uint32_t b = n % SECTOR_SIZE; b < LINE_SIZE; b += SECTOR_SIZE)
            mask.reset(b);
          break;
        }
        default:
          g.add(side, RD, pool[n], 15);
          g.add(side, WR, pool[n], 1u << (n % 4));
          break;
        }
      }
    }
    if (!b.run(g) || !flush_and_compare(s, b, pool))
      return;
    // Whole lines came, and every one of them left dirty.
    rep.check(b.count.mem_rd >= 5 * pool.size() * LINE_SIZE, "few misses");
    rep.check(b.count.mem_wr * 4 >= b.count.mem_rd, "few dirty victims");
    std::printf("%u open reads at most: %llu cycles for %llu KB read and %llu KB written\n", r.reads, (unsigned long long)b.count.cycles,
                (unsigned long long)b.count.mem_rd / 1024, (unsigned long long)b.count.mem_wr / 1024);
    Mix all;
    all.rd = 4; all.push = 1; all.wr = 4; all.at = 3; all.lrsc = 1; all.fence = 0.2; all.inv = 0.1; all.flush = 0.01; all.io = 0.3;
    RandomGen mixed(s, b.golden, pool, all, 2000, seed);
    if (!b.run(mixed) || !flush_and_compare(s, b, pool))
      return;
  }
}

// More I/O accesses than a slice can have open stop their own input only.
inline void run_many_io(Slice& s, Report& rep, uint64_t seed) {
  rep.where = "I/O beside hits";
  Bench b(s, rep, seed);
  ListGen g(s);
  Lines lines(s, seed);
  auto pool = lines.some(50);
  for (uint64_t x : pool)
    g.add(LINK, RD, x, 15);
  b.run(g);
  uint64_t step = lines.line(1) - lines.line(0), first = lines.line(0) + (lines.line(0) ? 0 : step);
  for (uint32_t n = 0; n < 40; ++n)
    g.add(XBAR, n % 3 ? RD : WR, first + n % 2 * step, 1u << (n % 4), n).io = true;
  for (uint32_t n = 0; n < 500; ++n)
    g.add(LINK, RD, pool[n % 50], 15);
  b.run(g, 1000);
  rep.check(g.answered[LINK] == 550, "I/O held up the other input, " + std::to_string(g.answered[LINK] - 50) + " of 500 answered");
  b.run(g);
}

// While the link takes nothing, requests that belong here go on, and the
// waiting ones leave when it opens.
class BesideGen : public Gen {
public:
  BesideGen(const Slice& s, std::vector<uint64_t> lines) : slice_(s), lines_(std::move(lines)) {}
  uint64_t answered = 0;
  bool finished() const override { return sent_ == 500; }
  bool next(uint32_t side, Packet& p) override {
    if (side != XBAR || sent_ == 500)
      return false;
    auto& h = p.a.hdr;
    h.rqst = {slice_.self().part, SM, uint32_t(sent_ % slice_.shape().part_sms)};
    h.home = {slice_.self().part, slice_.self().index};
    h.addr = lines_[sent_ % lines_.size()];
    h.smask = 15;
    if (sent_ == 20)
      h.home.part = (h.home.part + 1) % slice_.shape().parts;
    ++sent_;
    return true;
  }
  void reply(const Packet&, const Line&) override { ++answered; }

private:
  const Slice& slice_;
  std::vector<uint64_t> lines_;
  uint32_t sent_ = 0;
};

inline void run_blocked_link(Slice& s, Report& rep, uint64_t seed) {
  if (s.shape().parts == 1) {
    std::printf("blocked link: no other partition\n");
    return;
  }
  rep.where = "blocked link";
  Bench b(s, rep, seed);
  b.env.fwd_stall = 1;
  b.env.mem_latency = 20;
  BesideGen g(s, Lines(s, seed).some(50));
  b.run(g, 3000);
  rep.check(g.answered == 499, "a blocked link held up requests that belong here, " + std::to_string(g.answered) + " answered");
  b.env.fwd_stall = 0;
  b.run(g);
  rep.check(b.count.fwd_flits == 1, "the foreign request did not leave");

  // More than any queue holds: the other input goes on.
  Bench f(s, rep, seed);
  f.env.fwd_stall = 1;
  f.env.mem_latency = 20;
  ListGen l(s);
  auto pool = Lines(s, seed).some(50);
  for (uint32_t n = 0; n < 60; ++n)
    l.add(XBAR, WR, pool[n % 50], 15, n).a.hdr.home.part = (s.self().part + 1) % s.shape().parts;
  for (uint32_t n = 0; n < 500; ++n)
    l.add(LINK, RD, pool[n % 50], 15, n);
  f.run(l, 3000);
  rep.check(l.answered[LINK] == 500, "a full forward queue held up the other input, " + std::to_string(l.answered[LINK]) + " answered");
  f.env.fwd_stall = 0;
  f.run(l);
  rep.check(f.count.fwd_flits == 240, "foreign requests are missing");
}

// A push of a fill value needs neither the line's lane nor memory: it leaves
// while all lanes are full of misses, and while the other output takes nothing.
struct Blanks {
  ListGen& g;
  Shape    w;
  uint32_t own;

  Blanks(const Slice& s, ListGen& gen) : g(gen), w(s.shape()), own(s.self().part) {}
  uint32_t part(uint32_t out) const { return (own + out) % w.parts; }       // whose SMs get what leaves on this side

  Packet& add(uint32_t side, uint64_t line, uint32_t smask, uint32_t out, uint32_t n) {
    auto& p = g.add(side, RD_PUSH, line, smask, n);
    p.push.group = {this->part(out), SM, n % (w.part_sms / w.group) * w.group};
    p.push.rmask = 1 + n % ((uint64_t(1) << w.group) - 1);
    p.push.ux.cluster = n % 256;
    p.push.ux.smline = n % (1u << w.smline_width());
    p.push.ux.fill = 1;
    p.push.ux.fill_nan = n / 2 % 2;
    return p;
  }
};

inline void run_blanks(Slice& s, Report& rep, uint64_t seed) {
  Lines lines(s, seed);
  const uint32_t parts = s.shape().parts;

  // Any line, also one of the I/O range, any sectors, and none.
  rep.where = "pushes of a fill value";
  for (double stall : {0.0, 0.5}) {
    Bench b(s, rep, seed);
    b.env = env(stall / 2, stall, stall, 0, stall / 4, 64, 20, 0);
    ListGen g(s);
    Blanks blanks(s, g);
    const uint32_t n = 2000;
    uint64_t away = 0;
    Perf before = s.perf();
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t side = b.rng() % SIDES;
      auto& h = blanks.add(side, b.rng() % 4 ? lines.fresh() : lines.line(b.rng() % 4), b.rng() % 16, b.rng() % SIDES, i).a.hdr;
      if (side == XBAR && parts > 1 && b.rng() % 8 == 0) {
        h.home.part = blanks.part(LINK);
        ++away;
      }
    }
    b.run(g);
    Perf after = s.perf();
    auto sum = [](const Perf& p) {
      uint64_t v = p.hits + p.misses + p.mem_reads + p.mem_writes;
      for (uint64_t x : p.wait)
        v += x;
      for (auto* c : {&p.reads, &p.writes, &p.atomics})
        v += std::accumulate(c->begin(), c->end(), uint64_t(0));
      auto banks = [&](const auto& all) {
        for (auto& bank : all)
          v += bank.reads + bank.writes;
      };
      banks(p.tags), banks(p.data), banks(p.operands), banks(p.records);
      return v;
    };
    rep.check(b.count.rd_lines == n - away && b.count.fwd_flits == away, "pushes are missing");
    rep.check(b.count.mem_rd == 0 && b.count.mem_wr == 0 && sum(before) == sum(after), "a push without data was looked up or counted");
    if (stall == 0)
      std::printf("push of a fill value: %llu cycles\n", (unsigned long long)b.latency);
  }

  // Memory takes nothing and the lanes fill up behind the other input.
  {
    rep.where = "pushes of a fill value beside full lanes";
    Bench b(s, rep, seed);
    b.env.mem_stall = 1;
    b.env.mem_latency = 20;
    ListGen g(s);
    Blanks blanks(s, g);
    for (uint32_t n = 0; n < 3000; ++n)
      g.add(LINK, RD, lines.fresh(), 15, n);
    b.run(g, 3000);
    uint64_t in = b.count.flits[LINK];
    for (uint32_t n = 0; n < 200; ++n)
      blanks.add(XBAR, lines.fresh(), 15, XBAR, n);
    b.run(g, 1000);
    rep.check(b.count.flits[LINK] == in && !g.finished(), "the lanes were not full");
    rep.check(g.answered[XBAR] == 200, "full lanes held up pushes without data, " + std::to_string(g.answered[XBAR]) + " of 200 answered");
    b.env.mem_stall = 0;
    b.run(g);
  }

  // One output takes nothing: its pushes wait, the hits of the other go on.
  if (parts == 1) {
    std::printf("stopped output: every reply here leaves on the same one\n");
    return;
  }
  for (uint32_t stopped : {XBAR, LINK}) {
    rep.where = std::string("pushes of a fill value, stopped ") + (stopped == LINK ? "link" : "crossbar");
    const uint32_t open = !stopped;
    Bench b(s, rep, seed);
    b.env.mem_latency = 20;
    ListGen g(s);
    Blanks blanks(s, g);
    auto pool = lines.some(50);
    for (uint64_t x : pool)
      g.add(open, RD, x, 15);
    b.run(g);
    b.env.rsp_stall[stopped] = 1;
    for (uint32_t n = 0; n < 100; ++n)
      blanks.add(stopped, lines.fresh(), 15, stopped, n);
    for (uint32_t n = 0; n < 500; ++n)
      g.add(open, RD, pool[n % 50], 15, n);
    b.run(g, 3000);
    rep.check(g.answered[open] == 550, "a stopped output held up the other, " + std::to_string(g.answered[open] - 50) + " of 500 answered");
    rep.check(g.answered[stopped] == 0, "a push left through a stopped output");
    b.env.rsp_stall[stopped] = 0;
    b.run(g);
    rep.check(g.answered[stopped] == 100, "pushes are missing");
  }
}

// One leaves per cycle, and beside hits for the same output both together use
// every cycle of it.
inline void run_blank_rates(Slice& s, Report& rep, uint64_t seed, uint64_t window = 30000) {
  struct { const char* name; int blanks[SIDES]; int hits; bool shared; } runs[] = {
    // blanks: output of those of each input, -1 for none; hits: input of the reads, -1 for none
    {"fill pushes, one input",          {XBAR, -1},   -1,   false},
    {"fill pushes, two inputs",         {XBAR, LINK}, -1,   false},
    {"fill pushes beside hits",         {-1, LINK},   XBAR, false},
    {"fill pushes and hits, one output", {-1, XBAR},  XBAR, true},
  };
  for (auto& r : runs) {
    if (s.shape().parts == 1 && !r.shared && r.blanks[LINK] >= 0)
      continue;
    rep.where = r.name;
    Bench b(s, rep, seed);
    b.env.mem_latency = 20;
    ListGen g(s);
    Blanks blanks(s, g);
    Lines lines(s, seed);
    auto pool = lines.some(1024);
    for (uint64_t x : pool)
      g.add(XBAR, RD, x, 15);
    b.run(g);
    for (uint32_t n = 0; n < window + 2000; ++n) {
      for (uint32_t i = 0; i < SIDES; ++i) {
        if (r.blanks[i] >= 0)
          blanks.add(i, pool[b.rng() % pool.size()], 15, r.blanks[i], n);
      }
      if (r.hits >= 0)
        g.add(r.hits, RD, pool[b.rng() % pool.size()], 15, n);
    }
    b.run(g, 1000);
    uint32_t from[SIDES] = {g.answered[XBAR], g.answered[LINK]};
    b.run(g, window);
    double got[SIDES];
    for (uint32_t i = 0; i < SIDES; ++i)
      got[i] = double(g.answered[i] - from[i]) / window;
    std::printf("%-34s %.3f and %.3f replies per cycle to the requests of each input\n", r.name, got[XBAR], got[LINK]);
    bool both = r.hits >= 0 && !r.shared;     // each has its own output
    rep.check(got[XBAR] + got[LINK] >= (both ? 1.98 : 0.99), "rate " + std::to_string(got[XBAR] + got[LINK]));
    rep.check(got[XBAR] > 0 && (r.blanks[LINK] < 0 || got[LINK] > 0), "one input gets no reply");
    b.run(g);
  }
}

///////////////////////////////////////////////////////////////////////////////
// Rates, always on random lines. The four columns behind the bytes count the
// cycles in which a lane could not take a request for want of a miss entry, a
// record, a write-back line or a way.

struct Load {
  double   rd = 0, rd_miss = 0;      // weights; a miss is a line nobody had before
  double   wr = 0, wr_miss = 0;      // one whole sector
  double   at = 0, at_miss = 0;
  uint32_t rd_sectors = 4, at_sectors = 1;
  uint32_t wr_sectors = 1;
  bool     at_float = false, partial = false;
  bool     write_back = false;       // stores go whole to lines that missed before, so that every victim is dirty
  uint32_t inputs = 2;
  uint32_t lines = 1024;             // that hit; more than the slice holds: `rd` and `wr` miss by themselves
};

class LoadGen : public Gen {
public:
  LoadGen(const Slice& s, const Load& l, uint64_t seed)
    : slice_(s), load_(l), lines_(s, seed), hits_(lines_.some(l.lines)), rng_(seed) {}

  bool finished() const override { return true; }

  bool next(uint32_t side, Packet& p) override {
    if (side >= load_.inputs)
      return false;
    double w[] = {load_.rd, load_.rd_miss, load_.wr, load_.wr_miss, load_.at, load_.at_miss};
    uint32_t k = std::discrete_distribution<uint32_t>(std::begin(w), std::end(w))(rng_);
    auto& h = p.a.hdr;
    h.rqst = some_sm(slice_, side, rng_);
    h.home = {slice_.self().part, slice_.self().index};
    h.addr = (k & 1) ? lines_.fresh() : hits_[rng_() % hits_.size()];
    if (k < 2) {
      if (load_.write_back && k == 1)
        read_.push_back(h.addr);
      h.op = RD;
      h.smask = ((1u << load_.rd_sectors) - 1) << (rng_() % (5 - load_.rd_sectors));
      return true;
    }
    // Long enough after the read for its fill to be there.
    if (load_.write_back && read_.size() > 300) {
      h.addr = read_.front();
      read_.pop_front();
    }
    uint32_t n = (k < 4) ? load_.wr_sectors : load_.at_sectors;
    uint32_t smask = ((1u << n) - 1) << (rng_() % (5 - n));
    p.a.mask = byte_mask(smask, BYTES_SECTORS, 0, 0);
    p.a.data = l2_ref::initial(rng_());
    h.op = (k < 4) ? WR : AT;
    if (k < 4 && load_.partial)
      p.a.mask = byte_mask(smask, BYTES_RUN, 4, 11);
    h.aux.aop = load_.at_float ? uint32_t(vortex::amo_ref::OP_FADD) : uint32_t(l2_ref::OP_ADD);
    h.aux.esize = 1;
    h.aux.ekind = load_.at_float ? ELEM_FLOAT : ELEM_UNSIGNED;
    return true;
  }

private:
  const Slice& slice_;
  Load  load_;
  Lines lines_;
  std::vector<uint64_t> hits_;
  std::deque<uint64_t>  read_;
  Rng   rng_;
};

enum Metric : uint32_t { READS, STORES, ATOMICS, FLITS, FILLS, MEMORY };

struct Rate {
  const char* name;
  Load   load;
  double mem_rate;
  std::vector<std::pair<Metric, double>> least;    // per cycle; fills and all of the memory's in bytes
};

constexpr double DRAM = 25.6;     // bytes per cycle of one slice, 41.9 GB/s at 1635 MHz

inline std::vector<Rate> rates() {
  std::vector<Rate> r;
  auto add = [&](const char* name, double mem_rate, std::vector<std::pair<Metric, double>> least, auto set) {
    Load l;
    set(l);
    r.push_back({name, l, mem_rate, std::move(least)});
  };
  add("read hits, one input", DRAM, {{READS, 0.99}}, [](Load& l) { l.rd = 1; l.inputs = 1; });
  add("read hits, two inputs", DRAM, {}, [](Load& l) { l.rd = 1; });
  add("two inputs, burst", 64, {{READS, 0.95}, {STORES, 0.95}}, [](Load& l) { l.rd = .8; l.rd_miss = .2; l.wr = 1; });
  add("two inputs, whole lines", 64, {{READS, 0.95}, {STORES, 0.95}}, [](Load& l) { l.rd = .8; l.rd_miss = .2; l.wr = .25; l.wr_sectors = 4; });
  add("two inputs, dirty", 128, {{READS, 0.95}, {STORES, 0.95}}, [](Load& l) {
    l.rd = .8; l.rd_miss = .2; l.wr = .25; l.wr_sectors = 4; l.write_back = true;
  });
  // A fifth of the accesses misses. With the write-backs a flit per cycle takes 21 of the memory's 25.6 B/cycle,
  // so the slice is the limit and not the memory.
  add("one input, steady", DRAM, {{FLITS, 0.98}}, [](Load& l) {
    l.rd = .4; l.rd_miss = .1; l.wr = .4; l.wr_miss = .1; l.inputs = 1;
  });
  // 5120 lines on 4096 places: a flit per cycle would need 30 B/cycle of the memory, so the memory is the limit.
  add("one input, over memory", DRAM, {{MEMORY, 0.99 * DRAM}}, [](Load& l) { l.rd = 1; l.wr = 1; l.inputs = 1; l.lines = 5120; });
  add("atomics, one sector", DRAM, {{ATOMICS, 0.95}}, [](Load& l) { l.at = 1; });
  add("atomics, whole lines", DRAM, {{ATOMICS, 0.95}}, [](Load& l) { l.at = 1; l.at_sectors = 4; });
  add("float atomics, lines", DRAM, {{ATOMICS, 0.95}}, [](Load& l) { l.at = 1; l.at_sectors = 4; l.at_float = true; });
  add("atomics and reads", DRAM, {}, [](Load& l) { l.at = 1; l.rd = 1; });
  add("misses", DRAM, {{FILLS, 0.99 * DRAM}}, [](Load& l) { l.rd_miss = 1; });
  add("misses, one sector", DRAM, {}, [](Load& l) { l.rd_miss = 1; l.rd_sectors = 1; });
  add("misses, partial stores", DRAM, {}, [](Load& l) { l.wr_miss = 1; l.partial = true; });
  add("misses, atomic lines", DRAM, {}, [](Load& l) { l.at_miss = 1; l.at_sectors = 4; });
  add("everything", DRAM, {}, [](Load& l) { l.rd = .3; l.rd_miss = .1; l.wr = .3; l.wr_miss = .1; l.at = .2; l.at_miss = .1; });
  return r;
}

inline std::vector<Counts> run_rates(Slice& s, Report& rep, uint64_t seed, uint64_t window = 30000) {
  std::vector<Counts> out;
  std::printf("%-24s %6s %6s %6s %6s %6s %6s %6s | %6s %6s %6s %6s | memory at\n", "per cycle", "reads", "stores", "atomic", "flits",
              "of it link", "fill B", "wback B", "entry", "record", "line", "way");
  for (auto& r : rates()) {
    rep.where = r.name;
    Bench b(s, rep, seed);
    b.env.mem_rate = r.mem_rate;
    LoadGen g(s, r.load, seed);
    uint64_t warm = 20000 + 8ull * r.load.lines;
    b.run(g, warm);
    Counts from = b.count;
    Perf before = s.perf();
    b.run(g, window);
    Counts c = b.count - from;
    Perf after = s.perf();
    double n = c.cycles ? double(c.cycles) : 1;
    double got[] = {c.rd_lines / n, c.wr_sectors / n, c.at_sectors / n, (c.flits[0] + c.flits[1]) / n, c.mem_rd / n, (c.mem_rd + c.mem_wr) / n};
    std::printf("%-24s %6.3f %6.3f %6.3f %6.3f %10.3f %6.2f %7.2f |", r.name, got[READS], got[STORES], got[ATOMICS],
                got[FLITS], c.flits[LINK] / n, got[FILLS], c.mem_wr / n);
    for (uint32_t i = 0; i < WAITS; ++i)
      std::printf(" %6.3f", (after.wait[i] - before.wait[i]) / n);
    std::printf(" | %.1f B/cycle, %u cycles\n", r.mem_rate, b.env.mem_latency);
    for (auto& m : r.least)
      rep.check(got[m.first] >= m.second, "rate " + std::to_string(got[m.first]) + ", wanted " + std::to_string(m.second));
    out.push_back(c);
  }
  return out;
}

///////////////////////////////////////////////////////////////////////////////
// What the SMs of a whole GPU sent to one slice.

struct Recorded {                    // one line request of an SM, as SimX writes it
  uint64_t cycle, line;
  uint8_t  mask[LINE_SIZE / 8];
  uint16_t sm;
  uint8_t  op, code;                 // 0 read, 1 write, 2 atomic, 3 fence, 4 flush; SimX's own code
  uint32_t hart;
};
static_assert(sizeof(Recorded) == 40, "the file's layout");

// Either at the recorded times or as fast as the slice takes them. The order
// of each input is the recorded one in both.
class TraceGen : public Gen {
public:
  TraceGen(const Slice& s, const std::vector<Recorded>& all, const uint64_t& now, bool timed)
    : slice_(s), now_(now), timed_(timed) {
    Shape w = s.shape();
    uint64_t at = 0, last = all.empty() ? 0 : all.front().cycle;
    for (auto& r : all) {
      // Nothing happens in a long pause; the bench takes a silent slice for a stuck one.
      at += std::min<uint64_t>(r.cycle - last, 5000);
      last = r.cycle;
      Packet p;
      auto& h = p.a.hdr;
      uint32_t part = r.sm / w.part_sms % w.parts;
      h.rqst = {part, SM, r.sm % w.part_sms};
      h.home = {s.self().part, s.self().index};
      h.addr = r.line;
      h.scope = 1;
      h.aux.warp   = r.hart / 32 % 64;
      h.aux.thread = r.hart % 32;
      uint32_t bytes = 0;
      for (uint32_t b = 0; b < LINE_SIZE; ++b) {
        if ((r.mask[b / 8] >> (b % 8)) & 1) {
          p.a.mask[b] = true;
          h.smask |= 1u << (b / SECTOR_SIZE);
          ++bytes;
        }
      }
      constexpr uint32_t ops[] = {RD, WR, AT_RET, FENCE, FLUSH};
      h.op = ops[r.op];
      // SimX gives a load of a whole line no byte enables (SmPort::src_item).
      if (h.op == RD && h.smask == 0)
        h.smask = (1u << SECTORS) - 1;
      if (has_payload(h.op))
        p.a.data = l2_ref::initial(++values_);
      else
        p.a.mask.reset();
      if (r.op >= 3)
        h.smask = 0;
      else
        p.io = l2_ref::is_io(h.addr, h.smask);
      if (r.op == 2) {
        h.aux.aop = l2_ref::OP_ADD;
        h.aux.esize = (bytes == 8) ? 2 : 1;
        h.aux.ekind = ELEM_UNSIGNED;
      }
      uint32_t side = (part == s.self().part) ? XBAR : LINK;
      list_[side].push_back({at, p});
    }
  }

  uint64_t late = 0, latest = 0, taken = 0;      // behind the recorded time when offered
  uint64_t answers = 0, waited = 0;
  bool finished() const override { return list_[XBAR].empty() && list_[LINK].empty(); }

  bool next(uint32_t side, Packet& p) override {
    auto& l = list_[side];
    if (l.empty() || (timed_ && l.front().first > now_))
      return false;
    uint64_t behind = timed_ ? now_ - l.front().first : 0;
    late += behind;
    latest = std::max(latest, behind);
    ++taken;
    p = l.front().second;
    p.side = side;
    l.pop_front();
    return true;
  }

  void reply(const Packet& p, const Line&) override {
    ++answers;
    waited += now_ - p.born;
  }

private:
  const Slice& slice_;
  const uint64_t& now_;
  bool timed_;
  std::deque<std::pair<uint64_t, Packet>> list_[SIDES];
  uint64_t values_ = uint64_t(1) << 50;
};

// A third of the records fills the slice, the others count.
inline void run_trace(Slice& s, Report& rep, uint64_t seed, const std::string& file, uint64_t from, uint64_t records) {
  rep.where = file;
  std::vector<Recorded> all;
  if (FILE* f = std::fopen(file.c_str(), "rb")) {
    Recorded r;
    while (std::fread(&r, sizeof(r), 1, f) == 1)
      all.push_back(r);
    std::fclose(f);
  }
  std::stable_sort(all.begin(), all.end(), [](const Recorded& a, const Recorded& b) { return a.cycle < b.cycle; });
  if (!rep.check(all.size() > from, "no records"))
    return;
  uint64_t whole = all.size();
  all.erase(all.begin(), all.begin() + from);
  all.resize(std::min<uint64_t>(all.size(), records));
  uint64_t kinds[5] = {};
  std::unordered_set<uint64_t> lines;
  for (auto& r : all) {
    ++kinds[r.op];
    lines.insert(r.line);
  }
  std::printf("%s: %llu of %llu records, %zu lines; %llu reads, %llu writes, %llu atomics, %llu fences, %llu flushes\n", file.c_str(),
              (unsigned long long)all.size(), (unsigned long long)whole, lines.size(), (unsigned long long)kinds[0], (unsigned long long)kinds[1],
              (unsigned long long)kinds[2], (unsigned long long)kinds[3], (unsigned long long)kinds[4]);
  for (bool timed : {true, false}) {
    Bench b(s, rep, seed);
    TraceGen g(s, all, b.count.cycles, timed);
    while (g.taken < all.size() / 3 && rep.errors < 20)
      b.run(g, 100);
    Counts from_c = b.count;
    Perf before = s.perf();
    uint64_t answers = g.answers, waited = g.waited;
    g.late = g.latest = 0;
    uint64_t taken = g.taken;
    while (!g.finished() && rep.errors < 20)
      b.run(g, 100);
    Counts c = b.count - from_c;
    Perf after = s.perf();
    double n = std::max<uint64_t>(c.cycles, 1);
    uint64_t hits = after.hits - before.hits, misses = after.misses - before.misses;
    std::printf("  %-9s %8.0f cycles, flits/cycle %.3f and %.3f, without a wait %.3f, memory %.2f B/cycle, answered after %.0f, behind %.1f, at most %llu; waits",
                timed ? "recorded" : "at once", n, c.flits[XBAR] / n, c.flits[LINK] / n, double(hits) / std::max<uint64_t>(hits + misses, 1),
                (c.mem_rd + c.mem_wr) / n, double(g.waited - waited) / std::max<uint64_t>(g.answers - answers, 1),
                double(g.late) / std::max<uint64_t>(g.taken - taken, 1), (unsigned long long)g.latest);
    for (uint32_t i = 0; i < WAITS; ++i)
      std::printf(" %.3f", (after.wait[i] - before.wait[i]) / n);
    // What the loads of the ports alone would take.
    double least = std::max({double(c.flits[XBAR]), double(c.flits[LINK]), (c.mem_rd + c.mem_wr) / b.env.mem_rate});
    std::printf("; ports alone %.3f of the time\n", least / n);
    b.run(g);
  }
}

// One read at a time.
class SingleGen : public Gen {
public:
  SingleGen(const Slice& s, uint64_t line, uint32_t reads) : slice_(s), line_(line), left_(reads) {}
  bool finished() const override { return left_ == 0 && !waits_; }
  bool next(uint32_t side, Packet& p) override {
    if (side != XBAR || waits_ || left_ == 0)
      return false;
    --left_;
    waits_ = true;
    auto& h = p.a.hdr;
    h.rqst = {slice_.self().part, SM, 0};
    h.home = {slice_.self().part, slice_.self().index};
    h.addr = line_;
    h.smask = 15;
    return true;
  }
  void reply(const Packet&, const Line&) override { waits_ = false; }

private:
  const Slice& slice_;
  uint64_t line_;
  uint32_t left_;
  bool     waits_ = false;
};

inline uint64_t run_latency(Slice& s, Report& rep) {
  rep.where = "latency";
  Bench b(s, rep, 1);
  b.env.mem_latency = 0;
  uint64_t line = Lines(s, 1).fresh();
  SingleGen miss(s, line, 1), hit(s, line, 20);
  b.run(miss);
  uint64_t m = b.latency;
  b.latency = UINT64_MAX;
  b.run(hit);
  std::printf("latency: hit %llu cycles, miss %llu and the memory's own\n", (unsigned long long)b.latency, (unsigned long long)m);
  return b.latency;
}

inline void run_all(Slice& s, Report& rep, uint64_t seed) {
  run_latency(s, rep);
  run_locks(s, rep, seed);
  run_next_program(s, rep, seed);
  run_flush_again(s, rep, seed);
  run_blocked_link(s, rep, seed);
  run_behind_waiting(s, rep, seed);
  run_behind_store(s, rep, seed);
  run_blocks(s, rep, seed);
  run_victim_again(s, rep, seed);
  run_few_reads(s, rep, seed);
  run_many_io(s, rep, seed);
  run_blanks(s, rep, seed);
  run_random(s, rep, seed);
  run_rates(s, rep, seed);
  run_blank_rates(s, rep, seed);
}

} // namespace l2_bench
