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

// The L2 slice seen from outside only. l2_bench.h asks the slice in which order
// it served the requests; this test does not look at that port. It writes down
// what went in and what came out, and afterwards searches, sector by sector, an
// order that explains every answer: requests of one input in their order, one
// that was answered before another came first, and a posted store in front of
// whatever came after the answer of a fence that covers it. Memory at the
// answer of a flush has to be a value of that order too. No such order: a byte
// was lost, wrong or late. The arithmetic of the atomics is this file's own (on
// the host's floating point), as are the memory and the I/O device.

#include <l2_ports.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace l2_blackbox {

using namespace l2_ports;

constexpr uint64_t NEVER = UINT64_MAX;
constexpr uint32_t IO_LINES = 512;       // [0x40, 0x10000) goes past the cache

struct Verdict {
  uint64_t checks = 0;
  uint32_t errors = 0;
  std::string where;
  bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++errors <= 15)
      std::printf("ERROR %s: %s\n", where.c_str(), what.c_str());
    return ok;
  }
};

///////////////////////////////////////////////////////////////////////////////
// Atomics

enum Aop : uint32_t {
  A_LR = 0, A_SC, A_ADD, A_SWAP, A_XOR, A_OR, A_AND, A_MIN, A_MAX, A_CAS,
  A_INC = 16, A_DEC, A_FADD, A_FADD2 = 20, A_FADD2_BF, A_FMIN2, A_FMAX2, A_FMIN2_BF, A_FMAX2_BF
};

// A 16-bit float: `m` bits of fraction.
struct Small {
  uint32_t m;
  uint32_t ebits() const { return 15 - m; }
  int bias() const { return (1 << (ebits() - 1)) - 1; }
  bool nan(uint16_t x) const { return uint32_t(x & 0x7fff) > (((1u << ebits()) - 1) << m); }
  double value(uint16_t x) const {
    int e = (x & 0x7fff) >> m, f = x & ((1 << m) - 1);
    double v = (e == (1 << ebits()) - 1) ? INFINITY
             : (e == 0) ? std::ldexp(double(f), 1 - bias() - int(m))
             : std::ldexp(double(f + (1 << m)), e - bias() - int(m));
    return (x & 0x8000) ? -v : v;
  }
  uint16_t round(double v) const {
    uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    v = std::fabs(v);
    uint16_t inf = uint16_t(((1u << ebits()) - 1) << m);
    if (v == 0)
      return sign;
    if (std::isinf(v))
      return sign | inf;
    int e = std::max(std::ilogb(v), 1 - bias());
    uint64_t f = uint64_t(std::nearbyint(std::ldexp(v, int(m) - e)));   // to even
    uint64_t bits = (uint64_t(e + bias() - 1) << m) + f;                // a carry moves the exponent
    return sign | uint16_t(std::min<uint64_t>(bits, inf));
  }
  uint16_t add(uint16_t a, uint16_t b) const {
    double s = value(a) + value(b);
    return (nan(a) || nan(b) || std::isnan(s)) ? 0x7fff : round(s);
  }
  uint16_t least(uint16_t a, uint16_t b, bool most) const {
    if (nan(a) && nan(b)) return 0x7fff;
    if (nan(a)) return b;
    if (nan(b)) return a;
    double x = value(a), y = value(b);
    bool a_less = (x < y) || (x == y && (a & 0x8000) && !(b & 0x8000));
    if (x == y && (a & 0x8000) == (b & 0x8000)) return a;
    return (a_less != most) ? a : b;
  }
};

template <typename T, typename F> T bits_to(F f) { T t; std::memcpy(&t, &f, sizeof(t)); return t; }

inline uint32_t flush32(uint32_t x) { return (x & 0x7f800000) ? x : (x & 0x80000000); }

inline uint32_t add32(uint32_t a, uint32_t b) {
  volatile float x = bits_to<float>(flush32(a)), y = bits_to<float>(flush32(b));
  float s = x + y;
  return std::isnan(s) ? 0x7fffffffu : flush32(bits_to<uint32_t>(s));
}

inline uint64_t add64(uint64_t a, uint64_t b) {
  volatile double x = bits_to<double>(a), y = bits_to<double>(b);
  if (std::isnan(y)) return b;
  if (std::isnan(x)) return a;
  double s = x + y;
  return std::isnan(s) ? 0xfff8000000000000ull : bits_to<uint64_t>(s);
}

inline uint64_t compute(uint32_t aop, uint32_t bytes, bool uns, uint64_t old, uint64_t rhs, uint64_t cmp) {
  uint64_t top = uint64_t(1) << (8 * bytes - 1), all = top | (top - 1);
  old &= all; rhs &= all; cmp &= all;
  auto pairs = [&](std::function<uint16_t(uint16_t, uint16_t)> f) {
    return (uint64_t(f(old >> 16, rhs >> 16)) << 16) | f(old, rhs);
  };
  Small half{10}, brain{7};
  bool less = uns ? old < rhs : (old ^ top) < (rhs ^ top);
  switch (aop) {
  case A_LR:   return old;
  case A_SC:
  case A_SWAP: return rhs;
  case A_ADD:  return (old + rhs) & all;
  case A_XOR:  return old ^ rhs;
  case A_OR:   return old | rhs;
  case A_AND:  return old & rhs;
  case A_MIN:  return less ? old : rhs;
  case A_MAX:  return less ? rhs : old;
  case A_CAS:  return old == cmp ? rhs : old;
  case A_INC:  return old >= rhs ? 0 : old + 1;
  case A_DEC:  return (old == 0 || old > rhs) ? rhs : old - 1;
  case A_FADD: return bytes == 4 ? add32(old, rhs) : add64(old, rhs);
  case A_FADD2:
    if (bytes == 8)
      return (uint64_t(add32(old >> 32, rhs >> 32)) << 32) | add32(old, rhs);
    return pairs([&](uint16_t a, uint16_t b) { return half.add(a, b); });
  case A_FADD2_BF: return pairs([&](uint16_t a, uint16_t b) { return brain.add(a, b); });
  case A_FMIN2:    return pairs([&](uint16_t a, uint16_t b) { return half.least(a, b, false); });
  case A_FMAX2:    return pairs([&](uint16_t a, uint16_t b) { return half.least(a, b, true); });
  case A_FMIN2_BF: return pairs([&](uint16_t a, uint16_t b) { return brain.least(a, b, false); });
  case A_FMAX2_BF: return pairs([&](uint16_t a, uint16_t b) { return brain.least(a, b, true); });
  }
  return 0;
}

///////////////////////////////////////////////////////////////////////////////

struct Op {
  uint64_t id = 0;
  uint32_t side = 0;
  ReqHdr   hdr;
  Push     push;
  ByteMask mask;
  Line     data{};
  uint32_t hart = 0;                 // of LR and SC, small
  bool     io = false, foreign = false, snapshot = false;
  bool     blank = false;            // a push of a fill value: it touches no line
  std::vector<ReqFlit> flits;

  uint64_t acc = NEVER;              // the last flit went in
  uint64_t ans = NEVER;              // known to have taken effect
  uint64_t device = NEVER;           // the device saw it
  uint64_t flush = NEVER;            // the first flush of its SM behind it, or the snapshot's own
  uint32_t open = 0;                 // sectors still to be answered
  Line     got{};
  bool     replied = false;

  bool atomic() const { return hdr.op == AT || hdr.op == AT_RET; }
  bool fence() const { return hdr.op == FENCE || hdr.op == INV || hdr.op == FLUSH; }
  bool wants_reply() const { return !(hdr.op == WR || hdr.op == AT) || hdr.ackw; }
};
using Ref = std::shared_ptr<Op>;

struct State {
  std::array<uint8_t, SECTOR_SIZE> v;
  uint32_t holds = 0;                // harts with a reservation
  bool operator<(const State& o) const { return v != o.v ? v < o.v : holds < o.holds; }
};

// What `o` leaves of sector `s`; false if its answer does not fit.
inline bool step(const Op& o, uint32_t s, State& st) {
  const uint32_t at = s * SECTOR_SIZE;
  const uint8_t* got = &o.got[at];
  if (o.snapshot || o.fence() || o.hdr.op == RD || o.hdr.op == RD_PUSH)
    return std::memcmp(got, st.v.data(), SECTOR_SIZE) == 0;
  if (o.hdr.op == WR) {
    for (uint32_t b = 0; b < SECTOR_SIZE; ++b) {
      if (o.mask[at + b])
        st.v[b] = o.data[at + b];
    }
    st.holds = 0;
    return true;
  }
  const auto& x = o.hdr.aux;
  uint32_t n = 2u << x.esize;
  bool store = (x.aop != A_LR);
  for (uint32_t b = 0; b < SECTOR_SIZE; b += n) {
    if (!o.mask[at + b])
      continue;
    uint64_t old = 0, rhs = 0, cmp = 0, got_v = 0;
    std::memcpy(&old, &st.v[b], n);
    std::memcpy(&rhs, &o.data[at + b], n);
    std::memcpy(&cmp, &o.data[at + (b ^ (SECTOR_SIZE / 2))], n);
    std::memcpy(&got_v, &got[b], n);
    if (x.aop == A_SC) {
      if (got_v == 1) {              // may fail for no reason
        st.holds &= ~(1u << o.hart);
        return true;
      }
      if (got_v != 0 || !((st.holds >> o.hart) & 1))
        return false;
    } else if (o.hdr.op == AT_RET && got_v != old) {
      return false;
    }
    uint64_t now = compute(x.aop, n, x.ekind == ELEM_UNSIGNED, old, rhs, cmp);
    std::memcpy(&st.v[b], &now, n);
  }
  if (store)
    st.holds = 0;
  else
    st.holds |= 1u << o.hart;
  return true;
}

///////////////////////////////////////////////////////////////////////////////

// One run: how the traffic looks and what surrounds the slice.
struct Setup {
  std::string name;
  uint32_t packets = 3000;           // per side
  uint32_t sets = 2, lines = 14;     // that the lines fall into, and how many there are
  double   rd = 30, push = 4, blank = 4, wr = 30, at = 24, fence = 4, flush = 0.5, io = 3, foreign = 3, lrsc = 2;
  double   full = 0.3;               // stores of whole sectors
  double   same = 0;                 // the other side's line again
  double   idle[2] = {0, 0};
  double   stall[2] = {0, 0};        // of the replies
  double   fwd_stall = 0, lrsp = 0;
  uint32_t block[2] = {0, 0};        // replies stop for so long, every 4 times as long
  double   mem_stall = 0;
  uint32_t mem_every = 1;            // takes a request every so many cycles
  uint32_t mem_reads = 0;            // open reads at most
  uint32_t mem_latency = 60, mem_jitter = 40;
  uint32_t max_open = 600;
};

struct Outcome {
  uint64_t cycles = 0, longest[2] = {0, 0};
  uint64_t gap = 0;                  // longest time without a move
};

// So many cycles without a move, and nothing will move any more. A flush looks
// at every way of every set without one, here with up to 4 cycles for each.
inline uint64_t jam(const Slice& s) { return 40000 + 4 * uint64_t(s.sets()) * s.ways(); }

class Run {
public:
  Run(Slice& s, Verdict& v, const Setup& c, uint64_t seed)
    : s_(s), v_(v), c_(c), rng_(seed), w_(s.shape()), self_(s.self()), port_(s.mem_bytes()), sides_(w_.parts > 1 ? 2 : 1), mine_(w_.parts) {
    v_.where = c.name + " seed " + std::to_string(seed);
    s_.reset();
    this->pick_lines();
  }

  Outcome go() {
    uint32_t before = v_.errors;
    const uint64_t limit = jam(s_);
    uint64_t last = 0, moves = 0, gap = 0;
    while (!this->done()) {
      this->cycle();
      if (moves_ != moves) {
        moves = moves_;
        gap = std::max(gap, now_ - last);
        last = now_;
      }
      if (now_ - last > limit) {
        v_.check(false, "nothing moves any more: " + std::to_string(live_.size()) + " replies missing, cycle " + std::to_string(now_));
        for (auto& l : live_)
          std::printf("  %s\n", this->text(*l.second).c_str());
        return {now_, {longest_[0], longest_[1]}, gap};
      }
      if (v_.errors > before + 5)
        return {now_, {longest_[0], longest_[1]}, gap};
    }
    v_.check(live_.empty() && lrsp_.empty() && fwd_.empty(), "requests without an answer at the end");
    v_.check(blanks_[0] == blanks_[1] && (blanks_[0] != 0 || c_.packets < 1000), "pushes of a fill value lost, doubled or never sent");
    this->check_device();
    this->check_order();
    this->check_counters();
    return {now_, {longest_[0], longest_[1]}, gap};
  }

private:
  double chance() { return std::uniform_real_distribution<double>(0, 1)(rng_); }
  uint32_t upto(uint32_t n) { return rng_() % n; }

  static std::string hex(uint64_t x) {
    char b[24];
    std::snprintf(b, sizeof(b), "%llx", (unsigned long long)x);
    return b;
  }

  std::string text(const Op& o) const {
    static const char* names[] = {"RD", "PUSH", "WR", "AT", "ATRET", "FENCE", "INV", "FLUSH"};
    std::string t = o.snapshot ? "memory at a flush" : names[o.hdr.op & 7];
    t += " #" + std::to_string(o.id) + " side " + std::to_string(o.side) + " SM " + std::to_string(o.hdr.rqst.index) + " line " + hex(o.hdr.addr)
       + " sectors " + hex(o.hdr.smask) + " in " + std::to_string(o.acc) + " out " + (o.ans == NEVER ? "never" : std::to_string(o.ans));
    if (o.atomic())
      t += " aop " + std::to_string(o.hdr.aux.aop) + " size " + std::to_string(2u << o.hdr.aux.esize);
    return t;
  }

  Line fresh() {
    Line l;
    for (uint32_t i = 0; i < LINE_SIZE; i += 4) {
      // Values on which the float forms take their special ways.
      static const uint32_t odd[] = {0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0xffffffff, 0x007fffff,
                                     0x00800000, 0x80800000, 0x7f7fffff, 0x3f800000, 0xbf800000, 0x7ff00000, 0xfff00000, 0x7ff80000,
                                     0x7c007c00, 0xfc007c00, 0x7c01fc01, 0x00010001, 0x80010001, 0x03ff0400, 0x7bff7bff, 0x7f7f7f7f,
                                     0x80000080, 0x7f800080, 0x00007f80, 0x00000002};
      uint32_t x = (upto(4) == 0) ? odd[upto(sizeof(odd) / 4)] : rng_();
      if (upto(8) == 0)
        x = (x & 0x807fffff) | ((0x3f000000 + upto(4) * 0x800000));     // close to each other
      std::memcpy(&l[i], &x, 4);
    }
    return l;
  }

  Line& image(uint64_t line) {
    auto it = image_.find(line);
    if (it == image_.end()) {
      it = image_.emplace(line, this->fresh()).first;
      first_[line] = it->second;
    }
    return it->second;
  }

  void pick_lines() {
    std::vector<uint32_t> sets;
    for (uint32_t i = 0; i < c_.sets; ++i)
      sets.push_back(upto(s_.sets()));
    std::set<uint64_t> have;
    while (have.size() < c_.lines) {
      uint64_t span = chance() < 0.5 ? 1u << 16 : uint64_t(1) << ADDR_WIDTH;
      uint64_t line = s_.own_line(rng_() % (span / s_.slices()));
      if (line < IO_LINES)
        continue;
      if (c_.sets == 0 || s_.set_of(line) == sets[have.size() % sets.size()])
        have.insert(line);
    }
    lines_.assign(have.begin(), have.end());
    std::shuffle(lines_.begin(), lines_.end(), rng_);
  }

  /////////////////////////////////////////////////////////////////////////////
  // Requests

  Ref make(uint32_t side) {
    auto o = std::make_shared<Op>();
    auto& h = o->hdr;
    o->side = side;
    uint32_t part = (side == XBAR) ? self_.part : (self_.part + 1 + upto(w_.parts - 1)) % w_.parts;
    h.rqst = {part, SM, upto(4) ? upto(std::min(3u, w_.part_sms)) : w_.part_sms - 1};
    h.home = {self_.part, self_.index};
    h.addr = lines_[upto(lines_.size())];
    if (c_.same && chance() < c_.same && last_line_[side ^ 1])
      h.addr = last_line_[side ^ 1];
    last_line_[side] = h.addr;
    h.scope = upto(4);
    h.hint = upto(8) == 0 ? HINT_NO_KEEP : HINT_NONE;
    h.aux.warp = upto(64);
    h.aux.thread = upto(32);
    double all = c_.rd + c_.push + c_.blank + c_.wr + c_.at + c_.fence + c_.flush + c_.io + (w_.parts > 1 ? c_.foreign : 0) + c_.lrsc;
    double x = chance() * all;
    auto pick = [&](double p) { bool hit = x < p; x -= p; return hit; };
    uint32_t some = 1 + upto(15);
    if (pick(c_.rd)) {
      h.op = RD;
      h.smask = upto(3) ? some : 15;
    } else if (pick(c_.push)) {
      h.op = RD_PUSH;
      h.smask = some;
      o->push.group = {upto(w_.parts), SM, upto(w_.part_sms)};
      o->push.rmask = 1 + upto((1u << std::min(w_.group, 16u)) - 1);
      o->push.ux.cluster = upto(256);
      o->push.ux.layer = upto(8);
    } else if (pick(c_.blank)) {
      this->blank(*o);
    } else if (pick(c_.wr)) {
      this->store(*o, some);
    } else if (pick(c_.at)) {
      this->atomic(*o);
    } else if (pick(c_.fence)) {
      h.op = upto(5) ? FENCE : INV;
      h.smask = upto(2) ? some : 0;
    } else if (pick(c_.flush)) {
      h.op = FLUSH;
      h.smask = upto(2) ? some : 0;
    } else if (pick(c_.io)) {
      o->io = true;
      h.addr = upto(IO_LINES / 2) * 2 + side;
      if (h.addr == 0)
        some = 4 << upto(2);         // the console is in the upper half of line 0
      if (upto(2)) {
        this->store(*o, some);
      } else {
        h.op = RD;
        h.smask = some;
      }
    } else if (w_.parts > 1 && pick(c_.foreign)) {
      o->foreign = true;
      h.home = {(self_.part + 1 + upto(w_.parts - 1)) % w_.parts, upto(w_.part_slices)};
      if (upto(2)) {
        this->store(*o, some);
      } else if (upto(3) == 0) {
        this->blank(*o);
      } else {
        h.op = upto(3) ? RD : FENCE;
        h.smask = some;
      }
    } else {
      h.op = AT_RET;
      h.aux.aop = upto(2) ? A_LR : A_SC;
      h.aux.esize = 1 + upto(2);
      h.addr = lines_[upto(std::min<uint32_t>(2, lines_.size()))];
      uint32_t n = 2u << h.aux.esize, b = upto(2) * n;   // one sector, the search sees no other
      for (uint32_t i = 0; i < n; ++i)
        o->mask[b + i] = true;
      o->data = this->fresh();
      h.aux.warp = upto(2);
      h.aux.thread = 0;
      h.rqst.index = upto(2);
      o->hart = h.rqst.part * 4 + h.rqst.index * 2 + h.aux.warp;
      this->code(*o);
    }
    if (h.op == WR || h.op == AT)
      h.ackw = upto(2);
    this->finish(*o);
    return o;
  }

  // Any sectors or none, of any line, one of a device too, for any SMs.
  void blank(Op& o) {
    o.blank = true;
    o.hdr.op = RD_PUSH;
    o.hdr.smask = upto(16);
    if (upto(4) == 0)
      o.hdr.addr = upto(IO_LINES);
    o.push.group = {upto(w_.parts), SM, upto(w_.part_sms)};
    o.push.rmask = 1 + upto((1u << std::min(w_.group, 16u)) - 1);
    auto& x = o.push.ux;
    x.cluster = upto(256);
    x.gen = upto(16);
    x.layer = upto(8);
    x.swizzle = upto(4);
    x.shift = upto(LINE_SIZE);
    x.first = upto(32);
    x.last = upto(32);
    x.fill = 1;
    x.fill_nan = upto(2);
    x.esize = upto(4);
  }

  // The narrowest form of the mask, or now and then a wider one that is legal too.
  void code(Op& o) {
    auto& h = o.hdr;
    uint32_t lo = LINE_SIZE, hi = 0, sect = 0;
    for (uint32_t b = 0; b < LINE_SIZE; ++b) {
      if (o.mask[b]) {
        lo = std::min(lo, b);
        hi = b;
        sect |= 1u << (b / 32);
      }
    }
    h.smask = sect;
    bool whole = true;
    for (uint32_t b = 0; b < LINE_SIZE; ++b)
      whole &= o.mask[b] == bool((sect >> (b / 32)) & 1);
    bool run = o.mask.count() == hi - lo + 1;
    if (whole && upto(4))
      h.bytes = BYTES_SECTORS;
    else if (run && upto(4)) {
      h.bytes = BYTES_RUN;
      h.aux.first = lo % 32;
      h.aux.last = hi % 32;
    } else {
      h.bytes = BYTES_MASK;
      h.aux.first = upto(32);        // mean nothing here
      h.aux.last = upto(32);
    }
  }

  void store(Op& o, uint32_t smask) {
    o.hdr.op = WR;
    o.data = this->fresh();
    double kind = chance();
    for (uint32_t b = 0; b < LINE_SIZE; ++b) {
      if ((smask >> (b / 32)) & 1)
        o.mask[b] = kind < c_.full || (upto(4) == 0);
    }
    if (kind > 0.8) {                // a run of bytes across sectors
      uint32_t lo = kth_sector(smask, 0) * 32 + upto(32), n = 1 + upto(o.io && o.hdr.addr == 0 ? 4 : 90);
      for (uint32_t b = 0; b < LINE_SIZE; ++b)
        o.mask[b] = b >= lo && b < lo + n;
    }
    for (uint32_t s = 0; s < 4; ++s) {
      // A sector in the packet may have no valid byte only if a mask says so.
      if (((smask >> s) & 1) && kind <= 0.8 && o.mask.none())
        o.mask[s * 32 + upto(32)] = true;
    }
    this->code(o);
    if (o.hdr.bytes == BYTES_MASK && !o.io)
      o.hdr.smask |= smask;
  }

  void atomic(Op& o) {
    static const uint32_t ints[] = {A_ADD, A_ADD, A_SWAP, A_XOR, A_OR, A_AND, A_MIN, A_MAX, A_CAS, A_CAS, A_INC, A_DEC};
    static const uint32_t floats[] = {A_FADD, A_FADD, A_FADD2, A_FADD2, A_FADD2_BF, A_FMIN2, A_FMAX2, A_FMIN2_BF, A_FMAX2_BF};
    auto& h = o.hdr;
    h.op = upto(2) ? AT_RET : AT;
    o.data = this->fresh();
    if (upto(5) < 3) {
      h.aux.aop = ints[upto(sizeof(ints) / 4)];
      h.aux.ekind = upto(2) ? ELEM_UNSIGNED : ELEM_SIGNED;
      h.aux.esize = (h.aux.aop == A_INC || h.aux.aop == A_DEC) ? 1 : 1 + upto(2);
    } else {
      h.aux.aop = floats[upto(sizeof(floats) / 4)];
      bool brain = h.aux.aop == A_FADD2_BF || h.aux.aop >= A_FMIN2_BF;
      h.aux.ekind = brain ? ELEM_BFLOAT : ELEM_FLOAT;
      h.aux.esize = (h.aux.aop == A_FADD || h.aux.aop == A_FADD2) ? 1 + upto(2) : 1;
    }
    uint32_t n = 2u << h.aux.esize, count = LINE_SIZE / n;
    auto element = [&](uint32_t e) {
      for (uint32_t b = 0; b < n; ++b)
        o.mask[e * n + b] = true;
    };
    if (h.aux.aop == A_CAS) {
      uint32_t b = upto(count) * n;
      element(b / n);
      // Often the value memory held at some time, so that some succeed.
      const Line& m = this->image(h.addr);
      uint32_t from = (b / 32) * 32 + ((b % 32) ^ 16);
      if (upto(4))
        std::copy_n(&m[b], n, &o.data[from]);
      if (upto(3) == 0) {            // or a small set of values
        std::memset(&o.data[from], upto(2), n);
        std::memset(&o.data[b], upto(2), n);
      }
    } else if (upto(3) == 0) {
      for (uint32_t e = 0; e < count; ++e)
        element(e);
    } else if (upto(2)) {
      element(upto(count));
    } else {
      element(upto(count));
      for (uint32_t e = 0; e < count; ++e) {
        if (upto(3) == 0)
          element(e);
      }
    }
    this->code(o);
  }

  void finish(Op& o) {
    auto& h = o.hdr;
    o.id = ++last_id_;
    h.dst = self_;
    h.ret = h.rqst;
    do {
      h.tag = (++last_tag_) & ((1u << w_.tag_width) - 1);
    } while (live_.count(this->key(h.ret, h.tag, false)));
    if (h.op == RD_PUSH) {
      o.push.ux.bar = h.tag;
      o.push.ux.phase = 1;
    }
    bool payload = h.op == WR || o.atomic();
    uint32_t left = payload ? h.smask : 1;
    if (payload && h.bytes == BYTES_MASK) {
      ReqFlit f;
      for (uint32_t b = 0; b < LINE_SIZE; ++b)
        f.data[b / 8] |= o.mask[b] << (b % 8);
      o.flits.push_back(f);
    }
    for (uint32_t k = 0; k < 4; ++k) {
      if (!((left >> k) & 1))
        continue;
      ReqFlit f;
      if (payload) {
        std::copy_n(&o.data[k * 32], 32, f.data.begin());
      } else if (h.op == RD_PUSH) {
        auto bits = pack(w_, o.push);
        std::memcpy(f.data.data(), bits.data(), bits.size() * 4);
      } else {
        for (auto& b : f.data)
          b = rng_();
      }
      o.flits.push_back(f);
    }
    for (uint32_t k = 0; k < o.flits.size(); ++k) {
      o.flits[k].hdr = h;
      o.flits[k].head = k == 0;
      o.flits[k].tail = k + 1 == o.flits.size();
      o.flits[k].trace = o.id;
    }
  }

  static uint64_t key(const Node& n, uint32_t tag, bool push) {
    return (uint64_t(push) << 60) | (uint64_t(n.part) << 40) | (uint64_t(n.index) << 20) | tag;
  }

  static uint64_t sm(const Op& o) { return (uint64_t(o.hdr.rqst.part) << 32) | o.hdr.rqst.index; }

  bool done() {
    if (last_ == 2)
      return ending_.empty() && this->quiet();
    if (!this->sent() || !this->quiet())
      return false;
    ++last_;
    // First a fence of every SM, then one flush for all.
    if (last_ == 1) {
      for (auto& q : by_sm_) {
        const Op& any = *q.second.front();
        this->ending(any.side, any.hdr.rqst, FENCE);
      }
    } else {
      this->ending(XBAR, {self_.part, SM, 0}, FLUSH);
    }
    return false;
  }

  void ending(uint32_t side, const Node& from, uint32_t op) {
    auto o = std::make_shared<Op>();
    o->side = side;
    o->hdr.op = op;
    o->hdr.rqst = from;
    o->hdr.home = {self_.part, self_.index};
    this->finish(*o);
    ending_.push_back(o);
  }

  bool sent() const { return sent_[0] >= c_.packets && (sides_ == 1 || sent_[1] >= c_.packets) && !cur_[0] && !cur_[1]; }

  // The posted ones may still be inside; the fences find out.
  bool quiet() const { return live_.empty() && ending_.empty() && !cur_[0] && !cur_[1] && lrsp_.empty() && fwd_.empty(); }

  /////////////////////////////////////////////////////////////////////////////

  void cycle() {
    In in;
    for (uint32_t i = 0; i < sides_; ++i) {
      if (!cur_[i]) {
        if (last_ && !ending_.empty() && ending_.front()->side == i) {
          cur_[i] = ending_.front();
          ending_.pop_front();
        } else if (!last_ && sent_[i] < c_.packets && live_.size() < c_.max_open && chance() >= c_.idle[i]) {
          cur_[i] = this->make(i);
          ++sent_[i];
        }
        if (cur_[i])
          this->expect(cur_[i]);
      }
      if (cur_[i] && (held_[i] || chance() >= c_.idle[i] / 2)) {
        held_[i] = true;
        in.req_valid[i] = true;
        in.req[i] = cur_[i]->flits[at_[i]];
      }
      bool blocked = c_.block[i] && (now_ % (4 * c_.block[i])) < c_.block[i];
      in.rsp_ready[i] = !blocked && chance() >= c_.stall[i];
    }
    if (sides_ == 1)
      in.rsp_ready[1] = chance() >= c_.stall[1];
    in.fwd_ready = chance() >= c_.fwd_stall;
    if (lrsp_.empty() && !last_ && sides_ == 2 && chance() < c_.lrsp) {
      RspFlit f;
      f.head = f.tail = true;
      f.hdr.op = DATA;
      f.hdr.dst = {self_.part, SM, upto(w_.part_sms)};
      f.hdr.tag = upto(1u << w_.tag_width);
      f.hdr.smask = 1 + upto(15);
      f.hdr.status = 0;
      f.data = this->fresh();
      f.trace = uint64_t(1) << 40;
      lrsp_.push_back(f);
      lrsp_offered_ = true;
    }
    in.lrsp_valid = lrsp_offered_;
    if (lrsp_offered_)
      in.lrsp = lrsp_.back();
    in.mem_req_ready = now_ % c_.mem_every == 0 && chance() >= c_.mem_stall && (c_.mem_reads == 0 || open_reads_ < c_.mem_reads);
    this->memory_step();
    if (offer_ < 0 && !answers_.empty()) {
      std::vector<int> ready;
      for (uint32_t k = 0; k < answers_.size() && k < 200; ++k) {
        if (answers_[k].due <= now_)
          ready.push_back(k);
      }
      if (!ready.empty())
        offer_ = ready[upto(ready.size())];
    }
    if (offer_ >= 0) {
      in.mem_rsp_valid = true;
      in.mem_rsp = answers_[offer_].rsp;
    }

    Out out = s_.eval(in);
    for (uint32_t i = 0; i < sides_; ++i) {
      if (in.req_valid[i] && out.req_ready[i])
        this->went_in(i);
    }
    for (uint32_t i = 0; i < SIDES; ++i) {
      if (out.rsp_valid[i] && in.rsp_ready[i])
        this->came_out(i, out.rsp[i]);
    }
    if (in.lrsp_valid && out.lrsp_ready)
      lrsp_offered_ = false;
    if (out.fwd_valid && in.fwd_ready)
      this->forwarded(out.fwd);
    if (in.mem_rsp_valid && out.mem_rsp_ready) {
      if (answers_[offer_].last_of_read)
        --open_reads_;
      answers_.erase(answers_.begin() + offer_);
      offer_ = -1;
      ++moves_;
    }
    if (out.mem_req_valid && in.mem_req_ready)
      this->memory_request(out.mem_req);
    s_.tick();
    ++now_;
  }

  void expect(Ref o) {
    if (o->foreign)
      return;
    if (o->wants_reply()) {
      uint64_t k = o->hdr.op == RD_PUSH ? this->key(o->push.group, o->hdr.tag, true) : this->key(o->hdr.ret, o->hdr.tag, false);
      v_.check(live_.emplace(k, o).second, "the test used a tag twice");
      o->open = (o->hdr.op == WR || o->hdr.op == AT) ? 0 : o->hdr.smask;
    }
    all_.push_back(o);
  }

  void went_in(uint32_t i) {
    ++moves_;
    held_[i] = false;
    Ref o = cur_[i];
    if (o->foreign)
      fwd_[i].push_back(o->flits[at_[i]]);
    if (++at_[i] < o->flits.size())
      return;
    at_[i] = 0;
    cur_[i].reset();
    o->acc = now_;
    if (o->foreign) {
      if (fwd_[i].empty())
        fwd_.erase(i);
      return;
    }
    if (o->blank) {                  // nobody counts it, and no access is before or after it
      ++blanks_[0];
      return;
    }
    by_sm_[sm(*o)].push_back(o);
    if (o->io) {
      io_[i].push_back(o);
    } else {
      for (uint32_t s = 0; s < 4; ++s) {
        if ((o->hdr.smask >> s) & 1)
          sectors_[o->hdr.addr * 4 + s].in[i].push_back(o);
      }
    }
    auto& p = mine_;
    uint32_t part = o->hdr.rqst.part, bytes = sectors_of(o->hdr.smask) * 32;
    if (o->hdr.smask) {
      (o->atomic() ? p.atomics : o->hdr.op == WR ? p.writes : p.reads)[part] += 1;
      (o->atomic() ? p.atomic_bytes : o->hdr.op == WR ? p.write_bytes : p.read_bytes)[part] += bytes;
    }
  }

  void came_out(uint32_t side, const RspFlit& f) {
    const auto& h = f.hdr;
    if (f.trace == uint64_t(1) << 40) {
      v_.check(side == XBAR && !lrsp_.empty() && values(w_, h) == values(w_, lrsp_.front().hdr) && f.data == lrsp_.front().data,
               "a reply of another partition was changed");
      if (!lrsp_.empty())
        lrsp_.pop_front();
      // No move: this test makes them without end, and they pass a slice that has stopped.
      return;
    }
    ++moves_;
    v_.check(f.head && f.tail && h.status == 0, "reply flit without head or tail");
    v_.check(side == (h.dst.part == self_.part ? XBAR : LINK), "a reply on the wrong side");
    auto it = live_.find(h.op == PUSH ? this->key(h.dst, h.ux.bar, true) : this->key(h.dst, h.tag, false));
    if (!v_.check(it != live_.end(), "a reply nobody waits for: kind " + std::to_string(h.op) + " tag " + std::to_string(h.tag)))
      return;
    Ref o = it->second;
    if (!v_.check(o->acc < now_, "answered before it was asked: " + this->text(*o)))
      return;
    bool data = o->open != 0;
    if (o->blank) {
      ++blanks_[1];
      v_.check(h.smask == o->hdr.smask && h.tag == o->hdr.tag, "a push of a fill value has other sectors: " + this->text(*o));
    }
    v_.check(h.op == (o->hdr.op == RD_PUSH ? PUSH : data ? DATA : ACK), "wrong kind of reply: " + this->text(*o));
    if (h.op == PUSH)
      v_.check(h.rmask == o->push.rmask && values(w_, h.ux) == values(w_, o->push.ux), "a push lost its receivers: " + this->text(*o));
    if (data) {
      v_.check(h.smask && (h.smask & ~o->open) == 0, "a sector twice, or not asked for: " + this->text(*o));
      if (o->fence() || o->atomic())
        v_.check(h.smask == o->hdr.smask, "one answer in parts: " + this->text(*o));
      for (uint32_t s = 0; s < 4; ++s) {
        if ((h.smask >> s) & 1)
          std::copy_n(&f.data[s * 32], 32, &o->got[s * 32]);
      }
      o->open &= ~h.smask;
      if (o->open)
        return;
    }
    o->ans = now_;
    o->replied = true;
    if (o->atomic() && o->hdr.aux.aop == A_SC) {
      uint32_t b = 0;
      while (!o->mask[b])
        ++b;
      ++sc_[0];
      sc_[1] += o->got[b] == 0;
    }
    live_.erase(it);
    if (!o->fence())
      longest_[o->side] = std::max(longest_[o->side], now_ - o->acc);
    if (o->fence()) {
      auto& q = by_sm_[sm(*o)];
      auto end = std::find(q.begin(), q.end(), o);
      if (end == q.end())            // a later fence was answered first and covered everything
        end = q.begin();
      // Its own read may come later than what it left in memory.
      const uint64_t flush = o->hdr.op == FLUSH ? ++flushes_ : NEVER;
      for (auto at = q.begin(); at != end; ++at) {
        auto& e = *at;
        if (o->hdr.op == FLUSH)
          e->flush = std::min(e->flush, flush);
        if (e->io)
          v_.check(e->device <= now_, "a fence was answered before the device saw " + this->text(*e));
        e->ans = std::min(e->ans, now_);
      }
      if (o->hdr.op == FLUSH)        // an outstanding fence in front must not hide these from a later flush
        q.erase(q.begin(), end);
    }
    if (o->hdr.op == FLUSH) {
      // What memory holds now is a value of the time since the flush went in, and
      // no older than what this SM wrote before.
      for (auto& l : image_) {
        auto m = std::make_shared<Op>();
        m->snapshot = true;
        m->id = o->id;
        m->side = 2;
        m->hdr.addr = l.first;
        m->hdr.smask = 15;
        m->got = l.second;
        m->acc = o->acc;
        m->ans = now_;
        m->hdr.rqst = o->hdr.rqst;
        m->flush = flushes_;
        for (uint32_t s = 0; s < 4; ++s) {
          auto at = sectors_.find(l.first * 4 + s);
          if (at != sectors_.end())
            at->second.in[2].push_back(m);
        }
      }
    }
  }

  void forwarded(const ReqFlit& f) {
    ++moves_;
    ++mine_.fwd_flits;
    if (f.head)
      fwd_from_ = -1;
    for (uint32_t i = 0; i < 2 && fwd_from_ < 0; ++i) {
      if (fwd_.count(i) && !fwd_[i].empty() && fwd_[i].front().trace == f.trace)
        fwd_from_ = i;
    }
    if (!v_.check(fwd_from_ >= 0 && fwd_.count(fwd_from_) && !fwd_[fwd_from_].empty(), "forwarded out of order"))
      return;
    auto& q = fwd_[fwd_from_];
    ReqHdr want = q.front().hdr;
    want.dst = {want.home.part, SLICE, want.home.slice};
    v_.check(values(w_, f.hdr) == values(w_, want) && f.data == q.front().data && f.head == q.front().head && f.tail == q.front().tail,
             "a forwarded flit was changed or mixed with another packet");
    q.pop_front();
    if (q.empty())
      fwd_.erase(fwd_from_);
  }

  /////////////////////////////////////////////////////////////////////////////
  // Memory: requests of a line in their order, everything else in any.

  struct Request { uint64_t due; ReqHdr hdr; Line data; ByteMask bytes; };
  struct Answer  { uint64_t due; MemRsp rsp; bool last_of_read; };

  uint64_t later() { return now_ + c_.mem_latency / 2 + (c_.mem_jitter ? upto(c_.mem_jitter) : 0); }

  void memory_request(const MemReq& f) {
    ++moves_;
    const uint32_t per = port_ / 32;
    if (f.head) {
      write_ = {0, f.hdr, Line{}, ByteMask()};
      blocks_ = f.hdr.smask;
      v_.check(f.hdr.smask != 0, "a memory request for nothing");
    }
    auto& h = write_.hdr;
    v_.check(values(w_, h) == values(w_, f.hdr), "a memory packet changes its header");
    if (h.op == RD) {
      v_.check(f.head && f.tail, "a read of memory with several flits");
      mine_.mem_reads += 1;
      mine_.mem_read_bytes += sectors_of(h.smask) * 32;
      ++open_reads_;
    } else {
      v_.check(h.op == WR && h.ackw, "neither a read nor a write of memory");
      uint32_t low = kth_sector(blocks_, 0) / per;
      uint32_t here = blocks_ & (((1u << per) - 1) << (low * per));
      for (uint32_t b = 0; b < port_; ++b) {
        uint32_t at = low * port_ + b;
        write_.bytes[at] = f.bytes[b];
        write_.data[at] = f.data[b];
        v_.check(!f.bytes[b] || ((h.smask >> (at / 32)) & 1), "a byte outside its sectors");
      }
      blocks_ &= ~here;
      v_.check(f.tail == (blocks_ == 0), "a write to memory of the wrong length");
      mine_.mem_write_bytes += sectors_of(here) * 32;
      if (!f.tail)
        return;
      mine_.mem_writes += 1;
    }
    bool io = h.addr < IO_LINES && !(h.addr == 0 && (h.smask & 3));
    Request r = write_;
    r.due = later();
    if (io) {
      this->device(r);
      return;
    }
    auto& q = waiting_[h.addr];
    if (!q.empty())
      r.due = std::max(r.due, q.back().due);
    q.push_back(r);
  }

  void memory_step() {
    for (auto it = waiting_.begin(); it != waiting_.end();) {
      auto& q = it->second;
      while (!q.empty() && q.front().due <= now_) {
        const auto& r = q.front();
        Line& line = this->image(r.hdr.addr);
        if (r.hdr.op == RD) {
          this->read_answer(r.hdr, line);
        } else {
          for (uint32_t b = 0; b < LINE_SIZE; ++b) {
            if (r.bytes[b])
              line[b] = r.data[b];
          }
          this->acknowledge(r.hdr);
        }
        q.pop_front();
      }
      it = q.empty() ? waiting_.erase(it) : std::next(it);
    }
  }

  void acknowledge(const ReqHdr& h) {
    Answer a{later(), {}, false};
    a.rsp.hdr.op = ACK;
    a.rsp.hdr.dst = h.ret;
    a.rsp.hdr.tag = h.tag;
    answers_.push_back(a);
  }

  void read_answer(const ReqHdr& h, const Line& line) {
    const uint32_t per = port_ / 32;
    uint32_t left = 0;
    auto count = std::make_shared<uint32_t>(0);
    for (uint32_t b = 0; b < 4 / per; ++b)
      left += ((h.smask >> (b * per)) & ((1u << per) - 1)) != 0;
    std::vector<Answer> parts;
    uint64_t last = 0;
    for (uint32_t b = 0; b < 4 / per; ++b) {
      uint32_t here = h.smask & (((1u << per) - 1) << (b * per));
      if (!here)
        continue;
      Answer a{later(), {}, false};
      a.rsp.hdr.op = DATA;
      a.rsp.hdr.dst = h.ret;
      a.rsp.hdr.tag = h.tag;
      a.rsp.hdr.smask = here;
      for (uint32_t i = 0; i < port_; ++i) {
        uint32_t at = b * port_ + i;
        a.rsp.data[i] = ((here >> (at / 32)) & 1) ? line[at] : uint8_t(rng_());   // not asked for: rubbish
      }
      last = std::max(last, a.due);
      parts.push_back(a);
    }
    // A read is open until its last part went; which one that is does not matter much.
    parts.back().due = last;
    parts.back().last_of_read = true;
    for (auto& a : parts)
      answers_.push_back(a);
  }

  /////////////////////////////////////////////////////////////////////////////
  // The device: every access once, in the order of each input.

  void device(const Request& r) {
    const auto& h = r.hdr;
    ++io_seen_;
    uint32_t side = h.addr & 1;
    if (h.op == RD) {
      Line v = this->fresh();
      if (!io_[side].empty())
        this->io_match(side, r, v);
      this->read_answer(h, v);
    } else {
      if (!io_[side].empty())
        this->io_match(side, r, r.data);
      this->acknowledge(h);
    }
  }

  void io_match(uint32_t side, const Request& r, const Line& v) {
    Ref o = io_[side].front();
    io_[side].pop_front();
    ++io_matched_;
    o->device = now_;
    bool ok = o->hdr.op == r.hdr.op && o->hdr.addr == r.hdr.addr && o->hdr.smask == r.hdr.smask;
    if (o->hdr.op == WR) {
      ok = ok && o->mask == r.bytes;
      for (uint32_t b = 0; b < LINE_SIZE; ++b)
        ok = ok && (!o->mask[b] || o->data[b] == r.data[b]);
    } else {
      o->data = v;                   // what its reply has to bring
    }
    v_.check(ok, "the device got something else than " + this->text(*o));
  }

  void check_device() {
    v_.check(io_seen_ == io_matched_ && io_[0].empty() && io_[1].empty(), "I/O accesses lost or doubled");
    for (auto& o : all_) {
      if (!o->io || o->hdr.op != RD)
        continue;
      for (uint32_t s = 0; s < 4; ++s) {
        if ((o->hdr.smask >> s) & 1)
          v_.check(std::memcmp(&o->got[s * 32], &o->data[s * 32], 32) == 0, "wrong data from the device: " + this->text(*o));
      }
      v_.check(o->device > o->acc && o->device < o->ans, "the device was read at another time: " + this->text(*o));
    }
  }

  /////////////////////////////////////////////////////////////////////////////
  // The search. A state is how far each input has come and what the sector holds.

  struct Sector { std::vector<Ref> in[3]; };

  using At = std::array<uint32_t, 3>;
  struct Found {
    size_t total = 0, done = 0;
    bool ok = false, wide = false;
    std::map<At, std::set<State>> last;      // the furthest that any order gets
  };

  Found search(const std::vector<Ref>* in, uint32_t s, const State& first) {
    Found r;
    std::vector<uint64_t> soonest[3], flushed[3];
    for (uint32_t k = 0; k < 3; ++k) {
      soonest[k].assign(in[k].size() + 1, NEVER);
      flushed[k].assign(in[k].size() + 1, NEVER);
      for (size_t i = in[k].size(); i--;) {
        soonest[k][i] = std::min(soonest[k][i + 1], in[k][i]->ans);
        flushed[k][i] = std::min(flushed[k][i + 1], in[k][i]->flush);
      }
      r.total += in[k].size();
    }
    std::map<At, std::set<State>> now, next;
    now[{0, 0, 0}].insert(first);
    for (; r.done < r.total; ++r.done) {
      next.clear();
      for (auto& n : now) {
        for (uint32_t k = 0; k < 3; ++k) {
          uint32_t i = n.first[k];
          if (i == in[k].size())
            continue;
          const Op& o = *in[k][i];
          bool may = true;
          for (uint32_t j = 0; j < 3; ++j)
            may = may && (j == k || soonest[j][n.first[j]] >= o.acc);
          // Memory holds what the flush's own SM sent before it.
          if (k == 2)
            may = may && flushed[0][n.first[0]] > o.flush && flushed[1][n.first[1]] > o.flush;
          if (!may)
            continue;
          At to = n.first;
          ++to[k];
          for (State st : n.second) {
            if (step(o, s, st))
              next[to].insert(st);
          }
        }
      }
      size_t states = 0;
      for (auto& n : next)
        states += n.second.size();
      widest_ = std::max(widest_, states);
      // 830 runs of a sound slice needed at most 329 states.
      if (next.empty() || states > 5000) {
        r.wide = !next.empty();
        r.last = std::move(now);
        return r;
      }
      now.swap(next);
    }
    r.ok = true;
    return r;
  }

  static void bytes(const char* what, const uint8_t* b) {
    std::printf("  %s ", what);
    for (uint32_t i = 0; i < 32; ++i)
      std::printf("%02x%s", b[i], i % 4 == 3 ? " " : "");
    std::printf("\n");
  }

  void show(const std::vector<Ref>* in, uint32_t s, const Found& r) {
    for (auto& n : r.last) {
      for (uint32_t k = 0; k < 3; ++k) {
        for (uint32_t i = n.first[k] < 3 ? 0 : n.first[k] - 3; i < n.first[k] + 2 && i < in[k].size(); ++i) {
          const Op& o = *in[k][i];
          std::printf("  %s%s\n", i == n.first[k] ? "> " : "  ", this->text(o).c_str());
          if (o.wants_reply() && o.hdr.op != WR && o.hdr.op != AT)
            bytes("            got ", &o.got[s * 32]);
          if (o.hdr.op == WR || o.atomic())
            bytes("            data", &o.data[s * 32]);
        }
      }
      uint32_t few = 0;
      for (auto& st : n.second) {
        if (++few <= 3)
          bytes("  the sector is", st.v.data());
      }
      break;
    }
  }

  void check_order() {
    for (auto& x : sectors_) {
      uint32_t s = x.first % 4;
      auto& in = x.second.in;
      State first;
      this->image(x.first / 4);
      std::copy_n(&first_[x.first / 4][s * 32], 32, first.v.begin());
      Found r = this->search(in, s, first);
      accesses_ += r.total;
      undecided_ += r.wide;
      if (undecided_ > 3)
        break;
      if (r.ok || r.wide) {
        v_.check(true, "");
        continue;
      }
      // The requests alone, then with one flush after the other.
      std::vector<Ref> part[3] = {in[0], in[1], {}};
      Found p = this->search(part, s, first);
      std::string which = "the answers alone";
      for (uint32_t i = 0; i < in[2].size() && p.ok; ++i) {
        part[2] = {in[2][i]};
        p = this->search(part, s, first);
        which = "the answers and memory at flush #" + std::to_string(in[2][i]->id);
      }
      if (p.ok)
        which = "several flushes together";
      v_.check(false, "no order explains sector " + std::to_string(s) + " of line " + hex(x.first / 4) + ", " + which);
      if (v_.errors <= 5)
        this->show(p.ok ? in : part, s, p.ok ? r : p);
    }
    v_.check(undecided_ == 0, "too many orders are possible to decide in " + std::to_string(undecided_) + " sectors");
    std::printf("%-46s %7llu cycles, %6llu accesses in order (%zu sectors, %zu undecided, at most %zu states), longest wait %llu %llu, SC %u of %u\n",
                v_.where.c_str(), (unsigned long long)now_, (unsigned long long)accesses_, sectors_.size(), undecided_, widest_,
                (unsigned long long)longest_[0], (unsigned long long)longest_[1], sc_[1], sc_[0]);
  }

  // SimX's counters against what this test counted at the ports. The RTL bench
  // compares the RTL's with SimX's, and has none here itself.
  void check_counters() {
    Perf p = s_.perf();
    uint64_t all = 0;
    for (uint32_t i = 0; i < w_.parts; ++i)
      all += p.reads[i] + p.writes[i] + p.atomics[i];
    if (all == 0)
      return;
    auto same = [&](const char* what, uint64_t got, uint64_t want) {
      v_.check(got == want, std::string("counter ") + what + " is " + std::to_string(got) + ", not " + std::to_string(want));
    };
    for (uint32_t i = 0; i < w_.parts; ++i) {
      same("reads", p.reads[i], mine_.reads[i]);
      same("writes", p.writes[i], mine_.writes[i]);
      same("atomics", p.atomics[i], mine_.atomics[i]);
      same("read bytes", p.read_bytes[i], mine_.read_bytes[i]);
      same("write bytes", p.write_bytes[i], mine_.write_bytes[i]);
      same("atomic bytes", p.atomic_bytes[i], mine_.atomic_bytes[i]);
    }
    same("forwarded flits", p.fwd_flits, mine_.fwd_flits);
    same("memory reads", p.mem_reads, mine_.mem_reads);
    same("memory read bytes", p.mem_read_bytes, mine_.mem_read_bytes);
    same("memory writes", p.mem_writes, mine_.mem_writes);
    same("memory write bytes", p.mem_write_bytes, mine_.mem_write_bytes);
  }

  Slice&   s_;
  Verdict& v_;
  Setup    c_;
  std::mt19937_64 rng_;
  Shape    w_;
  Node     self_;
  uint32_t port_, sides_;
  uint64_t now_ = 0, moves_ = 0, last_id_ = 0, last_tag_ = 0;
  std::vector<uint64_t> lines_;
  uint64_t last_line_[2] = {};

  Ref      cur_[2];
  uint32_t at_[2] = {};
  bool     held_[2] = {};
  uint32_t sent_[2] = {};
  uint32_t last_ = 0;
  std::deque<Ref> ending_;
  std::map<uint64_t, Ref> live_;
  std::vector<Ref> all_;
  std::map<uint64_t, std::deque<Ref>> by_sm_;
  std::map<uint64_t, Sector> sectors_;
  std::map<uint32_t, std::deque<ReqFlit>> fwd_;
  int      fwd_from_ = -1;
  std::deque<RspFlit> lrsp_;
  bool     lrsp_offered_ = false;
  uint64_t longest_[2] = {};

  std::unordered_map<uint64_t, Line> image_, first_;
  Request  write_{};
  uint32_t blocks_ = 0, open_reads_ = 0;
  std::map<uint64_t, std::deque<Request>> waiting_;
  std::vector<Answer> answers_;
  int      offer_ = -1;
  std::deque<Ref> io_[2];
  uint64_t io_seen_ = 0, io_matched_ = 0, accesses_ = 0;
  size_t   widest_ = 0, undecided_ = 0;
  uint64_t flushes_ = 0;
  uint64_t blanks_[2] = {};          // pushes of a fill value in, out
  uint32_t sc_[2] = {};               // how many, how many succeeded
  Perf     mine_;
};

///////////////////////////////////////////////////////////////////////////////
// Rates and waits: a plain load without a memory of values.

struct Want {
  uint32_t op = RD, rqst = 0, smask = 15, aop = A_ADD, ekind = ELEM_UNSIGNED;
  uint64_t line = 0;
  bool     ackw = false, partial = false;
  bool     fill = false;             // of a push
  uint32_t out = XBAR;               // of a push: the side its receivers are at
};

class Flow {
public:
  std::function<bool(uint32_t side, Want&)> next = [](uint32_t, Want&) { return false; };
  bool     take[2] = {true, true};   // replies
  uint32_t latency = 100;
  double   rate = 128;               // of memory, in bytes per cycle

  uint64_t now = 0, moved = 0;
  uint64_t packets[2] = {}, flits[2] = {}, answers[2] = {};
  uint64_t reads = 0, stores = 0, atomics = 0;        // reads in lines, the others in sectors
  uint64_t fill_bytes = 0, mem_bytes = 0;
  uint64_t took = 0;                 // from the acceptance of the last answered lone packet to its answer
  bool     answered = false;

  Flow(Slice& s) : s_(s), w_(s.shape()), self_(s.self()), port_(s.mem_bytes()) { s_.reset(); }

  // One packet beside everything else, on its own input. The input's stream pauses for it.
  void lone(uint32_t side, const Want& w) {
    lone_[side] = true;
    lone_w_[side] = w;
    answered = false;
  }

  void clear() {
    for (uint32_t i = 0; i < 2; ++i)
      packets[i] = flits[i] = answers[i] = 0;
    reads = stores = atomics = fill_bytes = mem_bytes = 0;
    start_ = now;
  }
  double cycles() const { return double(now - start_); }

  void run(uint64_t n) {
    for (uint64_t i = 0; i < n; ++i)
      this->cycle();
  }

private:
  struct Packet { std::vector<ReqFlit> f; uint32_t at = 0; bool lone = false; };

  void build(uint32_t side, const Want& w, Packet& p) {
    ReqHdr h;
    uint32_t part = side == XBAR ? self_.part : (self_.part + 1) % w_.parts;
    h.op = w.op;
    h.rqst = h.ret = {part, SM, w.rqst};
    h.home = {self_.part, self_.index};
    h.dst = self_;
    h.tag = (tag_[side]++) & ((1u << w_.tag_width) - 1);
    h.addr = w.line;
    h.smask = w.smask;
    h.ackw = w.ackw;
    h.aux.aop = w.aop;
    h.aux.esize = 1;
    h.aux.ekind = w.ekind;
    bool payload = w.op == WR || w.op == AT || w.op == AT_RET;
    if (w.partial) {
      h.bytes = BYTES_RUN;
      h.aux.first = 4;
      h.aux.last = 11;
    }
    uint32_t n = payload ? std::max(1u, sectors_of(w.smask)) : 1;
    for (uint32_t k = 0; k < n; ++k) {
      ReqFlit f;
      f.hdr = h;
      f.head = k == 0;
      f.tail = k + 1 == n;
      f.trace = trace_ + 1;
      for (uint32_t b = 0; b < SECTOR_SIZE; ++b)
        f.data[b] = uint8_t(trace_ >> (b % 4 * 8));
      if (w.op == RD_PUSH) {
        Push x;
        x.group = {w.out == XBAR ? self_.part : (self_.part + 1) % w_.parts, SM, w.rqst};
        x.rmask = 1;
        x.ux.fill = w.fill;
        x.ux.bar = h.tag;
        auto bits = pack(w_, x);
        std::memcpy(f.data.data(), bits.data(), bits.size() * 4);
      }
      p.f.push_back(f);
    }
    ++trace_;
    p.at = 0;
  }

  void cycle() {
    In in;
    uint32_t sides = w_.parts > 1 ? 2 : 1;
    for (uint32_t i = 0; i < sides; ++i) {
      if (cur_[i].f.empty()) {
        Want w;
        if (lone_[i]) {
          this->build(i, lone_w_[i], cur_[i]);
          cur_[i].lone = true;
          offered_ = now;
          lone_trace_ = cur_[i].f[0].trace;
          lone_[i] = false;
        } else if (next(i, w)) {
          this->build(i, w, cur_[i]);
          cur_[i].lone = false;
        }
      }
      if (!cur_[i].f.empty()) {
        in.req_valid[i] = true;
        in.req[i] = cur_[i].f[cur_[i].at];
      }
    }
    in.rsp_ready[0] = take[0];
    in.rsp_ready[1] = take[1];
    in.fwd_ready = true;
    credit_ = std::min(credit_ + rate, std::max(rate, double(LINE_SIZE)));
    in.mem_req_ready = credit_ >= 0 && back_.size() < 2000;
    in.mem_rsp_valid = !back_.empty() && back_.front().first <= now;
    if (in.mem_rsp_valid)
      in.mem_rsp = back_.front().second;
    Out out = s_.eval(in);
    for (uint32_t i = 0; i < sides; ++i) {
      if (!in.req_valid[i] || !out.req_ready[i])
        continue;
      moved = now;
      auto& p = cur_[i];
      ++flits[i];
      if (++p.at == p.f.size()) {
        const auto& h = p.f[0].hdr;
        ++packets[i];
        stores += h.op == WR ? sectors_of(h.smask) : 0;
        atomics += (h.op == AT || h.op == AT_RET) ? sectors_of(h.smask) : 0;
        p.f.clear();
      }
    }
    for (uint32_t i = 0; i < 2; ++i) {
      if (!out.rsp_valid[i] || !in.rsp_ready[i])
        continue;
      moved = now;
      ++answers[i];
      reads += out.rsp[i].hdr.op == DATA || out.rsp[i].hdr.op == PUSH;
      if (offered_ != NEVER && lone_trace_ == out.rsp[i].trace) {
        answered = true;
        took = now - offered_;
        offered_ = NEVER;
      }
    }
    if (in.mem_rsp_valid && out.mem_rsp_ready)
      back_.pop_front();
    if (out.mem_req_valid && in.mem_req_ready) {
      const auto& h = out.mem_req.hdr;
      const uint32_t per = port_ / 32;
      uint32_t bytes = h.op == RD ? sectors_of(h.smask) * 32 : port_;
      if (h.op == WR) {              // the flit's own sectors: what a bus of this width carries
        bytes = 0;
        for (uint32_t k = 0; k < per; ++k) {
          bool any = false;
          for (uint32_t b = 0; b < 32; ++b)
            any |= out.mem_req.bytes[k * 32 + b];
          bytes += any * 32;
        }
      }
      credit_ -= bytes;
      mem_bytes += bytes;
      MemRsp r;
      r.hdr.dst = h.ret;
      r.hdr.tag = h.tag;
      if (h.op == RD) {
        fill_bytes += bytes;
        for (uint32_t b = 0; b < 4 / per; ++b) {
          r.hdr.op = DATA;
          r.hdr.smask = h.smask & (((1u << per) - 1) << (b * per));
          if (r.hdr.smask)
            back_.emplace_back(now + latency, r);
        }
      } else if (out.mem_req.tail) {
        r.hdr.op = ACK;
        back_.emplace_back(now + latency, r);
      }
    }
    s_.tick();
    ++now;
  }

  Slice&   s_;
  Shape    w_;
  Node     self_;
  uint32_t port_;
  uint64_t start_ = 0, trace_ = 0, offered_ = NEVER;
  uint32_t tag_[2] = {};
  double   credit_ = 0;
  Packet   cur_[2];
  bool     lone_[2] = {};
  Want     lone_w_[2];
  uint64_t lone_trace_ = 0;
  std::deque<std::pair<uint64_t, MemRsp>> back_;
};

// What a miss reads from memory, counted by hand for blocks of 32, 64 and 128
// bytes, one request after the other on a line that nobody else uses. A load or
// an atomic that lacks a sector reads its block without the sectors that are
// complete already. A store of whole sectors reads nothing. A store of a part
// of a sector reads like a load: this slice keeps no byte masks (the H100 does,
// and reads only for the load that follows).
template <typename Rep>
void run_halves(Slice& s, Rep& rep, uint64_t seed) {
  struct Step { uint32_t op, smask; bool partial; uint32_t reads[3]; };
  struct Program { const char* name; std::vector<Step> steps; };
  const uint32_t A = AT_RET;
  const Program programs[] = {
    {"loads",                          {{RD, 1, 0, {32, 64, 128}}, {RD, 2, 0, {32, 0, 0}}, {RD, 4, 0, {32, 64, 0}}, {RD, 8, 0, {32, 0, 0}}}},
    {"the upper sector first",         {{RD, 8, 0, {32, 64, 128}}, {RD, 4, 0, {32, 0, 0}}, {RD, 3, 0, {64, 64, 0}}}},
    {"a load of both halves",          {{RD, 6, 0, {64, 128, 128}}, {RD, 15, 0, {64, 0, 0}}}},
    {"a whole sector stored",          {{WR, 1, 0, {0, 0, 0}}, {RD, 1, 0, {0, 0, 0}}, {RD, 2, 0, {32, 32, 96}}, {RD, 15, 0, {64, 64, 0}}}},
    {"a sector stored in part",        {{WR, 1, 1, {32, 64, 128}}, {RD, 1, 0, {0, 0, 0}}, {RD, 2, 0, {32, 0, 0}}}},
    {"stored in part beside a load",   {{RD, 8, 0, {32, 64, 128}}, {WR, 4, 1, {32, 0, 0}}, {RD, 4, 0, {0, 0, 0}}}},
    {"two sectors stored in part",     {{WR, 3, 1, {64, 64, 128}}, {RD, 1, 0, {0, 0, 0}}, {RD, 2, 0, {0, 0, 0}}}},
    {"stored whole, then in part",     {{WR, 2, 0, {0, 0, 0}}, {WR, 2, 1, {0, 0, 0}}, {WR, 1, 1, {32, 32, 96}}, {RD, 2, 0, {0, 0, 0}}}},
    {"an atomic",                      {{A, 4, 0, {32, 64, 128}}, {A, 4, 0, {0, 0, 0}}, {RD, 8, 0, {32, 0, 0}}, {RD, 1, 0, {32, 64, 0}}}},
    {"an atomic on a stored sector",   {{WR, 2, 0, {0, 0, 0}}, {A, 2, 0, {0, 0, 0}}, {A, 1, 0, {32, 32, 96}}}},
    {"an atomic on one stored partly", {{WR, 8, 1, {32, 64, 128}}, {A, 8, 0, {0, 0, 0}}, {RD, 4, 0, {32, 0, 0}}}},
    {"a whole line stored",            {{WR, 15, 0, {0, 0, 0}}, {RD, 15, 0, {0, 0, 0}}, {A, 15, 0, {0, 0, 0}}}},
  };
  const uint32_t which = s.fetch_bytes() == 32 ? 0 : s.fetch_bytes() == 64 ? 1 : 2;
  std::mt19937_64 rng(seed);
  Flow f(s);
  f.run(s.sets() + 10);
  uint32_t steps = 0;
  for (uint32_t side = 0; side < (s.shape().parts > 1 ? 2u : 1u); ++side) {
    for (auto& p : programs) {
      const uint64_t line = IO_LINES + rng() % ((uint64_t(1) << 32) - IO_LINES);
      for (uint32_t k = 0; k < p.steps.size(); ++k, ++steps) {
        const auto& t = p.steps[k];
        Want w;
        w.op = t.op;
        w.smask = t.smask;
        w.partial = t.partial;
        w.ackw = (t.op == WR);
        w.line = line;
        const uint64_t before = f.fill_bytes;
        f.lone(side, w);
        f.run(2 * f.latency + 200);
        rep.where = std::string("memory reads, ") + p.name + ", request " + std::to_string(k);
        rep.check(f.answered, "no answer");
        rep.check(f.fill_bytes - before == t.reads[which], std::to_string(f.fill_bytes - before) + " bytes, not " + std::to_string(t.reads[which]));
      }
    }
  }
  std::printf("memory reads of %u requests with blocks of %u bytes counted\n", steps, s.fetch_bytes());
}

// Lines of one set of one lane.
inline std::vector<uint64_t> lines_of_set(const Slice& s, uint32_t set, uint32_t n, std::mt19937_64& rng) {
  std::vector<uint64_t> v;
  while (v.size() < n) {
    uint64_t line = s.own_line(rng() % ((uint64_t(1) << 32) / s.slices()));
    if (line >= IO_LINES && s.set_of(line) == set)
      v.push_back(line);
  }
  return v;
}

///////////////////////////////////////////////////////////////////////////////
// Locks as programs use them, by many harts of several SMs at both inputs.

class Harts {
public:
  enum Program {
    COUNT,                           // load-reserved, store-conditional of the value + 1
    LOCK,                            // spins with load-reserved while the lock is taken
    NESTED                           // takes a second lock inside the first
  };
  // With a crowd, all harts but the last never stop on the first line, and the
  // last one alone is counted on the second.
  enum Crowd { NONE, COUNTERS, SPINNERS };
  struct Case {
    const char* name;
    Program  program;
    uint32_t harts, rounds;
    bool     two, same_slot, warps;
    uint32_t lines = 0;              // of one slot, spread over sets, instead of one or two
    Crowd    crowd = NONE;
    uint32_t slow = 1;               // times the way of the last hart
    uint32_t away = 0;               // cycles of other work after a store-conditional that failed
    uint32_t quit = 0;               // failures after which all but the last two harts leave for good
  };

  Harts(Slice& s, const Case& c, uint64_t seed) : s_(s), c_(c), w_(s.shape()), self_(s.self()), rng_(seed) {
    uint32_t place = rng_() % s.sets();
    auto near = lines_of_set(s, place, 2, rng_);
    lock_ = {near[0], c.same_slot ? near[1] : lines_of_set(s, place ^ 1, 1, rng_)[0]};
    if (c.lines) {
      // Sets of one lane that share a reservation slot; half of the ways of each.
      const uint32_t sets = VX_CFG_L2_SLICE_SETS, step = VX_CFG_L2_SLICE_STATIONS, lane = place - place % sets;
      const uint32_t per = std::max(1u, s.ways() / 2), of = std::max(1u, sets / step);
      lock_.clear();
      for (uint32_t k = 0; k < std::min(c.lines, per * of); ++k) {
        if (k < of)
          pools_.push_back(lines_of_set(s, lane + (place + k * step) % sets, per, rng_));
        lock_.push_back(pools_[k % of][k / of]);
      }
    }
    values_.resize(lock_.size());
    through_.resize(lock_.size());
    last_.resize(lock_.size());
    count_[0] = lines_of_set(s, place ^ 2, 1, rng_)[0];
    count_[1] = lines_of_set(s, place ^ 3, 1, rng_)[0];
    const uint32_t sms = std::min(w_.part_sms, 8u);
    for (uint32_t i = 0; i < c.harts; ++i) {
      Hart h;
      h.warp = i / 32;
      h.side = (w_.parts > 1) ? (c.warps ? h.warp : i) % 2 : 0;
      h.sm = (c.warps ? h.warp : i / 2) % sms;
      h.which = c.two && c.program != NESTED ? (c.warps ? h.warp / 2 : i / 2) % 2 : 0;
      if (c.lines)
        h.which = i % lock_.size();
      if (c.crowd != NONE)
        h.which = (i + 1 == c.harts);
      h.left = (c.crowd != NONE && h.which == 0) ? ~0u : c.rounds;
      h.quits = c.quit && i + 2 < c.harts;
      total += (h.left == ~0u || h.quits) ? 0 : h.left;
      harts_.push_back(h);
    }
    // Some are always nearer than others.
    far_[0] = 40 + rng_() % 100;
    far_[1] = far_[0] + 40;
    jitter_ = rng_() % 3 ? 1 + rng_() % 40 : 1;
    // A crowd fills the input and then goes round in one order whatever its way:
    // without a start of its own for each hart all seeds would be one run.
    for (auto& h : harts_)
      h.from = rng_() % START;
    s_.reset();
  }

  uint64_t now = 0, done = 0, total = 0, tries = 0, longest = 0, row = 0;
  bool     stuck = false, wrote = false;

  // The rule of the RISC-V manual for a load-reserved and store-conditional
  // loop: some hart gets through. A turn of every hart is a round trip and the
  // two atomics of each, at most 5 cycles at the bank; nobody through in 400
  // such turns, six times what a reservation withstands, means nobody ever.
  // The rule holds for the reservation set of every hart that tries, so each
  // line has to go on, whatever is done to the others. Beside a crowd a hart may
  // have to be drawn first: in 20 turns per hart a fair draw misses it once in
  // e^20 times.
  void run() {
    const uint64_t most = std::max<uint64_t>(400, c_.crowd != NONE ? 20 * c_.harts : 0) * (uint64_t(far_[1] * c_.slow + jitter_ + 100 + c_.away) + 10 * c_.harts) + START;
    while (done < total) {
      this->cycle();
      for (uint32_t k = 0; k < last_.size(); ++k) {
        if (now - last_[k] > most && this->wanted(k)) {
          stuck = true;
          longest = now - last_[k];
          return;
        }
      }
    }
    // Answers of a crowd that are still on their way belong to its count.
    closing_ = true;
    auto open = [&] {
      return offer_[0] >= 0 || offer_[1] >= 0 || std::any_of(harts_.begin(), harts_.end(), [](const Hart& h) { return h.waits; });
    };
    for (uint64_t end = now + most; open() && now < end;)
      this->cycle();
    stuck = open();
  }

  bool counted() const {
    // A crowd may be stopped between the addition and the freeing of its lock.
    auto want = through_;
    for (auto& h : harts_)
      want[h.which] += h.step == FREE;
    return values_ == want;
  }

private:
  enum Step { GET, TAKE, READ, ADD, FREE };
  static constexpr uint32_t START = 5000;
  struct Hart {
    uint32_t side = 0, sm = 0, warp = 0, which = 0, left = 0, value = 0, depth = 0;
    Step     step = GET;
    bool     waits = false, quits = false;
    uint32_t failed = 0;             // in a row
    uint64_t from = 0;
  };

  // A lock inside a lock counts as one line.
  bool wanted(uint32_t k) const {
    if (c_.crowd == SPINNERS && k == 0)
      return false;
    for (auto& h : harts_) {
      if (h.which == k && h.left && !h.quits)
        return true;
    }
    return false;
  }

  bool spins(const Hart& h) const { return c_.crowd == SPINNERS && h.which == 0; }

  uint64_t line(const Hart& h) const {
    if (c_.program == COUNT)
      return lock_[h.which];
    return (h.step == READ || h.step == ADD) ? count_[h.which] : lock_[c_.program == NESTED ? h.depth : h.which];
  }

  ReqFlit request(uint32_t id) const {
    const auto& h = harts_[id];
    ReqFlit f;
    auto& r = f.hdr;
    r.op = AT_RET;
    r.rqst = r.ret = {h.side == XBAR ? self_.part : (self_.part + 1) % w_.parts, SM, h.sm};
    r.home = {self_.part, self_.index};
    r.dst = self_;
    r.tag = id;
    r.addr = this->line(h);
    r.smask = 1;
    r.bytes = BYTES_RUN;
    r.aux.first = 0;
    r.aux.last = 3;
    r.aux.esize = 1;
    r.aux.ekind = ELEM_UNSIGNED;
    r.aux.warp = h.warp;
    r.aux.thread = id % 32;
    uint32_t v = 0;
    switch (h.step) {
    case GET:  r.aux.aop = A_LR; break;
    case TAKE: r.aux.aop = A_SC; v = (c_.program == COUNT) ? h.value + 1 : 1; break;
    case READ: r.aux.aop = A_OR; break;
    case ADD:  r.aux.aop = A_SWAP; v = h.value + 1; break;
    case FREE: r.aux.aop = A_SWAP; break;
    }
    std::memcpy(f.data.data(), &v, 4);
    f.head = f.tail = true;
    f.trace = id + 1;
    return f;
  }

  void answer(uint32_t id, uint32_t v) {
    auto& h = harts_[id];
    const bool failed = h.step == TAKE && v != 0;
    const bool nested = c_.program == NESTED;
    switch (h.step) {
    case GET:
      h.value = v;
      if (!this->spins(h) && (c_.program == COUNT || v == 0))
        h.step = TAKE;
      break;
    case TAKE:
      ++tries;
      h.step = GET;
      h.failed = v ? h.failed + 1 : 0;
      if (h.left != ~0u)
        row = std::max<uint64_t>(row, h.failed);
      if (h.quits && h.failed == c_.quit)
        h.left = 0;
      if (v != 0)
        break;
      if (c_.program == COUNT) {
        values_[h.which] = std::max(values_[h.which], h.value + 1);
        this->next(h);
      } else if (nested && h.depth == 0) {
        h.depth = 1;
      } else {
        h.step = READ;
      }
      break;
    case READ:
      h.value = v;
      h.step = ADD;
      break;
    case ADD:                        // a second hart in here would lose an addition
      values_[h.which] = h.value + 1;
      h.step = FREE;
      break;
    case FREE:
      if (h.depth == 1) {
        h.depth = 0;
      } else {
        h.step = GET;
        this->next(h);
      }
      break;
    }
    h.waits = false;
    h.from = now + far_[h.side] * (id + 1 == c_.harts ? c_.slow : 1) + rng_() % jitter_ + (failed ? c_.away / 2 + rng_() % (c_.away / 2 + 1) : 0);
  }

  void next(Hart& h) {
    ++through_[h.which];
    if (h.quits) {
      --h.left;
    } else if (h.left != ~0u) {
      --h.left;
      ++done;
      longest = std::max(longest, now - last_[h.which]);
    }
    last_[h.which] = now;
  }

  // A warp in lockstep: nobody goes on before all have their answer.
  bool ready(uint32_t id) const {
    const auto& h = harts_[id];
    if (closing_ || h.waits || h.left == 0 || h.from > now)
      return false;
    for (uint32_t k = id / 32 * 32; c_.warps && k < std::min<uint32_t>(harts_.size(), id / 32 * 32 + 32); ++k) {
      const auto& o = harts_[k];
      if (o.left && sent_[k] != sent_[id] + 1 && (sent_[k] != sent_[id] || o.waits))
        return false;
    }
    return true;
  }

  void cycle() {
    In in;
    const uint32_t sides = w_.parts > 1 ? 2 : 1;
    sent_.resize(harts_.size());
    for (uint32_t i = 0; i < sides; ++i) {
      for (uint32_t k = 0; k < harts_.size() && offer_[i] < 0; ++k) {
        uint32_t id = (turn_[i] + k) % harts_.size();
        if (harts_[id].side == i && this->ready(id)) {
          offer_[i] = id;
          turn_[i] = id + 1;
        }
      }
      if (offer_[i] >= 0) {
        in.req_valid[i] = true;
        in.req[i] = this->request(offer_[i]);
      }
      in.rsp_ready[i] = true;
    }
    in.fwd_ready = in.mem_req_ready = true;
    in.mem_rsp_valid = !back_.empty() && back_.front().first <= now;
    if (in.mem_rsp_valid)
      in.mem_rsp = back_.front().second;
    Out out = s_.eval(in);
    for (uint32_t i = 0; i < sides; ++i) {
      if (in.req_valid[i] && out.req_ready[i]) {
        harts_[offer_[i]].waits = true;
        ++sent_[offer_[i]];
        offer_[i] = -1;
      }
    }
    for (uint32_t i = 0; i < sides; ++i) {
      if (out.rsp_valid[i]) {
        uint32_t v;
        std::memcpy(&v, out.rsp[i].data.data(), 4);
        this->answer(out.rsp[i].hdr.tag, v);
      }
    }
    if (in.mem_rsp_valid && out.mem_rsp_ready)
      back_.pop_front();
    if (out.mem_req_valid) {         // memory is zero, and no line leaves
      const auto& h = out.mem_req.hdr;
      const uint32_t per = s_.mem_bytes() / SECTOR_SIZE;
      wrote |= h.op != RD;
      MemRsp r;
      r.hdr.op = DATA;
      r.hdr.dst = h.ret;
      r.hdr.tag = h.tag;
      for (uint32_t b = 0; b < SECTORS / per; ++b) {
        r.hdr.smask = h.smask & (((1u << per) - 1) << (b * per));
        if (r.hdr.smask)
          back_.emplace_back(now + 100, r);
      }
    }
    s_.tick();
    ++now;
  }

  Slice&   s_;
  Case     c_;
  Shape    w_;
  Node     self_;
  std::mt19937_64 rng_;
  std::vector<uint64_t> lock_, last_;
  std::vector<std::vector<uint64_t>> pools_;
  std::vector<uint32_t> values_, through_;
  uint64_t count_[2];
  uint32_t far_[2], jitter_ = 1, turn_[2] = {};
  int      offer_[2] = {-1, -1};
  bool     closing_ = false;
  std::vector<Hart> harts_;
  std::vector<uint32_t> sent_;
  std::deque<std::pair<uint64_t, MemRsp>> back_;
};

template <typename Rep>
void run_harts(Slice& s, Rep& rep, uint64_t seed) {
  const Harts::Case cases[] = {
    {"counter, one line",                       Harts::COUNT,  512, 2,  false, true,  false},
    {"counter, one line, warps",                Harts::COUNT,  512, 2,  false, true,  true},
    {"counters, two lines of one slot",         Harts::COUNT,  512, 2,  true,  true,  false},
    {"counters, two lines of one slot, warps",  Harts::COUNT,  512, 2,  true,  true,  true},
    {"lock, one line",                          Harts::LOCK,   512, 1,  false, true,  false},
    {"locks, two lines of one slot",            Harts::LOCK,   512, 1,  true,  true,  false},
    {"lock in a lock, two slots, 2 harts",      Harts::NESTED, 2,   20, true,  false, false},
    {"lock in a lock, two slots, 64 harts",     Harts::NESTED, 64,  2,  true,  false, false},
    {"lock in a lock, one slot, 2 harts",       Harts::NESTED, 2,   20, true,  true,  false},
    {"lock in a lock, one slot, 64 harts",      Harts::NESTED, 64,  2,  true,  true,  false},
    {"one hart beside 1 that never stops",      Harts::COUNT,  2,   10, true,  true,  false, 2,   Harts::COUNTERS},
    {"one slow hart beside 1 that never stops", Harts::COUNT,  2,   10, true,  true,  false, 2,   Harts::COUNTERS, 4},
    {"one hart beside 63 that never stop",      Harts::COUNT,  64,  10, true,  true,  false, 2,   Harts::COUNTERS},
    {"one slow hart beside 63",                 Harts::COUNT,  64,  10, true,  true,  false, 2,   Harts::COUNTERS, 4},
    {"one hart beside 63 that only look",       Harts::COUNT,  64,  10, true,  true,  false, 2,   Harts::SPINNERS},
    {"one slow hart beside 63 that only look",  Harts::COUNT,  64,  10, true,  true,  false, 2,   Harts::SPINNERS, 4},
    {"every hart its own line, 128 harts",      Harts::COUNT,  128, 4,  true,  true,  false, 128},
    {"128 lines, 512 harts",                    Harts::COUNT,  512, 2,  true,  true,  false, 128},
    {"2 harts that do other work in between",   Harts::COUNT,  2,   10, false, true,  false, 0,   Harts::NONE, 1, 2000},
    {"64 harts that do other work in between",  Harts::COUNT,  64,  2,  false, true,  false, 0,   Harts::NONE, 1, 2000},
    {"64 on two lines of one slot, other work", Harts::COUNT,  64,  2,  true,  true,  false, 0,   Harts::NONE, 1, 2000},
    {"one hart 16 times slower beside 1",       Harts::COUNT,  2,   10, true,  true,  false, 2,   Harts::COUNTERS, 16},
    {"one hart 16 times slower beside 63",      Harts::COUNT,  64,  4,  true,  true,  false, 2,   Harts::COUNTERS, 16},
    {"one slow hart beside 255",                Harts::COUNT,  256, 2,  true,  true,  false, 2,   Harts::COUNTERS, 4},
    {"one lock beside another of 63 harts",     Harts::LOCK,   64,  4,  true,  true,  false, 0,   Harts::COUNTERS},
    {"one slow lock beside another of 63",      Harts::LOCK,   64,  4,  true,  true,  false, 0,   Harts::COUNTERS, 16},
    {"2 go on after 1 that failed once",        Harts::COUNT,  3,   40, false, true,  false, 0,   Harts::NONE, 1, 0, 1},
    {"2 go on after 1 that failed twice",       Harts::COUNT,  3,   40, false, true,  false, 0,   Harts::NONE, 1, 0, 2},
    {"2 go on after 510 that failed once",      Harts::COUNT,  512, 40, false, true,  false, 0,   Harts::NONE, 1, 0, 1},
    {"2 go on after 510 that failed twice",     Harts::COUNT,  512, 40, false, true,  false, 0,   Harts::NONE, 1, 0, 2},
    {"2 on two lines after 510 that failed 5",  Harts::COUNT,  512, 40, true,  true,  false, 0,   Harts::NONE, 1, 0, 5},
  };
  for (auto& c : cases) {
    Harts h(s, c, seed);
    h.run();
    rep.where = std::string("harts, ") + c.name;
    std::printf("%-42s %8llu cycles, %5llu of %5u through, %8llu tries, longest without one %llu, longest row of one hart %llu\n", c.name, (unsigned long long)h.now,
                (unsigned long long)h.done, uint32_t(h.total), (unsigned long long)h.tries, (unsigned long long)h.longest, (unsigned long long)h.row);
    rep.check(!h.stuck, "nobody gets through on one of the lines any more after " + std::to_string(h.done));
    rep.check(h.stuck || h.counted(), "a line has another number than went through on it");
    rep.check(!h.wrote, "a line left the slice, the test means nothing");
  }
}

// One packet beside an endless stream at the other input that wants the same
// bank, set, line or sector. The bound: the inputs take turns at a lane, so
// only what is already inside can be in front of the packet. That is at most
// all records of its lane, each replayed in 2 cycles and at most 4 cycles at
// the bank (a float atomic on one sector takes 5), and all entries, whose
// lines are fetched at `rate`; a packet that needs a way of a full set waits
// for a memory answer and meets the same again behind it.
template <typename Rep>
void run_lone(Slice& s, Rep& rep, uint64_t seed, uint32_t records, uint32_t entries) {
  if (s.shape().parts < 2)
    return;
  std::mt19937_64 rng(seed);
  uint32_t set = rng() % s.sets();
  auto lines = lines_of_set(s, set, 3 * s.ways(), rng);
  uint64_t count = 0;
  struct Stream { const char* name; std::function<void(Want&)> set; };
  auto line = [&](uint32_t n) { return lines[1 + rng() % n]; };
  std::vector<Stream> streams = {
    {"read hits on its line",       [&](Want& w) { w.line = lines[0]; }},
    {"read hits in its set",        [&](Want& w) { w.line = line(s.ways() - 2); }},
    {"stores to its sector",        [&](Want& w) { w.op = WR; w.line = lines[0]; w.smask = 1; }},
    {"whole lines to its set",      [&](Want& w) { w.op = WR; w.line = line(2 * s.ways()); }},
    {"atomics on its sector",       [&](Want& w) { w.op = AT; w.line = lines[0]; w.smask = 1; }},
    {"float atomics on its sector", [&](Want& w) { w.op = AT; w.line = lines[0]; w.smask = 1; w.aop = A_FADD; w.ekind = ELEM_FLOAT; }},
    {"float atomics on its line",   [&](Want& w) { w.op = AT_RET; w.line = lines[0]; w.aop = A_FADD; w.ekind = ELEM_FLOAT; }},
    {"atomics in its bank",         [&](Want& w) { w.op = AT; w.line = line(s.ways() - 2); w.smask = 1; }},
    {"misses in its set",           [&](Want& w) { w.line = line(2 * s.ways()); w.smask = 1; }},
    {"partial stores that miss",    [&](Want& w) { w.op = WR; w.line = line(2 * s.ways()); w.smask = 1; w.partial = true; }},
    {"new lines everywhere",        [&](Want& w) { w.line = s.own_line(IO_LINES + (++count << 8 | (rng() & 255))); }},
    {"atomics that miss",           [&](Want& w) { w.op = AT; w.line = line(2 * s.ways()); }},
  };
  struct Lone { const char* name; Want w; };
  std::vector<Lone> lone(6);
  lone[0].name = "read";
  lone[1].name = "miss";
  lone[2].name = "store";
  lone[2].w.op = WR;
  lone[2].w.ackw = true;
  lone[2].w.smask = 1;
  lone[3].name = "atomic";
  lone[3].w.op = AT_RET;
  lone[3].w.smask = 1;
  lone[4].name = "fence";
  lone[4].w.op = FENCE;
  lone[4].w.smask = 0;
  lone[5].name = "I/O";
  lone[5].w.smask = 1;
  const uint32_t latency = 100;
  const double rate = 25.6;
  uint64_t bound = 2 * (latency + uint64_t(entries * LINE_SIZE * 2 / rate) + records * (2 + 5) + 100);
  std::printf("longest wait of one packet beside a stream, bound %llu\n%-30s", (unsigned long long)bound, "");
  for (auto& l : lone)
    std::printf(" %13s", l.name);
  std::printf("   (from the crossbars, from the link)\n");
  for (auto& st : streams) {
    std::printf("%-30s", st.name);
    for (auto& l : lone) {
      uint64_t worst[2] = {0, 0};
      for (uint32_t side = 0; side < 2; ++side) {
        Flow f(s);
        f.latency = latency;
        f.rate = rate;
        f.next = [&](uint32_t i, Want& w) {
          if (i == side)
            return false;
          st.set(w);
          w.rqst = rng() % 4;
          return true;
        };
        f.run(3000);
        for (uint32_t t = 0; t < 12; ++t) {
          Want w = l.w;
          w.rqst = 1;
          if (l.w.op != FENCE)
            w.line = lines[0];
          if (std::string(l.name) == "miss")
            w.line = lines_of_set(s, set, 1, rng)[0];
          if (std::string(l.name) == "I/O")
            w.line = 8 + rng() % 100;
          f.lone(side, w);
          for (uint64_t n = 0; n < 4 * bound && !f.answered; ++n)
            f.run(1);
          if (!f.answered) {
            worst[side] = NEVER;
            break;
          }
          worst[side] = std::max(worst[side], f.took);
          f.run(rng() % 50);
        }
      }
      rep.where = std::string(l.name) + " beside " + st.name;
      rep.check(worst[0] <= bound && worst[1] <= bound, "waited longer than what was in front of it");
      std::printf(" %6lld %6lld", (long long)worst[0], (long long)worst[1]);
    }
    std::printf("\n");
  }
}

// The link takes one reply in `every` cycles, or none at all any more, and its
// SMs have asked for as much as the slice lets in. What do the SMs here still
// get? Requests that hit must not feel it. The other rows are printed only:
// their misses, fences and I/O share places with those of the link.
//
// The last rows are pushes: of lines, and of a fill value, which wait beside the
// lanes. A push stays in its partition and one of a fill value has its home there
// (pkg/multicast/note.md, sections 2 and 5), so it never leaves by the link: here
// they must not feel it either. If they did leave there, the few places for them
// would stand full and hold up those of this partition: printed only.
template <typename Rep>
void run_link_stopped(Slice& s, Rep& rep, uint64_t seed) {
  if (s.shape().parts < 2)
    return;
  using Set = std::function<void(Want&, std::mt19937_64&)>;
  Set hit = [&](Want& w, auto& r) { w.line = s.own_line(1000 + r() % 500); };
  Set miss = [&](Want& w, auto& r) { w.line = s.own_line(1000 + r() % 100000000); };
  Set some = [&](Want& w, auto& r) { w.line = s.own_line(1000 + (r() % 10 ? r() % 500 : r() % 100000000)); };
  Set fences = [&](Want& w, auto& r) {
    w.line = s.own_line(1000 + r() % 500);
    if (r() % 8 == 0) { w.op = FENCE; w.smask = 0; }
  };
  Set devices = [&](Want& w, auto& r) { w.line = r() % 8 ? s.own_line(1000 + r() % 500) : 8 + r() % 100; };
  auto push = [&](bool fill, uint32_t out, uint32_t each) -> Set {
    return [=, &s](Want& w, auto& r) {
      w.line = s.own_line(1000 + r() % 500);
      if (r() % each == 0) {
        w.op = RD_PUSH;
        w.fill = fill;
        w.out = out;
      }
    };
  };
  struct { const char* name; Set link, local; bool must; } runs[] = {
    {"hits, here hits",             hit, hit, true},
    {"misses, here hits",           miss, hit, false},
    {"misses, here 10 % misses",    miss, some, false},
    {"misses, here misses",         miss, miss, false},
    {"10 % misses, both",           some, some, false},
    {"1/8 fences, both",            fences, fences, false},
    {"1/8 I/O reads, both",         devices, devices, false},
    {"pushes, here hits",           push(false, LINK, 1), hit, true},
    {"pushes, here 1/8 pushes",     push(false, LINK, 1), push(false, XBAR, 8), true},
    {"hits, here 1/8 fills",        hit, push(true, XBAR, 8), true},
    {"hits, here fills",            hit, push(true, XBAR, 1), true},
    {"fills, here hits",            push(true, LINK, 1), hit, true},
    {"1/8 fills, here 1/8 pushes",  push(true, LINK, 8), push(false, XBAR, 8), true},
    {"1/8 fills, here 1/8 fills",   push(true, LINK, 8), push(true, XBAR, 8), false},
    {"fills, here 1/8 fills",       push(true, LINK, 1), push(true, XBAR, 8), false},
    {"fills, here fills",           push(true, LINK, 1), push(true, XBAR, 1), false},
  };
  std::printf("%-30s %8s %8s %8s %8s %8s %8s\n", "link asks for; answers here", "alone", "every 1", "every 2", "every 4", "every 16", "never");
  for (auto& r : runs) {
    std::printf("%-30s", r.name);
    double alone = 0;
    for (uint32_t every : {0u, 1u, 2u, 4u, 16u, 1u << 30}) {
      std::mt19937_64 rng(seed);
      Flow f(s);
      f.rate = 64;
      f.next = [&](uint32_t i, Want& w) {
        if (i == LINK && every == 0)
          return false;
        (i == LINK ? r.link : r.local)(w, rng);
        w.rqst = rng() % 8;
        return true;
      };
      for (uint32_t n = 0; n < 12000; ++n) {
        f.take[LINK] = n < 3000 || (every && f.now % every == every - 1);
        if (n == 6000)
          f.clear();
        f.run(1);
      }
      double got = f.answers[XBAR] / f.cycles();
      if (every == 0)
        alone = got;
      std::printf(" %8.3f", got);
      rep.where = std::string("slow link, ") + r.name;
      rep.check(!r.must || got >= 0.9 * alone, "the SMs of this partition get " + std::to_string(got) + " answers per cycle");
    }
    std::printf("\n");
  }
}

// One push of a fill value beside hits that use every cycle of its output, and
// one hit beside such pushes. The replies of an output take turns: the lone one
// waits behind one reply of each other place at most, and after the pushes
// behind those that were given a place before it.
template <typename Rep>
void run_turns(Slice& s, Rep& rep, uint64_t seed) {
  if (s.shape().parts < 2)
    return;
  const uint32_t turn = 40;          // no output has as many places for replies
  std::printf("%-46s %8s %8s\n", "one alone, worst of 300 beside others", "alone", "beside");
  for (bool fill : {true, false}) {
    uint64_t worst[2] = {};
    for (bool crowd : {false, true}) {
      std::mt19937_64 rng(seed);
      Flow f(s);
      uint64_t at = 0;               // every line once, then all are there
      auto set = [&](Want& w, bool push) {
        w.line = s.own_line(1000 + (at < 500 ? at++ : rng() % 500));
        w.rqst = rng() % 8;
        w.op = push ? RD_PUSH : RD;
        w.fill = push;
        w.out = XBAR;
      };
      bool warm = true;
      f.next = [&](uint32_t i, Want& w) {
        if (i != XBAR || !(crowd || warm))
          return false;
        set(w, !warm && !fill);
        return true;
      };
      f.run(4000);
      warm = false;
      f.run(500);
      for (uint32_t n = 0; n < 300; ++n) {
        Want w;
        set(w, fill);
        w.op = RD_PUSH;              // a read of the link would leave there
        f.lone(LINK, w);
        f.run(200 + rng() % 7);
        rep.where = fill ? "a push of a fill value beside hits" : "a push of a line beside those of a fill value";
        if (!rep.check(f.answered, "no answer after 200 cycles"))
          break;
        worst[crowd] = std::max(worst[crowd], f.took);
      }
    }
    std::printf("%-46s %8llu %8llu\n", rep.where.c_str(), (unsigned long long)worst[0], (unsigned long long)worst[1]);
    rep.check(worst[1] <= worst[0] + turn, "it waits " + std::to_string(worst[1]) + " cycles, alone " + std::to_string(worst[0]));
  }
}

// 500 lines are there, 40 of them with one dirty sector. A flush has to write
// 40 sectors and to read no other from the data banks: one that reads every
// line would read 2000.
template <typename Rep>
void run_flush_cost(Slice& s, Rep& rep, uint64_t seed) {
  rep.where = "sectors of a flush";
  Flow f(s);
  uint32_t at = 0;
  f.next = [&](uint32_t i, Want& w) {
    if (i != XBAR || at == 541 || (at == 540 && f.now < 20000))
      return false;
    uint32_t n = at++;
    w.line = s.own_line(5000 + (n < 500 ? n : (n - 500) * 11) + (seed << 20));
    if (n >= 500) {
      w.op = n < 540 ? WR : FLUSH;
      w.smask = n < 540 ? 1u << (n % 4) : 0;
    }
    return true;
  };
  f.run(19000);
  auto reads = [&] {
    uint64_t n = 0;
    Perf p = s.perf();
    for (auto& b : p.data)
      n += b.reads;
    return n;
  };
  uint64_t before = reads();
  bool counts = before != 0;           // the lockstep of both models compares its counters itself
  f.clear();
  f.run(6000);
  rep.check(f.answers[XBAR] == 1, "the flush has no answer");
  rep.check(f.mem_bytes == 40 * SECTOR_SIZE, "a flush moved " + std::to_string(f.mem_bytes) + " bytes, not 1280");
  if (counts)
    rep.check(reads() - before == 40, "a flush read " + std::to_string(reads() - before) + " sectors, not 40");
  std::printf("flush of 40 dirty sectors in 500 lines: %llu bytes to memory, %llu sectors read\n",
              (unsigned long long)f.mem_bytes, (unsigned long long)(reads() - before));
}

// The brief's rates and a mix that nobody promised.
template <typename Rep>
// `beside`: only the reads of one input beside the stores of the other, the
// load that needs the most reply places.
void run_loads(Slice& s, Rep& rep, uint64_t seed, uint64_t window, bool beside = false) {
  struct Load { const char* name; double rate; std::function<void(uint32_t, Want&, std::mt19937_64&)> set; double reads, stores, atomics, fill; uint32_t inputs; };
  // Independent random lines: the multiples of a constant leave a quarter of the
  // sets empty when these are plain address bits.
  auto anew = [&](std::mt19937_64& r) { return s.own_line(IO_LINES + (r() >> (64 - ADDR_WIDTH + 1)) / s.slices()); };
  std::vector<uint64_t> pool(1500), big(16384);
  std::mt19937_64 rng(seed);
  for (auto& l : pool) l = anew(rng);
  for (auto& l : big) l = anew(rng);
  auto hot = [&](auto& r) { return pool[r() % pool.size()]; };
  auto mixed = [&](double again) {
    return [&, again](uint32_t, Want& w, std::mt19937_64& r) {
      uint32_t k = r() % 10;
      w.line = big[(r() % 1000 < again * 1000) ? r() % 1024 : r() % big.size()];
      if (k < 5) {
        w.op = RD;
      } else {
        w.op = k < 8 ? WR : AT;
        w.smask = 1u << (r() % 4);
        w.partial = k < 8;
      }
    };
  };
  std::vector<Load> loads = {
    {"read hits", 25.6, [&](uint32_t, Want& w, auto& r) { w.line = hot(r); }, 0.99, 0, 0, 0, 1},
    {"reads, stores, 0.2 fills", 64, [&](uint32_t i, Want& w, auto& r) {
       if (i == XBAR) { w.line = r() % 5 ? hot(r) : anew(r); }
       else { w.op = WR; w.line = hot(r); w.smask = 1u << (r() % 4); }
     }, 0.95, 0.95, 0, 25.6 * 0.9, 2},
    {"both on both inputs", 64, [&](uint32_t, Want& w, auto& r) {
       if (r() % 2) { w.line = r() % 5 ? hot(r) : anew(r); }
       else { w.op = WR; w.line = hot(r); w.smask = 1u << (r() % 4); }
     }, 0.95, 0.95, 0, 0, 2},
    {"atomics", 25.6, [&](uint32_t, Want& w, auto& r) { w.op = AT_RET; w.line = hot(r); w.smask = 1u << (r() % 4); }, 0, 0, 0.95, 0, 1},
    {"float atomics, lines", 25.6, [&](uint32_t, Want& w, auto& r) { w.op = AT; w.line = hot(r); w.aop = A_FADD; w.ekind = ELEM_FLOAT; }, 0, 0, 0.95, 0, 1},
    {"misses", 25.6, [&](uint32_t, Want& w, auto& r) { w.line = anew(r); }, 0, 0, 0, 25.6 * 0.99, 2},
    {"mix, 60 % hits, DRAM", 25.6, mixed(0.5), 0, 0, 0, 0, 2},
    {"mix, 60 % hits, fast memory", 128, mixed(0.5), 0, 0, 0, 0, 2},
    {"mix, all hits", 128, mixed(1.0), 0, 0, 0, 0, 2},
  };
  std::printf("%-30s %6s %6s %6s %6s %7s %7s  sectors at the banks per cycle, waits for entry, record, line, way\n", "own loads, per cycle", "reads", "stores",
              "atomic", "flits", "fill B", "mem B");
  for (auto& l : loads) {
    if ((s.shape().parts < 2 && l.inputs == 2) || beside != (std::string(l.name) == "reads, stores, 0.2 fills"))
      continue;
    Flow f(s);
    std::mt19937_64 r(seed);
    f.rate = l.rate;
    f.latency = 327;
    f.next = [&](uint32_t i, Want& w) {
      if (i >= l.inputs)
        return false;
      l.set(i, w, r);
      w.rqst = r() % 8;
      return true;
    };
    f.run(20000);
    f.clear();
    Perf before = s.perf();
    f.run(window);
    Perf after = s.perf();
    double n = f.cycles(), banks = 0;
    for (uint32_t b = 0; b < 2 * MAX_LANES; ++b)
      banks += after.data[b].reads + after.data[b].writes - before.data[b].reads - before.data[b].writes;
    double at_ret = std::string(l.name) == "atomics" ? 0 : f.reads / n;
    std::printf("%-30s %6.3f %6.3f %6.3f %6.3f %7.2f %7.2f  %5.2f", l.name, at_ret, f.stores / n, f.atomics / n,
                (f.flits[0] + f.flits[1]) / n, f.fill_bytes / n, f.mem_bytes / n, banks / n);
    for (uint32_t i = 0; i < WAITS; ++i)
      std::printf(" %.3f", (after.wait[i] - before.wait[i]) / n);
    std::printf("  hits %.3f\n", double(after.hits - before.hits) / std::max<uint64_t>(1, after.hits + after.misses - before.hits - before.misses));
    rep.where = std::string("own load: ") + l.name;
    rep.check(at_ret >= l.reads && f.stores / n >= l.stores && f.atomics / n >= l.atomics && f.fill_bytes / n >= l.fill, "below its rate");
  }
}

///////////////////////////////////////////////////////////////////////////////

inline std::vector<Setup> setups(uint32_t ways) {
  std::vector<Setup> v;
  auto add = [&](const char* name, std::function<void(Setup&)> f) {
    Setup c;
    c.name = name;
    f(c);
    v.push_back(c);
  };
  add("one set, more lines than ways", [&](Setup& c) { c.sets = 1; c.lines = ways + 3; });
  add("two sets, slow memory", [&](Setup& c) { c.sets = 2; c.lines = 2 * ways + 6; c.mem_latency = 400; c.mem_jitter = 400; });
  add("one line", [](Setup& c) { c.sets = 1; c.lines = 1; c.packets = 1500; });
  add("one line, evicted all the time", [&](Setup& c) { c.sets = 1; c.lines = ways + 1; c.same = 0.7; c.mem_latency = 10; c.mem_jitter = 10; });
  add("same line at both inputs", [&](Setup& c) { c.sets = 1; c.lines = 2 * ways; c.same = 0.9; c.mem_latency = 100; });
  add("atomics", [&](Setup& c) { c.at = 80; c.rd = 8; c.wr = 8; c.sets = 1; c.lines = 3; });
  add("atomics while lines leave", [&](Setup& c) { c.at = 60; c.rd = 5; c.wr = 5; c.sets = 1; c.lines = ways + 2; c.mem_latency = 20; });
  add("stores into fills", [&](Setup& c) { c.wr = 70; c.rd = 20; c.at = 3; c.sets = 1; c.lines = ways + 4; c.full = 0.5; c.mem_latency = 200; });
  add("flushes", [&](Setup& c) { c.flush = 6; c.packets = 1500; c.lines = 2 * ways; });
  add("fences and I/O", [&](Setup& c) { c.fence = 25; c.io = 25; c.packets = 2000; });
  add("memory with one open read", [&](Setup& c) { c.mem_reads = 1; c.lines = 2 * ways + 4; c.packets = 1500; });
  add("memory takes one in 37 cycles", [&](Setup& c) { c.mem_every = 37; c.lines = 2 * ways + 4; c.packets = 1500; });
  add("replies of the link stop", [](Setup& c) { c.block[1] = 700; c.fwd_stall = 0.7; });
  add("replies of the crossbars stop", [](Setup& c) { c.block[0] = 700; c.lrsp = 0.3; });
  add("everything stalls", [&](Setup& c) {
    c.idle[0] = c.idle[1] = 0.3; c.stall[0] = c.stall[1] = 0.6; c.fwd_stall = 0.8; c.mem_stall = 0.7; c.lrsp = 0.3; c.lines = 20; c.sets = 3; });
  add("many lines, hash over all sets", [](Setup& c) { c.sets = 0; c.lines = 600; c.mem_latency = 300; c.mem_jitter = 300; c.packets = 6000; });
  add("pushes of fill values, the link stops", [](Setup& c) { c.blank = 60; c.push = 20; c.block[1] = 700; c.lrsp = 0.3; });
  add("pushes of fill values, both stop", [](Setup& c) { c.blank = 60; c.fence = 10; c.flush = 2; c.block[0] = 300; c.block[1] = 1100; c.lrsp = 0.3; c.fwd_stall = 0.8; c.packets = 2000; });
  add("one side alone", [&](Setup& c) { c.idle[1] = 0.98; c.packets = 1500; c.lines = ways + 4; c.sets = 1; });
  add("reservations", [](Setup& c) { c.lrsc = 60; c.rd = 5; c.wr = 2; c.at = 2; c.flush = 0; c.fence = 1; c.sets = 1; c.lines = 2; });
  return v;
}

// `only`: one setup, else all of them.
template <typename Rep>
void run(Slice& s, Rep& rep, uint64_t seed, double scale, int only = -1) {
  Verdict v;
  uint64_t gap = 0;
  auto all = setups(s.ways());
  for (uint32_t i = 0; i < all.size(); ++i) {
    if (only >= 0 && uint32_t(only) != i)
      continue;
    all[i].packets = std::max(300.0, all[i].packets * scale);
    gap = std::max(gap, Run(s, v, all[i], seed * 1000 + i).go().gap);
  }
  rep.where = "seen from outside";
  rep.check(v.errors == 0, std::to_string(v.errors) + " errors");
  std::printf("seen from outside: %llu checks, %u errors, at most %llu cycles without a move\n", (unsigned long long)v.checks, v.errors,
              (unsigned long long)gap);
}

///////////////////////////////////////////////////////////////////////////////
// Does Run tell a slice that has stopped from one that is slow?

// The slice in front of it stops in a cycle: whole, or by losing one reply.
// Replies of other partitions still pass.
class Broken : public Slice {
public:
  enum How { STOPS, LOSES_A_REPLY };
  struct Endless {};

  Broken(Slice& s, How how, uint64_t from) : s_(s), how_(how), from_(from) {}

  Shape    shape() const override { return s_.shape(); }
  Node     self() const override { return s_.self(); }
  uint32_t mem_bytes() const override { return s_.mem_bytes(); }
  uint32_t fetch_bytes() const override { return s_.fetch_bytes(); }
  uint32_t set_of(uint64_t line) const override { return s_.set_of(line); }
  uint32_t sets() const override { return s_.sets(); }
  uint32_t ways() const override { return s_.ways(); }
  Perf     perf() const override { return s_.perf(); }
  void     reset() override { s_.reset(); now_ = 0; lost_ = false; }

  Out eval(const In& in) override {
    if (how_ == STOPS && now_ >= from_) {
      Out out;
      out.lrsp_ready = in.rsp_ready[XBAR];
      out.rsp_valid[XBAR] = in.lrsp_valid;
      out.rsp[XBAR] = in.lrsp;
      return out;
    }
    Out out = s_.eval(in);
    if (how_ == LOSES_A_REPLY && now_ >= from_ && !lost_ && out.rsp_valid[XBAR] && in.rsp_ready[XBAR] && out.rsp[XBAR].trace != uint64_t(1) << 40) {
      out.rsp_valid[XBAR] = false;
      lost_ = true;
    }
    return out;
  }

  void tick() override {
    if (how_ != STOPS || now_ < from_)
      s_.tick();
    if (++now_ > from_ + 5 * jam(s_))
      throw Endless();
  }

private:
  Slice&   s_;
  How      how_;
  uint64_t from_, now_ = 0;
  bool     lost_ = false;
};

template <typename Rep>
void run_movement(Slice& s, Rep& rep, uint64_t seed) {
  Setup c;
  c.packets = 600;
  c.lrsp = 0.3;
  for (auto how : {Broken::STOPS, Broken::LOSES_A_REPLY}) {
    std::string name = how == Broken::STOPS ? "a slice that stops" : "a slice that loses a reply";
    c.name = name + " (errors wanted)";
    Broken b(s, how, 500);
    Verdict v;
    bool ended = true;
    uint64_t cycles = 0;
    try {
      cycles = Run(b, v, c, seed).go().cycles;
    } catch (const Broken::Endless&) {
      ended = false;
    }
    rep.where = name;
    rep.check(ended && v.errors != 0, ended ? "not seen" : "the run does not end");
    std::printf("%s: %u errors after %llu cycles\n", name.c_str(), v.errors, (unsigned long long)cycles);
  }
  // Slow and healthy: a memory whose answers take up to 36000 cycles (both ways
  // half the latency and the jitter), less than jam(), and one that takes a
  // request now and then.
  Setup slow[2];
  slow[0].name = "a very slow memory";
  slow[0].mem_latency = 24000;
  slow[0].mem_jitter = 6000;
  slow[1].name = "a memory that rarely takes a request";
  slow[1].mem_every = 9000;
  for (auto& w : slow) {
    w.packets = 60;
    w.lrsp = 0.3;
    Verdict v;
    auto o = Run(s, v, w, seed).go();
    rep.where = w.name;
    rep.check(v.errors == 0, std::to_string(v.errors) + " errors in a healthy run");
    rep.check(o.gap > 5000, "not slow");
    std::printf("%s: %u errors, %llu cycles, at most %llu without a move\n", w.name.c_str(), v.errors, (unsigned long long)o.cycles,
                (unsigned long long)o.gap);
  }
}

} // namespace l2_blackbox
