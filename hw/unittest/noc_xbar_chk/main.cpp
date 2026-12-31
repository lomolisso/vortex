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

// Black-box check of a partition's switches and lanes. It knows the ports and
// nothing of the inside, and shares no code with sw/common/xbar_ref.h: every flit
// is compared whole with what was sent, packets of one source to one destination
// must arrive once and in order, and rates are flits counted at the ports.
// Limits are the package's targets or follow from arithmetic noted beside them.

#include "vl_simulator.h"
#include "VVX_noc_xbar_chk_top.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <vector>

static const uint32_t NC = CK_GPCS * CK_CPCS, SPC = CK_TPCS * CK_SMS, NS = NC * SPC;
static const uint32_t MP = CK_MPS, SPM = CK_SLICES, NL = MP * SPM, K = CK_LANES;
static const double LINK = double(CK_MUL) / (CK_SER * CK_DIV);      // a lane's flits per core cycle
static const double PORT = std::min(1.0, LINK);                     // what one pair can reach

// Where SM s of the partition sits: SMs are numbered GPC by GPC, in a GPC TPC by
// TPC, and TPC n of a GPC is in its CPC n mod CPCS.
struct Seat { uint32_t cpc, in; };
static Seat seat(uint32_t s) {
  uint32_t gpc = s / (CK_CPCS * SPC), tpc = s % (CK_CPCS * SPC) / CK_SMS;
  return {gpc * CK_CPCS + tpc % CK_CPCS, tpc / CK_CPCS * CK_SMS + s % CK_SMS};
}
// The lane of a pair: (SM + slice) mod lanes, over the lanes of its CPC and MP.
static uint32_t lane(uint32_t s, uint32_t d) {
  Seat a = seat(s);
  return (a.cpc * MP + d / SPM) * K + (a.in * (K > SPC ? K / SPC : 1) + d) % K;
}
static uint32_t back_lane(uint32_t d, uint32_t s) {
  Seat a = seat(s);
  return (a.cpc * MP + d / SPM) * K + (d % SPM * (K > SPM ? K / SPM : 1) + a.in) % K;
}

static uint64_t checks = 0;
static uint32_t errors = 0;
static void check(bool ok, const char* what, uint64_t a = 0, uint64_t b = 0) {
  ++checks;
  if (!ok && ++errors <= 25)
    std::printf("  FAILED %s (%lu, %lu)\n", what, a, b);
}

struct Flit {
  uint32_t w[4];
  bool head, tail;
};
static uint32_t mix(uint32_t a, uint32_t b, uint32_t c) {
  uint64_t h = (uint64_t(a) << 32 | b) * 0x9e3779b97f4a7c15ull ^ (uint64_t(c) * 0xd6e8feb86659fd93ull);
  h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 32;
  return uint32_t(h);
}
static Flit flit_of(uint32_t src, uint32_t dst, uint32_t id, uint32_t idx, uint32_t len) {
  Flit f;
  f.w[0] = src | (dst << 8) | (idx << 16) | (len << 20);
  f.w[1] = id;
  f.w[2] = mix(f.w[0], id, 1);
  f.w[3] = mix(f.w[0], id, 2);
  f.head = (idx == 0);
  f.tail = (idx + 1 == len);
  return f;
}

// One direction seen from outside.
struct Side {
  uint32_t nsrc, ndst;
  struct Pkt { uint32_t id, len; uint64_t born; };
  struct Src { std::deque<std::pair<uint32_t, Pkt>> q; uint32_t idx = 0; bool valid = false; uint64_t flits = 0; };
  struct Dst { bool open = false; uint32_t src = 0, idx = 0; uint64_t flits = 0, pkts = 0; uint64_t last = 0; };
  std::vector<Src> src;
  std::vector<Dst> dst;
  std::vector<std::deque<Pkt>> flying;     // src * ndst + dst, in the order sent
  std::vector<uint64_t> got;               // packets of a pair
  std::vector<uint64_t> in, gone;          // flits of a pair, in and out
  std::vector<uint8_t> gate, ready;        // may offer; takes
  std::vector<uint64_t> worst;             // longest port-to-port time of a source's packets
  std::function<void(uint32_t s, uint32_t d, uint32_t id, uint64_t took)> arrived;
  uint32_t next_id = 1;
  uint64_t inside = 0;

  Side(uint32_t s, uint32_t d) : nsrc(s), ndst(d) { this->clear(); }
  void clear() {
    src.assign(nsrc, Src()); dst.assign(ndst, Dst());
    flying.assign(nsrc * ndst, {}); got.assign(nsrc * ndst, 0);
    in.assign(nsrc * ndst, 0); gone.assign(nsrc * ndst, 0);
    gate.assign(nsrc, 1); ready.assign(ndst, 1); worst.assign(nsrc, 0);
    arrived = nullptr; inside = 0;
  }
  void send(uint32_t s, uint32_t d, uint32_t len) { src[s].q.push_back({d, {next_id++, len, 0}}); }

  void taken(uint32_t s, uint64_t now) {
    auto& x = src[s];
    auto& p = x.q.front();
    if (x.idx == 0) {
      p.second.born = now;
      flying[s * ndst + p.first].push_back(p.second);
      ++inside;
    }
    ++x.flits; ++in[s * ndst + p.first];
    x.valid = false;
    if (++x.idx == p.second.len) { x.idx = 0; x.q.pop_front(); }
  }
  void out(uint32_t d, const Flit& f, uint64_t now) {
    auto& x = dst[d];
    uint32_t s = f.w[0] & 0xff;
    check(s < nsrc, "flit from an unknown source", d, s);
    if (s >= nsrc) return;
    if (!x.open) { x.src = s; x.idx = 0; }
    check(s == x.src, "packets mixed at a port", d, s);
    auto& q = flying[s * ndst + d];
    check(!q.empty(), "flit nobody sent, or sent once and here twice, or at the wrong port", d, s);
    if (q.empty()) return;
    Pkt p = q.front();
    Flit want = flit_of(s, d, p.id, x.idx, p.len);
    check(std::memcmp(want.w, f.w, 16) == 0 && want.head == f.head && want.tail == f.tail, "lost, reordered or damaged flit", d, s);
    ++x.flits; ++x.idx; ++gone[s * ndst + d];
    x.open = !f.tail;
    x.last = now;
    if (f.tail) {
      q.pop_front(); ++x.pkts; ++got[s * ndst + d]; --inside;
      worst[s] = std::max(worst[s], now - p.born);
      if (arrived) arrived(s, d, p.id, now - p.born);
    }
  }
  uint64_t oldest(uint64_t now) const {      // age of the oldest packet still inside
    uint64_t a = 0;
    for (auto& q : flying) if (!q.empty()) a = std::max(a, now - q.front().born);
    return a;
  }
  bool empty() const {
    if (inside) return false;
    for (auto& s : src) if (!s.q.empty()) return false;
    return true;
  }
};

class Bench {
public:
  Side req{NS, NL}, rsp{NL, NS};
  uint64_t now = 0;
  uint32_t reset_cycles = 1;
  std::function<void(const uint32_t*)> probe;   // the request lanes, every cycle
  uint64_t silent = 0;                     // cycles with a packet inside and `busy` low

  void reset() {
    req.clear(); rsp.clear();
    sim_->qi_valid = 0; sim_->pi_valid = 0; sim_->qo_ready = 0; sim_->po_ready = 0;
    // Often in the middle of traffic; one cycle must be enough.
    sim_->reset = 1;
    ticks_ = sim_.step(ticks_, 2 * reset_cycles);
    sim_->reset = 0;
    now = 0;
    for (uint32_t s = 0; s < NS; ++s) sm_port[s] = seat(s).cpc * SPC + seat(s).in;
    for (uint32_t d = 0; d < NL; ++d) slice_port[d] = d;
  }
  void step() {
    auto* t = sim_.operator->();
    uint64_t v, h, l;
    offer(req, sm_port, t->qi_data, v, h, l); t->qi_valid = v; t->qi_head = h; t->qi_tail = l;
    offer(rsp, slice_port, t->pi_data, v, h, l); t->pi_valid = v; t->pi_head = h; t->pi_tail = l;
    t->qo_ready = pack(req.ready, slice_port); t->po_ready = pack(rsp.ready, sm_port);
    t->eval();
    if ((req.inside || rsp.inside) && !t->busy) ++silent;
    collect(req, sm_port, slice_port, t->qi_valid, t->qi_ready, t->qo_valid, t->qo_head, t->qo_tail, t->qo_data);
    collect(rsp, slice_port, sm_port, t->pi_valid, t->pi_ready, t->po_valid, t->po_head, t->po_tail, t->po_data);
    if (probe) probe(reinterpret_cast<const uint32_t*>(&t->lane_seen));
    ticks_ = sim_.step(ticks_, 2);
    ++now;
  }
  void steps(uint64_t n) { while (n--) this->step(); }
  // Everything open, until nothing is left; then long enough for a late second copy.
  void drain(const char* what) {
    for (auto* s : {&req, &rsp}) {
      std::fill(s->gate.begin(), s->gate.end(), 1);
      std::fill(s->ready.begin(), s->ready.end(), 1);
    }
    uint64_t end = now + 300000;
    while (now < end && !(req.empty() && rsp.empty()) && errors < 25) this->step();
    check(req.empty() && rsp.empty(), what, req.inside, rsp.inside);
    this->steps(200);
    check(!sim_->busy, "busy although nothing is inside");
  }

private:
  static uint64_t pack(const std::vector<uint8_t>& v, const uint32_t* port) {
    uint64_t b = 0;
    for (size_t i = 0; i < v.size(); ++i) b |= uint64_t(v[i] & 1) << port[i];
    return b;
  }
  template <typename D> static void offer(Side& s, const uint32_t* port, D& data, uint64_t& v, uint64_t& h, uint64_t& l) {
    v = h = l = 0;
    for (uint32_t i = 0; i < s.nsrc; ++i) {
      auto& x = s.src[i];
      if (!x.valid && !x.q.empty() && s.gate[i]) x.valid = true;    // once offered it stays
      if (!x.valid) continue;
      auto& p = x.q.front();
      Flit f = flit_of(i, p.first, p.second.id, x.idx, p.second.len);
      for (int k = 0; k < 4; ++k) data[port[i] * 4 + k] = f.w[k];
      v |= 1ull << port[i]; h |= uint64_t(f.head) << port[i]; l |= uint64_t(f.tail) << port[i];
    }
  }
  template <typename D> void collect(Side& s, const uint32_t* in, const uint32_t* out, uint64_t iv, uint64_t ir, uint64_t ov, uint64_t oh, uint64_t ot, const D& data) {
    check((ir & ~iv) == 0, "input taken that was not offered");
    for (uint32_t d = 0; d < s.ndst; ++d) {
      if (!((ov >> out[d]) & 1) || !s.ready[d]) continue;
      Flit f;
      for (int k = 0; k < 4; ++k) f.w[k] = data[out[d] * 4 + k];
      f.head = (oh >> out[d]) & 1; f.tail = (ot >> out[d]) & 1;
      s.out(d, f, now);
    }
    for (uint32_t i = 0; i < s.nsrc; ++i)
      if ((ir >> in[i]) & 1) s.taken(i, now);
  }
  vl_simulator<VVX_noc_xbar_chk_top> sim_;
  uint64_t ticks_ = 0;
  uint32_t sm_port[64], slice_port[64];
};

static Bench* B;
static std::mt19937 rng;

static uint32_t used(const std::function<uint32_t(uint32_t)>& f, uint32_t n) {
  std::set<uint32_t> s;
  for (uint32_t i = 0; i < n; ++i) s.insert(f(i));
  return s.size();
}

// Flits the net takes when no destination takes any: every credit on the way once.
// One lost credit makes the number smaller, one too many larger. By the note a
// source has its store at the first switch, a lane its store at the second one,
// and a destination a few flits (at most 16) in the receiver before it.
// Of a request lane's store the slices do not take all: a packet starts only while
// its slice holds fewer places than are free, counted for 5 flits (held + 8 < free).
// (With CK_SQ=0 there is no such rule and the store fills.) So n slices on a lane of
// D places stop at n (D - 8) / (n + 1) together or later. Each
// passes that by at most 6: the rule is two cycles late, and 4 flits follow a head (and
// by one more where the division leaves a rest).
static uint32_t room(Side& s, uint32_t shift, uint32_t len) {
  const bool rq = (&s == &B->req);
  auto to = [&](uint32_t i) { return (i + shift) % s.ndst; };
  std::fill(s.ready.begin(), s.ready.end(), 0);
  uint64_t f0 = 0, f1 = 0;
  for (uint32_t i = 0; i < s.nsrc; ++i) {
    f0 += s.src[i].flits;
    for (uint32_t k = 0; k < 600 / len; ++k) s.send(i, to(i), len);
  }
  B->steps(1500 / PORT);
  for (uint32_t i = 0; i < s.nsrc; ++i) f1 += s.src[i].flits;
  uint32_t lanes = used([&](uint32_t i) { return rq ? lane(i, to(i)) : back_lane(i, to(i)); }, s.nsrc);
  uint32_t base = s.nsrc * (rq ? CK_CPC_DEPTH : CK_RPL_DEPTH), top = base;
  if (rq && CK_SQ) {
    std::map<uint32_t, std::set<uint32_t>> on;
    for (uint32_t i = 0; i < s.nsrc; ++i) on[lane(i, to(i))].insert(to(i));
    for (auto& l : on) {
      const uint32_t n = l.second.size(), low = n * (CK_MP_DEPTH - 8) / (n + 1);
      base += low;
      top  += std::min<uint32_t>(CK_MP_DEPTH, low + (n == 1 ? 6 : 7 * n));
    }
  } else {
    base += lanes * (rq ? CK_MP_DEPTH : CK_EGR_DEPTH);
    top  = base;
  }
  uint32_t got = f1 - f0;
  check(got > base && got <= top + 16 * used(to, s.nsrc) + s.nsrc, "a stopped net does not take what its stores hold", got, base);
  return got;
}
static uint32_t room_number(uint32_t n) {
  switch (n % 4) {
  case 0:  return room(B->req, n % NL, 1);
  case 1:  return room(B->rsp, n % NS, 1);
  case 2:  return room(B->req, (7 * n) % NL, 5);
  default: return room(B->rsp, (5 * n) % NS, 1);
  }
}

// Every SM to every slice and back, one packet in an empty net: the right port
// (Side::out checks it), and the same time for every pair.
static uint64_t delay_req = 0, delay_rsp = 0;
static void pairs() {
  for (auto* s : {&B->req, &B->rsp}) {
    uint64_t lo = ~0ull, hi = 0;
    B->reset();
    for (uint32_t i = 0; i < s->nsrc; ++i) for (uint32_t d = 0; d < s->ndst; ++d) {
      uint64_t took = 0;
      s->arrived = [&](uint32_t, uint32_t, uint32_t, uint64_t t) { took = t; };
      s->send(i, d, 1);
      for (uint32_t t = 0; t < 400 && !took; ++t) B->step();
      check(took != 0, "a packet alone does not arrive", i, d);
      B->steps(2 * CK_DIV);
      lo = std::min(lo, took); hi = std::max(hi, took);
      if (errors > 20) return;
    }
    (s == &B->req ? delay_req : delay_rsp) = hi;
    std::printf("  %s, each pair alone: %lu to %lu cycles from port to port\n", s == &B->req ? "requests" : "replies ", lo, hi);
    check(hi - lo < CK_DIV, "pairs differ in their time through an empty net", lo, hi);
    B->drain("pairs");
  }
}

static void random_traffic(uint64_t t) {
  uint32_t mode = (t / 700) % 5;
  uint32_t give = (const uint32_t[]){100, 100, 40, 90, 100}[mode], take = (const uint32_t[]){100, 40, 100, 90, 10}[mode];
  for (auto* s : {&B->req, &B->rsp}) {
    for (uint32_t i = 0; i < s->nsrc; ++i) {
      s->gate[i] = rng() % 100 < give;
      if (s->src[i].q.size() < 4) {
        // stretches of random, of one hot port, and of 1 and 5 flits by turns
        uint32_t d = (t / 3000) % 3 == 1 ? ((rng() % 3) ? 2 % s->ndst : rng() % s->ndst) : rng() % s->ndst;
        uint32_t len = (s == &B->rsp) ? 1 : (t / 1500) % 2 ? ((rng() % 2) ? 5 : 1) : 1 + rng() % 5;
        if (s == &B->req && rng() % 200 == 0) for (uint32_t k = 0; k < NL; ++k) s->send(i, k, 1);   // a fence
        s->send(i, d, len);
      }
    }
    for (uint32_t d = 0; d < s->ndst; ++d) s->ready[d] = rng() % 100 < take;
  }
  B->step();
}

// Random lengths and stalls on both nets at once, open loop.
static void stress(uint64_t cycles) {
  B->reset();
  std::vector<uint32_t> fresh, after;
  for (uint32_t n = 0; n < 8; ++n) { fresh.push_back(room_number(n)); B->drain("does not drain after a full stop"); }
  B->silent = 0;
  for (uint64_t t = 0; t < cycles && errors <= 20; ++t) random_traffic(t);
  uint64_t sent = 0, seen = 0;
  B->drain("stress: does not drain");
  uint64_t silent = B->silent;
  for (auto* s : {&B->req, &B->rsp}) {
    for (auto& x : s->src) sent += x.flits;
    for (auto& x : s->dst) seen += x.flits;
  }
  check(sent == seen, "stress: flits out are not flits in", sent, seen);
  for (uint32_t n = 0; n < 8; ++n) { after.push_back(room_number(n)); B->drain("does not drain after a full stop"); }
  bool same = fresh == after;
  check(same, "credits lost or doubled: a stopped net takes another number of flits than after reset");
  std::printf("  %-34s %lu flits; a stopped net takes %u requests, %u replies, %s after the run; %lu cycles with a packet inside and busy low\n",
              "random lengths and stalls", sent, fresh[0], fresh[1], same ? "the same" : "NOT the same", silent);
  check(silent == 0, "busy is low with a packet inside", silent);
}

// One cycle of reset in the middle of traffic: nothing of before comes out, and
// every credit is there again.
static void resets(uint32_t trials) {
  std::vector<uint32_t> fresh;
  for (uint32_t n = 0; n < 8; ++n) { B->reset(); fresh.push_back(room_number(n)); B->drain("reset: does not drain"); }
  uint64_t cut = 0; uint32_t bad = 0;
  for (uint32_t k = 0; k < trials && errors <= 20; ++k) {
    B->reset();
    uint64_t from = rng() % 9000;
    for (uint32_t t = 0, n = 1 + rng() % 400; t < n; ++t) random_traffic(from + t);
    cut += B->req.inside + B->rsp.inside;
    B->reset();
    bad += room_number(k) != fresh[k % 8];
    B->drain("reset: does not drain");
  }
  check(bad == 0, "credits missing or doubled after a reset in traffic", bad, trials);
  std::printf("  %-34s %u times, %lu packets inside each time; %u times another room than fresh\n", "one cycle of reset in traffic", trials, cut / trials, bad);
}

static double measure(Side& s, uint32_t d, uint64_t warm, uint64_t n, const std::function<void()>& feed) {
  for (uint64_t t = 0; t < warm; ++t) { feed(); B->step(); }
  uint64_t f = s.dst[d].flits;
  for (uint64_t t = 0; t < n; ++t) { feed(); B->step(); }
  return double(s.dst[d].flits - f) / n;
}

// One source to one destination, the rest silent: only the credit loops limit it.
static void alone() {
  for (uint32_t len : {1u, 5u, 0u}) {
    B->reset();
    double r = measure(B->req, NL - 1, 600, 2000, [&] { while (B->req.src[1].q.size() < 4) B->req.send(1, NL - 1, len ? len : (rng() % 2 ? 5 : 1)); });
    std::printf("  one SM, one slice, %s %.4f flits per cycle\n", len == 1 ? "1 flit  " : len == 5 ? "5 flits " : "1 and 5 ", r);
    check(r >= 0.99 * PORT, "one request stream alone is not at the port rate (1e-4)", r * 1e4, PORT * 1e4);
    B->drain("alone");
  }
  B->reset();
  double r = measure(B->rsp, NS - 1, 600, 2000, [&] { while (B->rsp.src[1].q.size() < 4) B->rsp.send(1, NS - 1, 1); });
  std::printf("  one slice, one SM, replies  %.4f flits per cycle\n", r);
  check(r >= 0.99 * PORT, "one reply stream alone is not at the port rate (1e-4)", r * 1e4, PORT * 1e4);
  B->drain("alone");
}

// Closed loop: 256 lines in flight per SM, ideal slices, round trip 200. A read
// is 1 flit and its line 1 flit back; a whole-line store 4 flits, 1 back.
struct Loop {
  std::vector<uint32_t> open;                       // lines in flight
  std::vector<uint64_t> lines;                      // done, per SM
  std::vector<uint32_t> to;                         // lines out to a slice
  std::multimap<uint64_t, std::pair<uint32_t, uint32_t>> due;
  std::vector<char> stopped;                        // slices that take nothing
  int stopped_sm = -1;
  uint32_t len;
  std::function<uint32_t(uint32_t)> dst;

  Loop(uint32_t l, std::function<uint32_t(uint32_t)> d) : open(NS), lines(NS), to(NL), stopped(NL), len(l), dst(d) {
    B->reset();
    uint64_t rest = 200 - delay_req - delay_rsp;
    const uint32_t salt = rng();
    B->req.arrived = [this, rest, salt](uint32_t s, uint32_t d, uint32_t, uint64_t) { due.insert({B->now + rest - 32 + mix(s << 8 | d, B->req.got[s * NL + d], salt) % 65, {d, s}}); };
    B->rsp.arrived = [this](uint32_t d, uint32_t s, uint32_t, uint64_t) { --open[s]; --to[d]; ++lines[s]; };
  }
  void step(bool more = true) {
    for (uint32_t i = 0; i < NS && more; ++i)
      if (open[i] < 256 && B->req.src[i].q.empty()) { uint32_t d = dst(i); B->req.send(i, d, len); ++open[i]; ++to[d]; }
    while (!due.empty() && due.begin()->first <= B->now) {
      auto p = due.begin()->second; due.erase(due.begin());
      B->rsp.send(p.first, p.second, 1);
    }
    for (uint32_t d = 0; d < NL; ++d) B->req.ready[d] = !stopped[d];
    for (uint32_t s = 0; s < NS; ++s) B->rsp.ready[s] = (int(s) != stopped_sm);
    B->step();
  }
  void run(uint64_t n) { while (n--) this->step(); }
  void end(const char* what) {
    stopped.assign(NL, 0);
    stopped_sm = -1;
    for (uint32_t t = 0; t < 200000; ++t) {
      bool busy = false;
      for (auto o : open) busy |= (o != 0);
      if (!busy) return;
      this->step(false);
    }
    check(false, what);
  }
};
struct Rate { double slow = 1e9, mean = 0, fast = 0; };       // lines per cycle of an SM
static Rate rates(Loop& l, uint64_t warm, uint64_t n) {
  Rate r;
  l.run(warm);
  auto a = l.lines;
  l.run(n);
  for (uint32_t i = 0; i < NS; ++i) {
    double x = double(l.lines[i] - a[i]) / n;
    r.slow = std::min(r.slow, x); r.fast = std::max(r.fast, x); r.mean += x / NS;
  }
  return r;
}

static void table() {
  // The rows of the note are for lanes at full rate, 3 stages, 16 x 16 and 64 x 64.
  const bool noted = (NS == NL && LINK == 1 && CK_ST == 3 && ((NS == 64 && K == 1) || (NS == 16 && K == 4)) && CK_MP_DEPTH == 64 && CK_CPC_DEPTH == 64);
  const bool big = NS == 64;
  {
    // Permutations: the SMs that meet on one lane share it, all others have the
    // full rate. What a lane carries follows from the lane rule alone.
    double worst = 9; uint32_t at = 0, most = 0;
    for (uint32_t k = 0; k < 2 * NS && NL >= NS; k += big ? 9 : 1) {
      auto to = [&](uint32_t s) { return k < NS ? (s + k) % NL : (NS - 1 - s + k) % NL; };
      std::map<uint32_t, uint32_t> there, back;
      for (uint32_t s = 0; s < NS; ++s) { ++there[lane(s, to(s))]; ++back[back_lane(to(s), s)]; }
      Loop l(1, to);
      l.run(900);
      auto a = l.lines;
      l.run(800);
      for (uint32_t s = 0; s < NS; ++s) {
        uint32_t n = std::max(there[lane(s, to(s))], back[back_lane(to(s), s)]);
        double part = double(l.lines[s] - a[s]) / 800 / std::min(1.0, LINK / n);
        most = std::max(most, n);
        if (part < worst) { worst = part; at = k; }
      }
      l.end("permutation does not drain");
    }
    if (NL >= NS) {
      std::printf("  %-34s %.4f of what its lane leaves it (up to %u SMs on one; number %u)\n", "permutations, slowest SM of all", worst, most, at);
      check(worst >= 0.95, "a permutation is below 0.95 of its lanes (1e-4)", worst * 1e4, at);
    }
  }
  struct Row { const char* name; uint32_t len; int line; double want, note16, note64; };
  const Row rows[] = {{"random reads", 1, 0, 0.85, 0.912, 0.909}, {"random whole-line stores", 4, 0, 0.90, 0.971, 0.965},
                      {"consecutive lines, reads", 1, 1, 0, 0.938, 0.937}, {"consecutive lines, stores", 4, 1, 0, 1.0, 1.0},
                      {"lines as VX_addr_map, reads", 1, 2, 0, 0, 0}, {"lines as VX_addr_map, stores", 4, 2, 0, 0, 0}};
  for (auto& w : rows) {
    std::vector<uint32_t> at(NS);
    for (auto& a : at) a = rng() % 4096;
    auto to = [&](uint32_t s) { if (!w.line) return uint32_t(rng() % NL); uint32_t n = at[s]++; if (w.line == 2) return n % NL; return n % MP * SPM + n / MP % SPM; };
    Loop l(w.len, to);
    Rate r = rates(l, 2500, 5000);
    double note = big ? w.note64 : w.note16;
    std::printf("  %-34s %.4f flits per SM and cycle, slowest SM %.4f", w.name, r.mean * w.len, r.slow * w.len);
    if (noted && note) std::printf(" (note %.3f)", note);
    std::printf("\n");
    if (noted) check(r.mean * w.len >= std::max(w.want, 0.98 * note), "below the rate of the note (1e-4)", r.mean * w.len * 1e4, note * 1e4);
    l.end("does not drain");
    if (w.line) continue;
    for (uint32_t stop : {1000u, 4000u}) {                    // one slice, then one SM, stands still
      Loop m(w.len, to);
      Rate before = rates(m, 2500, 3000);
      std::vector<uint64_t> a(NL), q(NL);
      auto count = [&](std::vector<uint64_t>& v) { for (uint32_t d = 0; d < NL; ++d) v[d] = B->req.dst[d].pkts; };
      count(a); m.stopped[1] = 1; m.run(stop); count(q);
      double same = 0, other = 0, held = double(m.to[1]) / (256 * NS), was = before.mean * NS / NL;
      for (uint32_t d = 0; d < NL; ++d) if (d != 1) (d < SPM ? same : other) += double(q[d] - a[d]) / stop;
      double all = (same + other) / (NL - 1);
      std::printf("    slice 1 stopped for %u: lines at the others %.4f, before %.4f; its MP's %.4f, other MPs' %.4f; it holds %.3f of the windows\n",
                  stop, all, was, same / (SPM - 1), MP > 1 ? other / (NL - SPM) : 0, held);
      if (noted && CK_SQ && stop == 1000) check(all >= 0.98 * was * (1 - held), "a stopped slice costs the others more than its share of the windows (1e-4)", all * 1e4, was * 1e4);
      m.end("stopped slice does not drain");

      Loop n(w.len, to);
      before = rates(n, 2500, 3000);
      auto x = n.lines;
      n.stopped_sm = 1; n.run(stop);
      double near = 0, far = 0;
      for (uint32_t s = 0; s < NS; ++s) if (s != 1) (seat(s).cpc == seat(1).cpc ? near : far) += double(n.lines[s] - x[s]) / stop;
      std::printf("    SM 1 takes nothing for %u: SMs of its CPC %.4f, other CPCs %.4f, before %.4f lines per cycle\n",
                  stop, near / (SPC - 1), far / std::max(1u, NS - SPC), before.mean);
      n.end("stopped SM does not drain");
    }
  }
  {
    Loop l(1, [&](uint32_t s) { return seat(s).cpc % MP * SPM + rng() % SPM; });
    Rate r = rates(l, 2500, 4000);
    std::printf("  %-34s %.4f (note %.3f)\n", "a CPC's SMs to one MP", r.mean, big ? 0.25 : 0.5);
    if (noted) check(r.mean >= (big ? 0.245 : 0.49), "a CPC's lanes to one MP are below the note (1e-4)", r.mean * 1e4);
    l.end("one MP does not drain");
  }
  for (uint32_t home : {0u, NL - 1}) {
    Loop l(1, [&](uint32_t) { return home; });
    l.run(3000);
    uint64_t f = B->req.dst[home].flits;
    Rate r = rates(l, 0, 200 * NS);
    double x = double(B->req.dst[home].flits - f) / (200 * NS);
    std::printf("  all SMs to slice %-17u slice %.4f, SMs %.4f to %.4f of their share\n", home, x, r.slow * NS, r.fast * NS);
    if (LINK >= 1) {
      check(x >= 0.99, "the one busy slice is not busy (1e-4)", x * 1e4);
      check(r.slow * NS >= 0.9 && r.fast * NS <= 1.1, "an SM is more than 10 % off its share (1e-4)", r.slow * NS * 1e4, r.fast * NS * 1e4);
    }
    l.end("all to one does not drain");
  }
}

// One slice, then a whole MP, takes nothing for a while in random closed-loop
// traffic, from many starts: what the others lose, and that all comes back.
static void halt(uint32_t trials) {
  auto any = [](uint32_t) { return uint32_t(rng() % NL); };
  for (uint32_t len : {1u, 4u}) {
    for (uint32_t many : {1u, SPM}) {
      for (uint32_t stop : {1000u, 4000u}) {
        if (many > 1 && MP == 1) continue;
        std::vector<double> kept;
        double held = 0, back = 0, late = 0;
        const uint32_t n = (many > 1 || stop > 1000) ? std::max(2u, trials / 4) : trials;
        for (uint32_t t = 0; t < n; ++t) {
          Loop l(len, any);
          const uint32_t first = (many > 1) ? rng() % MP * SPM : rng() % NL;
          double was = rates(l, 1500, 2000).mean;
          auto passed = [&]() { uint64_t p = 0; for (uint32_t d = 0; d < NL; ++d) if (d - first >= many) p += B->req.dst[d].pkts; return p; };
          uint64_t a = passed();
          for (uint32_t d = first; d < first + many; ++d) l.stopped[d] = 1;
          l.run(stop);
          double at = 0;
          for (uint32_t d = first; d < first + many; ++d) at += l.to[d];
          held += at / (256 * NS) / n;
          kept.push_back(double(passed() - a) / stop / (was * NS * (NL - many) / NL));
          l.stopped.assign(NL, 0);
          double after = rates(l, 1500, 2000).mean / was;
          back += after / n;
          // The slice that stood still has its backlog beside the full stream of
          // new traffic, so the way back is long; it is followed once.
          if (t == 0) late = rates(l, 20000, 3000).mean / was;
          l.end("traffic does not drain after a stop");
        }
        std::sort(kept.begin(), kept.end());
        double mean = 0;
        for (double k : kept) mean += k / n;
        std::printf("  %s, %u slice%s stopped %4u: the others keep %.3f (worst %.3f, median %.3f, best %.3f of %u), windows held %.3f; 1500 later %.3f, 25000 later %.3f\n",
                    len == 1 ? "reads " : "stores", many, many > 1 ? "s" : " ", stop, mean, kept[0], kept[n / 2], kept[n - 1], n, held, back, late);
        check(late >= 0.95, "the rate does not come back after a stop (1e-4)", late * 1e4);
      }
    }
  }
}

// The brief's row: a slice that takes nothing for 1,000 cycles costs the others at
// most what its share of the credits explains. Every start runs twice with the same
// lines per SM, without and with the stop. The credits are the lines in flight of
// the SMs; the flits of the slice in the stores of the CPCs and of its MP's lanes
// are shown beside them, with the reasons why flits for the others wait.
struct Seen {
  double part[4] = {0, 0, 0, 0}, near = 0, far = 0;  // lines per cycle at the other slices: by quarters, its MP's, other MPs'
  double win = 0, cpc = 0, mp = 0;                   // held at the end by the slice
  double full = 0, dry = 0, dry_far = 0, half = 0, idle = 0, closed = 0;
  uint64_t before = 0;
};
static Seen one_start(uint32_t len, uint32_t seed, uint32_t x, bool stop, uint32_t cycles) {
  static const uint32_t LANES = NC * MP * K;
  Seen r;
  rng.seed(seed);
  std::vector<std::mt19937> own;
  for (uint32_t s = 0; s < NS; ++s) own.emplace_back(seed * 64 + s);
  Loop l(len, [&](uint32_t s) { return uint32_t(own[s]() % NL); });
  std::vector<int64_t> used(LANES), wait(LANES);     // credits of a lane; flits for other slices before it
  std::vector<uint64_t> in(NS * NL);
  std::vector<int> open(LANES, -1);
  std::vector<uint64_t> sent(NS);                    // to the slice, past the CPC
  bool on = false;
  auto mine = [&](uint32_t n) { return n / K % MP == x / SPM; };
  B->probe = [&](const uint32_t* v) {
    for (uint32_t s = 0; s < NS; ++s) for (uint32_t d = 0; d < NL; ++d) {
      uint64_t now = B->req.in[s * NL + d];
      if (d != x) wait[lane(s, d)] += now - in[s * NL + d];
      in[s * NL + d] = now;
    }
    for (uint32_t n = 0; n < LANES; ++n) {
      const bool beat = v[n] >> 31;
      const uint32_t d = v[n] >> 8 & 0xff, s = v[n] & 0xff;
      if (on && !beat && wait[n] > 0) {              // something waits and the lane stands still
        if (used[n] >= CK_MP_DEPTH - 1) { (mine(n) ? r.dry : r.dry_far) += 1; if (open[n] == int(x)) r.half += 1; }
        else r.idle += 1;
      }
      used[n] += int(beat) - int(v[n] >> 30 & 1);
      if (beat) { open[n] = (v[n] >> 29 & 1) ? -1 : int(d); if (d != x) --wait[n]; else ++sent[s]; }
    }
    if (on) for (uint32_t s = 0; s < NS; ++s) { r.full += B->req.src[s].valid; r.closed += l.open[s] == 256; }
  };
  auto passed = [&](bool same) { uint64_t p = 0; for (uint32_t d = 0; d < NL; ++d) if (d != x && (d / SPM == x / SPM) == same) p += B->req.dst[d].pkts; return p; };
  l.run(5500);
  r.before = passed(true) + passed(false);
  on = true;
  l.stopped[x] = stop;
  for (uint32_t q = 0; q < 4; ++q) {
    uint64_t a = passed(true), b = passed(false);
    l.run(cycles / 4);
    a = passed(true) - a; b = passed(false) - b;
    r.near += a / double(cycles) / std::max(1u, SPM - 1); r.far += b / double(cycles) / std::max(1u, NL - SPM);
    r.part[q] = (a + b) / (cycles / 4.0) / (NL - 1);
  }
  on = false;
  r.win = double(l.to[x]) / (256 * NS);
  for (uint32_t s = 0; s < NS; ++s) {
    r.cpc += double(B->req.in[s * NL + x] - sent[s]) / (CK_CPC_DEPTH * NS);
    r.mp += double(sent[s] - B->req.gone[s * NL + x]) / (CK_MP_DEPTH * NC * K);
  }
  const double all = cycles;
  r.full /= all * NS; r.closed /= all * NS;
  r.dry /= all * NC * K; r.dry_far /= all * std::max(1u, LANES - NC * K); r.idle /= all * LANES; r.half /= all * NC * K;
  l.end("traffic does not drain after a stop");
  B->probe = nullptr;
  return r;
}
static void share(uint32_t starts) {
  if (CK_SER != 1 || CK_DIV != 1 || CK_MUL != 1) return;
  std::printf("  a stopped slice: `held` by it at the end, of the SMs' lines / of the CPCs' stores / of its lanes' stores at the MP; `rate` of the others, lines per slice and cycle, without and with the stop, with it by quarters;\n"
              "  `why` flits for others wait, with the stop (without): CPC store full, its MP's lanes without credit (of these with a packet for the slice half sent), other MPs' lanes without credit, a lane idle with credit, SM at 256 lines\n");
  for (uint32_t cycles : {1000u, 4000u}) for (uint32_t len : {1u, 4u, 5u}) {
    double loss = 0, held = 0; uint32_t over = 0;
    for (uint32_t t = 0; t < starts; ++t) {
      const uint32_t seed = rng(), x = rng() % NL, next = rng();
      Seen a = one_start(len, seed, x, false, cycles), b = one_start(len, seed, x, true, cycles);
      rng.seed(next);
      double alone = 0, with = 0;
      for (uint32_t q = 0; q < 4; ++q) { alone += a.part[q] / 4; with += b.part[q] / 4; }
      check(a.before == b.before, "the two runs of a start differ before the stop", a.before, b.before);
      std::printf("  START stop %u len %u slice %2u held %.3f / %.3f / %.3f rate %.4f %.4f = %.3f (its MP %.3f, others %.3f) quarters %.3f %.3f %.3f %.3f why %.3f (%.3f) %.3f half %.3f (%.3f) %.3f (%.3f) %.3f (%.3f) %.3f (%.3f)\n",
                  cycles, len, x, b.win, b.cpc, b.mp, alone, with, with / alone, b.near / a.near, MP > 1 ? b.far / a.far : 0,
                  b.part[0] / a.part[0], b.part[1] / a.part[1], b.part[2] / a.part[2], b.part[3] / a.part[3],
                  b.full, a.full, b.dry, b.half, a.dry, b.dry_far, a.dry_far, b.idle, a.idle, b.closed, a.closed);
      const bool ok = with >= 0.98 * alone * (1 - b.win);
      over += !ok; loss += (1 - with / alone) / starts; held += b.win / starts;
      // The design's rule: a packet starts while held + 8 < free, seen two cycles late:
      // at 27 at most by that sight, so with 29 the last one starts. Behind the lanes'
      // stores the slice's receiver takes up to 16 flits more.
      const double most = ((CK_MP_DEPTH - 8 + 1) / 2 + 1 + len) + 16.0 / (NC * K);
      if (CK_SQ) check(b.mp * CK_MP_DEPTH <= most, "a stopped slice holds more than its share of its lanes' stores (flits of a lane x 100)", b.mp * CK_MP_DEPTH * 100, most * 100);
      // The brief's rows are for 16 and 64 SMs. With fewer, what goes to one slice in
      // that time does not fit into the stores: printed only.
      if (CK_SQ && cycles == 1000 && NS >= 16 && NS == NL && CK_ST == 3) check(ok, "a stopped slice costs the others more than its share of the credits (1e-4)", with * 1e4, alone * 1e4);
    }
    std::printf("  SHARE stop %u len %u: %u of %u starts lose more than the share; mean loss %.3f, mean share %.3f\n", cycles, len, over, starts, loss, held);
  }
}

// Random stores to all slices, sources never idle.
static void stores() {
  for (uint32_t len : {4u, 5u, 0u}) {
    B->reset();
    auto& s = B->req;
    uint64_t f = 0, g = 0;
    for (uint64_t t = 0; t < 12000; ++t) {
      for (uint32_t i = 0; i < NS; ++i) while (s.src[i].q.size() < 3) s.send(i, rng() % NL, len ? len : 1 + rng() % 5);
      if (t == 2000) for (auto& d : s.dst) f += d.flits;
      B->step();
    }
    for (auto& d : s.dst) g += d.flits;
    double r = double(g - f) / 10000 / std::min(NS, NL);
    std::printf("  stores of %s flits, open loop    %.4f of the ports\n", len == 4 ? "4     " : len ? "5     " : "1 to 5", r);
    // as many ports as slices: the target for whole lines
    if (NS == NL && LINK >= 1 && len == 4) check(r >= 0.90, "whole-line stores below 0.90 (1e-4)", r * 1e4);
    B->drain("stores do not drain");
  }
}

// Half of everything to slice 0, 1 and 5 flits mixed, sources never idle.
static void hot(uint64_t cycles) {
  B->reset();
  auto& s = B->req;
  uint64_t old = 0;
  for (uint64_t t = 0; t < cycles; ++t) {
    for (uint32_t i = 0; i < NS; ++i)
      while (s.src[i].q.size() < 3) s.send(i, (rng() % 2) ? 0 : rng() % NL, (rng() % 2) ? 5 : 1);
    B->step();
    if (t % 256 == 0) old = std::max(old, s.oldest(B->now));
  }
  uint64_t lo = ~0ull, hi = 0, w = 0;
  for (uint32_t i = 0; i < NS; ++i) { lo = std::min(lo, s.got[i * NL]); hi = std::max(hi, s.got[i * NL]); w = std::max(w, s.worst[i]); }
  std::printf("  %-34s per SM %lu to %lu packets at the hot slice, longest time inside %lu (still inside: %lu)\n", "hot slice, 1 and 5 flits", lo, hi, w, old);
  // the brief's 10 % either way, for counts large enough to say so
  if (lo > 1000) check(double(lo) >= 0.8 * double(hi), "an SM gets less than 0.8 of another's share of the hot slice", lo, hi);
  B->drain("hot slice does not drain");
}

// Longest fair wait of a packet for slice 0 behind others that send `lmin` to
// `lmax` flits there. Every lane into slice 0 gets one packet in turn; before the
// packet are what its lane's store holds, then, at the CPC, a packet of each SM on
// the lane for every packet of its own SM that is `ahead` in that lane. The lane
// gives one flit per cycle at the MP too: if its SM also sends `own` flits a packet
// to `beside` other slices of the lane, each of them has a turn there as well.
static uint64_t fair(uint32_t lmin, uint32_t lmax, uint32_t ahead, uint32_t beside, uint32_t own) {
  uint32_t lanes = used([](uint32_t s) { return lane(s, 0); }, NS), n = NS / lanes;
  uint64_t turn = std::max(lanes * lmax / 1.0, (lmax + beside * own) / LINK);
  uint32_t store = CK_SQ ? CK_MP_DEPTH / 2 + 2 : CK_MP_DEPTH;     // what one slice gets of it
  if (CK_SQ) ahead = std::min(ahead, beside);                      // its own packets have their own queues
  return (store / lmin + 1 + 1 + n * (1 + ahead)) * turn + 200 / PORT;
}

// One packet of SM x to slice 0, which all others keep busy, while x sends
// elsewhere, in 25 phases of start.
static void lone_packet() {
  enum { OTHER_MP, SAME_LANE, ANY };
  struct Case { const char* name; uint32_t others, own; int where; uint32_t pause; bool fence; };
  const Case cases[] = {                                  // flits (0: 1 or 5); own pauses, percent
    {"others 5, own 5 to another MP", 5, 5, OTHER_MP, 0, false},
    {"others 5, own 5 on the same lane", 5, 5, SAME_LANE, 0, false},
    {"others 5, own 5 anywhere", 5, 5, ANY, 0, false},
    {"others 1, own 5 to another MP", 1, 5, OTHER_MP, 0, false},
    {"others 1, own 5 anywhere", 1, 5, ANY, 0, false},
    {"others 1, own 5 on the same lane", 1, 5, SAME_LANE, 0, false},
    {"others 1, own 1 anywhere", 1, 1, ANY, 0, false},
    {"others 1 or 5, own 5 anywhere", 0, 5, ANY, 0, false},
    {"others 5, own 5, 1 % pauses", 5, 5, OTHER_MP, 1, false},
    {"others 5, own 1 or 5 anywhere", 5, 0, ANY, 0, false},
    {"others 5, own 1 to another MP", 5, 1, OTHER_MP, 0, false},
    {"others 5, own 1 on the same lane", 5, 1, SAME_LANE, 0, false},
    {"others 5, own 5 elsewhere, fences", 5, 5, OTHER_MP, 0, true},
    {"others 1 or 5, own 1 or 5, fences", 0, 0, OTHER_MP, 0, true},
  };
  uint64_t never = 0, late = 0, tries = 0;
  for (auto& c : cases) {
    if (c.where == OTHER_MP && MP == 1) continue;
    const uint32_t lmin = c.others ? c.others : 1, lmax = c.others ? c.others : 5;
    // copies of a fence share x's lane; its own packets fill at most its store
    uint32_t ahead = (c.where == OTHER_MP) ? 0 : CK_CPC_DEPTH / (c.own ? c.own : 1);
    uint32_t beside = c.where == OTHER_MP ? 0 : c.where == SAME_LANE ? 1 : (SPM + K - 1) / K - 1;
    if (c.fence) { ahead += (SPM + K - 1) / K; beside = (SPM + K - 1) / K - 1; }
    const uint64_t limit = fair(lmin, lmax, ahead, beside, c.fence ? 1 : c.own ? c.own : 5);
    uint64_t w = 0, n = 0, sum = 0, got = 0;
    for (uint32_t phase = 0; phase < 25; ++phase) {
      const uint32_t x = (const uint32_t[]){NS / 2, 0, NS - 1}[phase % 3];
      B->reset();
      auto& s = B->req;
      uint32_t id = 0, sent = 0;
      uint64_t took = 0, from = ~0ull;
      s.arrived = [&](uint32_t, uint32_t, uint32_t i, uint64_t t) { if (id && i == id) took = t; };
      for (uint64_t t = 0; !took && (from == ~0ull || t < from + 3 * limit); ++t) {
        for (uint32_t i = 0; i < NS; ++i)
          while (i != x && s.src[i].q.size() < 3) s.send(i, 0, c.others ? c.others : (rng() % 2) ? 5 : 1);
        if (t >= phase) {
          s.gate[x] = rng() % 100 >= c.pause;
          while (s.src[x].q.size() < 3) {
            if (id == 0 && t >= 1500 + phase * 7) {
              id = s.next_id; from = t;
              if (c.fence) for (uint32_t d = 0; d < NL; ++d) s.send(x, d, 1);
              else s.send(x, 0, 1);
            }
            uint32_t d = c.where == OTHER_MP ? SPM + (x + sent++ / 64) % SPM : c.where == SAME_LANE ? K % SPM + (K >= SPM) : 1 + rng() % (NL - 1);
            s.send(x, d, c.own ? c.own : (rng() % 2) ? 5 : 1);
          }
        }
        B->step();
      }
      ++tries;
      if (!took) { ++n; took = 3 * limit; } else ++got;
      late += (took > limit);
      w = std::max(w, took); sum += took;
    }
    std::printf("  lone packet; %-34s longest %6lu%s mean %6lu (fair: %lu); %lu of 25 not served\n", c.name, w, n ? "+" : " ", sum / 25, limit, n);
    never += n;
  }
  check(never == 0, "a packet starves at a busy slice while its SM sends elsewhere", never, tries);
  check(late == 0, "a waiting packet is passed by others more than its turn allows", late, tries);
  B->drain("lone packet");
}

// One packet of SM x to slice 0 at a time, while the others keep h slices of that MP
// busy, slice 0 among them, and x streams 5-flit packets elsewhere, also to the other
// busy ones. Slices stop and go. By the rule of the rounds an SM on x's lane has at
// most two packets for slice 0 before it, and the lane's store what it held; each of
// them, and x's own, waits for one packet of every lane at the slice. If a lane has
// more busy slices than a slice has lanes, the lane is what is shared. Counted from
// the cycle the CPC took it, and only cycles in which slice 0 takes flits.
static void rounds(uint32_t trials) {
  if (!CK_SQ) return;                       // else x's own packets for this MP stay in front of it
  enum { NOBODY, ASKED, OTHERS, ALL };
  const char* const who[] = {"none stops", "slice 0 stops and goes", "the others stop and go", "all stop and go"};
  const uint32_t n = NS / used([](uint32_t s) { return lane(s, 0); }, NS);
  uint64_t bad = 0, lost = 0, tries = 0;
  std::set<uint32_t> sizes = {2, 4, SPM};
  for (uint32_t h : sizes) for (uint32_t others : {5u, 1u, 0u}) for (int stops : {NOBODY, ASKED, OTHERS, ALL}) {
    if (h > SPM) continue;
    const uint32_t lmin = others ? others : 1, lmax = others ? others : 5;
    const uint32_t lanes = NS / n;
    const uint64_t limit = uint64_t(2 * n + CK_MP_DEPTH / lmin + 2) * lmax * std::max(lanes, h) / PORT + CK_CPC_DEPTH + 200 / PORT;
    uint64_t worst = 0, sum = 0, got = 0; uint32_t never = 0;
    for (uint32_t k = 0; k < trials; ++k) {
      B->reset();
      auto& s = B->req;
      const uint32_t x = (const uint32_t[]){NS / 2, 0, NS - 1}[k % 3];
      const bool near = MP == 1 || k % 2;   // x streams to the other busy slices, or to all but slice 0
      uint32_t id = 0, done = 0;
      uint64_t open = 0, from = 0, next = 1500 + 7 * k, asked = 0;
      s.arrived = [&](uint32_t, uint32_t, uint32_t i, uint64_t) {
        if (!id || i != id) return;
        id = 0; ++done;
        const uint64_t w = open - from;
        worst = std::max(worst, w); sum += w; ++got;
      };
      std::vector<uint64_t> until(NL, 0);
      for (uint64_t t = 0; done < 12 && t < 400000; ++t) {
        for (uint32_t i = 0; i < NS; ++i) while (i != x && s.src[i].q.size() < 3)
          s.send(i, rng() % h, others ? others : (rng() % 2) ? 5 : 1);
        while (s.src[x].q.size() < 3) {
          if (!id && t >= next) { id = s.next_id; asked = 0; s.send(x, 0, 1); }
          s.send(x, near ? 1 + rng() % (h - 1) : 1 + rng() % (NL - 1), 5);
        }
        for (uint32_t d = 0; d < h; ++d) {
          const bool may = stops == ALL || (stops == ASKED && d == 0) || (stops == OTHERS && d != 0);
          if (may && t >= until[d]) { s.ready[d] ^= 1; until[d] = t + 1 + rng() % (s.ready[d] ? 200 : 600); }
        }
        const uint32_t was = done;
        if (id && !asked) for (auto& f : s.flying[x * NL]) if (f.id == id) { asked = 1; from = open; }
        open += s.ready[0];
        B->step();
        if (done != was) next = t + 1 + rng() % 60;
        if (id && asked && open - from > 6 * limit) { ++never; break; }
      }
      ++tries;
    }
    std::printf("  lone packet, %u busy slices, others %s, %-24s longest %5lu mean %5lu (rounds: %lu); %u of %u not served\n",
                h, others == 5 ? "5     " : others ? "1     " : "1 or 5", who[stops], worst, sum / std::max<uint64_t>(got, 1), limit, never, trials);
    bad += worst > limit; lost += never;
    B->drain("lone packet, busy slices");
  }
  check(lost == 0, "a packet starves between several busy slices", lost, tries);
  check(bad == 0, "a waiting packet is passed by others more than its rounds allow", bad, tries);
}

// Traffic that repeats exactly, which a random one never does: every SM sends its
// own short list of packets over and over, slices take a flit every so many cycles,
// and SM x has now and then one packet, or a fence, for slice 0. What a lane may do
// only when two things meet in one cycle can miss it for ever here.
static void periodic(uint32_t seed, uint32_t trials) {
  const uint64_t limit = 300000;
  uint64_t worst = 0, never = 0, count = 0, sum = 0;
  uint32_t at = 0;
  for (uint32_t k = 0; k < trials; ++k) {
    rng.seed(seed * 100003 + k);
    B->reset();
    auto& s = B->req;
    const uint32_t x = rng() % NS;
    std::vector<uint32_t> hot = {0};
    for (uint32_t h = 1 + rng() % 5; h--;) hot.push_back(1 + rng() % (NL - 1));
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> list(NS);
    std::vector<uint32_t> pos(NS, 0), period(NL, 1), shift(NL, 0);
    const bool five = rng() % 2, fence = rng() % 4 == 0;
    for (uint32_t i = 0; i < NS; ++i) {
      for (uint32_t n = 1 + rng() % 4; n--;) {
        uint32_t d = (i == x) ? 1 + rng() % (NL - 1) : (rng() % 2) ? 0 : hot[rng() % hot.size()];
        list[i].push_back({d, five || rng() % 4 ? 5 : 1 + rng() % 5});
      }
    }
    for (auto d : hot) { period[d] = 1 + rng() % 8; shift[d] = rng() % 8; }
    uint32_t id = 0, done = 0;
    uint64_t born = 0, next = 400, took = 0;
    s.arrived = [&](uint32_t, uint32_t, uint32_t i, uint64_t t) { if (id && i == id) { took = t; id = 0; ++done; } };
    for (uint64_t t = 0; done < 4; ++t) {
      for (uint32_t i = 0; i < NS; ++i) {
        while (s.src[i].q.size() < 3) {
          if (i == x && !id && t >= next) {
            id = s.next_id; born = t; s.send(x, 0, 1);
            if (fence) for (uint32_t d = 1; d < NL; ++d) s.send(x, d, 1);
          }
          auto& p = list[i][pos[i]++ % list[i].size()];
          s.send(i, p.first, p.second);
        }
      }
      for (uint32_t d = 0; d < NL; ++d) s.ready[d] = (t + shift[d]) % period[d] == 0;
      uint32_t before = done;
      B->step();
      if (done != before) {
        next = t + 20 + k % 7; ++count; sum += took;
        if (took > worst) { worst = took; at = k; }
      }
      if (id && t > born + limit) { ++never; std::printf("    trial %u: not served in %lu cycles, period of slice 0 %u, SM %u\n", k, limit, period[0], x); break; }
    }
  }
  std::printf("  %-34s %lu lone packets in %u trials, mean %lu, longest %lu (trial %u), %lu not served in %lu cycles\n",
              "exactly periodic traffic", count, trials, sum / std::max<uint64_t>(count, 1), worst, at, never, limit);
  check(never == 0, "a packet starves under periodic traffic", never, trials);
  B->drain("periodic traffic does not drain");
}

// The same for replies: SM 0 takes one flit in `slow` cycles and every slice sends
// to it; slice x has one reply for another SM of that CPC, and streams elsewhere.
static void lone_reply() {
  for (uint32_t slow : {1u, 4u}) {
    uint64_t w = 0, sum = 0; uint32_t never = 0;
    const uint32_t lanes = used([](uint32_t d) { return back_lane(d, 0); }, NL);
    uint32_t mate = 1;                                  // another SM of SM 0's CPC
    while (mate < NS - 1 && seat(mate).cpc != 0) ++mate;
    // All stores on the way hold replies for SM 0: a lane's 16, the slices' 16 each.
    const uint64_t limit = uint64_t(lanes * CK_EGR_DEPTH + NL * (CK_RPL_DEPTH + 2)) * slow / PORT + 400;
    for (uint32_t phase = 0; phase < 25; ++phase) {
      B->reset();
      auto& s = B->rsp;
      const uint32_t x = (7 * phase) % NL;
      uint32_t id = 0; uint64_t took = 0;
      s.arrived = [&](uint32_t, uint32_t, uint32_t i, uint64_t t) { if (id && i == id) took = t; };
      for (uint64_t t = 0; !took && t < 1200 + 4 * limit; ++t) {
        for (uint32_t i = 0; i < NL; ++i) while (s.src[i].q.size() < 3) {
          if (i == x && !id && t >= 1200 + phase) { id = s.next_id; s.send(x, mate, 1); }
          s.send(i, i == x ? (NS > SPC ? NS - 1 - rng() % SPC : 0) : 0, 1);
        }
        s.ready[0] = t % slow == 0;
        B->step();
      }
      if (!took) { ++never; took = 4 * limit; }
      w = std::max(w, took); sum += took;
    }
    std::printf("  lone reply beside a flood to SM 0, which takes one in %u: longest %lu, mean %lu (all stores before it: %lu); %u of 25 not served\n", slow, w, sum / 25, limit, never);
    check(never == 0, "a reply starves", never, slow);
    check(w <= limit, "a reply waits longer than all stores before it take", w, limit);
  }
  B->drain("lone reply");
}

// One net stands still, the other one must not notice.
static void apart() {
  B->reset();
  auto feed = [&] {
    for (uint32_t i = 0; i < NS; ++i) while (B->req.src[i].q.size() < 3) B->req.send(i, i % NL, 1 + (B->now % 5));
    for (uint32_t i = 0; i < NL; ++i) while (B->rsp.src[i].q.size() < 3) B->rsp.send(i, i % NS, 1);
  };
  auto one = [&](Side& s) { return measure(s, 0, 1500, 2000, feed); };
  double q0 = one(B->req), p0 = one(B->rsp);
  std::fill(B->rsp.ready.begin(), B->rsp.ready.end(), 0);
  double q = one(B->req);
  std::fill(B->rsp.ready.begin(), B->rsp.ready.end(), 1);
  std::fill(B->req.ready.begin(), B->req.ready.end(), 0);
  double p = one(B->rsp);
  std::printf("  %-34s requests %.4f, %.4f with replies blocked; replies %.4f, %.4f with requests blocked\n", "one net blocked", q0, q, p0, p);
  check(q >= 0.98 * q0 && p >= 0.98 * p0, "a blocked net slows the other (1e-4)", q * 1e4, p * 1e4);
  B->drain("blocked nets do not drain");
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  const char* only = "";
  uint32_t seed = 1, trials = 40; uint64_t len = 40000;
  for (int i = 1; i < argc; ++i) {
    if (!std::strncmp(argv[i], "--only=", 7)) only = argv[i] + 7;
    if (!std::strncmp(argv[i], "--seed=", 7)) seed = std::atoi(argv[i] + 7);
    if (!std::strncmp(argv[i], "--trials=", 9)) trials = std::atoi(argv[i] + 9);
    if (!std::strncmp(argv[i], "--len=", 6)) len = std::atoll(argv[i] + 6);
  }
  rng.seed(seed);
  Verilated::randReset(2);           // registers without a reset start with anything
  Verilated::randSeed(seed);
  Bench bench; B = &bench;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  auto on = [&](const char* n) { return !*only || std::strstr(only, n); };
  std::printf("noc_xbar_chk: %u GPCs of %u CPCs of %u TPCs of %u SMs, %u MPs of %u slices, %u lanes, stages %u/%u/%u, lane rate %.2f, %s\n",
              CK_GPCS, CK_CPCS, CK_TPCS, CK_SMS, MP, SPM, K, CK_ST_SM, CK_ST, CK_ST_SL, LINK, CK_SQ ? "a queue per slice" : "a queue per lane");
  pairs();
  if (on("stress")) stress(len);
  if (on("reset"))  resets(trials);
  if (on("solo"))   alone();
  if (on("table"))  table();
  if (on("apart"))  apart();
  if (on("halt"))   halt(std::max(4u, trials * 2 / 5));
  if (on("share"))  share(std::max(4u, trials / 5));
  if (on("stores")) stores();
  if (on("hot"))    hot(len);
  if (on("lone"))   lone_packet();
  if (on("rounds")) rounds(std::max(4u, trials / 6));
  if (on("reply"))  lone_reply();
  if (on("periodic")) periodic(seed, trials);
  std::printf("noc_xbar_chk: %lu checks, %u errors\n", checks, errors);
  return errors ? 1 : 0;
}
