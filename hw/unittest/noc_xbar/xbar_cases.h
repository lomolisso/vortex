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
#include <cstring>
#include <deque>
#include <functional>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "xbar_ref.h"
#include "xbar_shape.h"

// Traffic and checks for one partition's network, shared by the RTL bench
// (hw/unittest/noc_xbar) and its SimX twin (tests/unittest/noc_xbar): SMs that
// keep a window of lines in flight, ideal slices that take one flit per cycle
// and answer after a latency. Every output of every cycle is compared with
// xbar_ref::NetRef; a scoreboard that knows nothing of it checks that each
// packet arrives once, whole, at the right node, and requests in order.

namespace xbar_cases {

using xbar_ref::NetCfg;
using Net  = xbar_ref::NetRef<uint64_t>;
using Flit = Net::F;

struct Shape {
  uint32_t cpcs = XB_CPCS, cpc_sms = XB_CPC_SMS, mps = XB_MPS, mp_slices = XB_MP_SLICES, lanes = XB_LANES;
  uint32_t cpc_depth = XB_CPC_DEPTH, mp_depth = XB_MP_DEPTH, rpl_depth = XB_RPL_DEPTH, egr_depth = XB_EGR_DEPTH;
  uint32_t blocks = XB_BLOCKS;
  std::array<uint32_t, 3> stages{{XB_STAGES_0, XB_STAGES_1, XB_STAGES_2}};
  uint32_t ser = XB_SER, clk_div = XB_CLK_DIV, clk_mul = XB_CLK_MUL;
  bool     ends_too = XB_ENDS_TOO;

  uint32_t sms() const { return cpcs * cpc_sms; }
  uint32_t slices() const { return mps * mp_slices; }

  NetCfg req() const {
    NetCfg c = this->both();
    c.max_len = XB_REQ_LEN;
    c.share   = XB_SLICE_QUEUES != 0;
    c.row[0]  = {cpcs, cpc_sms, 1, cpc_depth, bool(XB_CPC_SRAM)};
    c.row[1]  = {mps, mp_slices, 1, mp_depth, bool(XB_MP_SRAM)};
    c.stages  = stages;
    return c;
  }
  NetCfg rsp() const {
    NetCfg c = this->both();
    c.max_len = XB_RSP_LEN;
    c.row[0]  = {mps, mp_slices, 1, rpl_depth, false};
    c.row[1]  = {cpcs, cpc_sms, blocks, egr_depth, false};
    c.stages  = {{stages[2], stages[1], stages[0]}};
    return c;
  }

  // Core cycles per flit of the lanes, and of the links at both ends.
  uint32_t lane_cycles() const { return ser * clk_div / clk_mul; }
  uint32_t end_cycles() const { return ends_too ? this->lane_cycles() : 1; }

private:
  NetCfg both() const {
    NetCfg c;
    c.lanes = lanes;
    c.ser = ser;
    c.clk_div = clk_div;
    c.clk_mul = clk_mul;
    c.ends_too = ends_too;
    return c;
  }
};

struct Report {
  uint64_t checks = 0;
  uint32_t errors = 0;
  void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++errors <= 20)
      std::printf("  MISMATCH %s\n", what.c_str());
  }
};

struct In {
  Net::In req, rsp;
};
struct Out {
  Net::Out req, rsp;
  std::vector<uint8_t> req_ok, rsp_ok;   // the whole width arrived
};
// Beats per hop, in the direction of travel, and link since reset.
struct Meter {
  std::vector<uint64_t> req[3], rsp[3];
};

// The network under test.
class Dut {
public:
  virtual ~Dut() {}
  virtual void reset() = 0;
  // Whether a reset may come in the middle of traffic (SimX has only the one at the start).
  virtual bool resets_full() const { return false; }
  virtual void cycle(const In& in, Out& out) = 0;
  virtual void meter(Meter& m) = 0;
};

struct Load {
  std::string name;
  std::function<uint32_t(uint32_t sm, std::mt19937& rng)> dst;
  uint32_t min_len = 1, max_len = 1;    // flits of a request
  std::function<uint32_t(uint32_t sm)> lens = nullptr;    // instead of a random one
  uint32_t window  = 256;               // lines in flight per SM
  uint32_t round_trip = 200;
  uint32_t jitter  = 32;
  uint32_t warm    = 1500;
  uint32_t measure = 3000;
  bool     stalls  = false;             // random ones at all four sides
  uint64_t stopped = 0;                 // slices that take nothing during the measurement
  uint32_t still   = 0;                 // the last ones take nothing from the start; each SM sends them its first packets
  bool     cut     = false;             // ends in the middle of the traffic
};

struct Result {
  double rate = 0;                      // lines per SM and cycle
  double req_flits = 0;                 // request flits per slice and cycle
  std::vector<double> sm, slice;        // lines per cycle, of each
  double held = 0;                      // share of all windows waiting for the stopped slice
};

namespace tag {
inline uint64_t make(uint32_t dst, uint32_t src, uint32_t idx, uint32_t len, uint32_t seq) {
  return dst | (src << 8) | (idx << 16) | (len << 19) | (uint64_t(seq) << 32);
}
inline uint32_t dst(uint64_t t) { return t & 0xff; }
inline uint32_t src(uint64_t t) { return (t >> 8) & 0xff; }
inline uint32_t idx(uint64_t t) { return (t >> 16) & 7; }
inline uint32_t len(uint64_t t) { return (t >> 19) & 7; }
inline uint32_t seq(uint64_t t) { return t >> 32; }
}

inline Flit make_flit(uint32_t dst, uint32_t src, uint32_t idx, uint32_t len, uint32_t seq) {
  Flit f;
  f.data = tag::make(dst, src, idx, len, seq);
  f.dst  = dst;
  f.head = (idx == 0);
  f.tail = (idx + 1 == len);
  return f;
}

// Cycles from a sender's offer to the receiver's sight of it, empty network.
inline uint32_t latency(const NetCfg& cfg) {
  Net net(cfg);
  Net::In in;
  in.valid.assign(cfg.srcs(), 0);
  in.flit.resize(cfg.srcs());
  in.out_ready.assign(cfg.dsts(), 1);
  in.valid[0] = 1;
  in.flit[0] = make_flit(0, 0, 0, 1, 0);
  while (true) {
    auto& o = net.tick(in);
    if (o.valid[0])
      return net.now() - 1;
    if (o.in_ready[0])
      in.valid[0] = 0;
  }
}

inline void size_in(Net::In& in, uint32_t srcs, uint32_t dsts, uint8_t ready) {
  in.valid.assign(srcs, 0);
  in.flit.resize(srcs);
  in.out_ready.assign(dsts, ready);
}

class Run {
public:
  Run(const Shape& shape, const Load& load, uint32_t seed, Report& rep)
    : shape_(shape), load_(load), rep_(rep), rng_(seed)
    , M(shape.sms()), L(shape.slices())
    , req_ref_(shape.req()), rsp_ref_(shape.rsp())
    , sms_(M), slices_(L), pending_(M * L) {
    size_in(in_.req, M, L, 0);
    size_in(in_.rsp, L, M, 0);
    out_.req_ok.assign(L, 1);
    out_.rsp_ok.assign(M, 1);
    int net = latency(shape.req()) + latency(shape.rsp());
    wait_ = std::max<int>(1, int(load.round_trip) - net);
  }

  Result operator()(Dut& dut) {
    dut.reset();
    const uint64_t begin = load_.warm, end = load_.warm + load_.measure;
    std::vector<uint64_t> sm0(M), slice0(L);
    uint64_t flits0 = 0;
    Result res;
    res.sm.resize(M);
    res.slice.resize(L);
    uint64_t done_at = 0;
    for (now_ = 0;; ++now_) {
      if (now_ == begin) {
        for (uint32_t i = 0; i < M; ++i) sm0[i] = sms_[i].lines;
        for (uint32_t i = 0; i < L; ++i) slice0[i] = slices_[i].packets;
        flits0 = req_flits_;
      }
      if (now_ == end && load_.cut)
        return res;
      if (now_ == end) {
        for (uint32_t i = 0; i < M; ++i) {
          res.sm[i] = double(sms_[i].lines - sm0[i]) / load_.measure;
          res.rate += res.sm[i] / M;
        }
        for (uint32_t i = 0; i < L; ++i)
          res.slice[i] = double(slices_[i].packets - slice0[i]) / load_.measure;
        res.req_flits = double(req_flits_ - flits0) / load_.measure / L;
        if (load_.stopped != 0) {
          uint64_t held = 0;
          for (uint32_t i = 0; i < M * L; ++i) held += (load_.stopped >> (i % L) & 1) ? pending_[i].size() : 0;
          res.held = double(held) / (M * load_.window);
        }
      }
      this->drive(now_ < end, now_ >= begin && now_ < end);
      dut.cycle(in_, out_);
      this->observe();
      if (now_ >= end && this->empty()) {
        if (done_at == 0)
          done_at = now_;
        if (now_ > done_at + 300)     // the last credits are home, nothing comes twice
          break;
      }
      if (now_ > end + 200000 || rep_.errors > 20) {
        rep_.check(false, load_.name + ": does not drain");
        break;
      }
    }
    this->count(dut);
    return res;
  }

  void print_links() const {
    static const char* names[2][3] = {{"SM to CPC", "CPC to MP", "MP to slice"}, {"slice to MP", "MP to CPC", "CPC to SM"}};
    for (uint32_t d = 0; d < 2; ++d) {
      for (uint32_t h = 0; h < 3; ++h) {
        auto& m = d ? meter_.rsp[h] : meter_.req[h];
        uint64_t sum = 0;
        for (auto b : m) sum += b;
        uint64_t bytes = sum * (d ? XB_RSP_W : XB_REQ_W) / this->beats(h) / 8;
        std::printf("    %-12s %9lu beats %11lu bytes, idle %5.1f %%\n", names[d][h], sum, bytes,
                    100.0 - 100.0 * sum * ((h == 1 || shape_.ends_too) ? shape_.clk_div : 1) / double(m.size() * cycles_));
      }
    }
  }

private:
  struct Packet {
    uint32_t dst = 0, len = 0, idx = 0, seq = 0;
    bool open() const { return idx < len; }
  };
  struct Sm {
    Packet   out;
    uint32_t seq = 0;
    uint32_t flying = 0;
    uint64_t lines = 0;
    std::unordered_map<uint32_t, uint32_t> waits;    // seq -> slice
    uint64_t in = 0;       // tag of the reply flit before this one
    bool     in_open = false;
  };
  struct Due {
    uint64_t at;
    uint64_t order;
    uint32_t sm, seq;
    bool operator<(const Due& o) const { return at != o.at ? at > o.at : order > o.order; }
  };
  struct Slice {
    std::priority_queue<Due> due;
    Packet   out;
    uint64_t packets = 0;
    uint64_t in = 0;
    bool     in_open = false;
  };

  uint32_t beats(uint32_t hop) const { return (hop == 1 || shape_.ends_too) ? shape_.ser / shape_.clk_mul : 1; }

  bool chance(uint32_t percent) { return percent >= 100 || rng_() % 100 < percent; }

  void drive(bool more, bool stop) {
    // Stretches of 500 cycles in which one side or the other is the slow one.
    static const uint32_t P[4][2] = {{100, 40}, {40, 100}, {80, 80}, {20, 25}};
    uint32_t send = 100, take = 100;
    if (load_.stalls && more) {
      send = P[(now_ / 500) % 4][0];
      take = P[(now_ / 500) % 4][1];
    }
    for (uint32_t i = 0; i < M; ++i) {
      auto& sm = sms_[i];
      if (!in_.req.valid[i]) {
        if (!sm.out.open() && more && sm.flying < load_.window && this->chance(send)) {
          sm.out.dst = (sm.seq < load_.still) ? L - 1 - sm.seq : load_.dst(i, rng_);
          sm.out.len = load_.lens ? load_.lens(i) : load_.min_len + rng_() % (load_.max_len - load_.min_len + 1);
          sm.out.idx = 0;
          sm.out.seq = sm.seq++;
          ++sm.flying;
          sm.waits[sm.out.seq] = sm.out.dst;
          pending_[i * L + sm.out.dst].push_back(sm.out);
        }
        if (sm.out.open() && this->chance(more ? send : 100)) {
          in_.req.flit[i] = make_flit(sm.out.dst, i, sm.out.idx, sm.out.len, sm.out.seq);
          in_.req.valid[i] = 1;
          ++sm.out.idx;
        }
      }
      in_.rsp.out_ready[i] = !load_.stalls || this->chance(take);
    }
    for (uint32_t i = 0; i < L; ++i) {
      auto& sl = slices_[i];
      in_.req.out_ready[i] = !(stop && (load_.stopped >> i & 1)) && !(more && i >= L - load_.still) && this->chance(take);
      if (!in_.rsp.valid[i]) {
        if (!sl.out.open() && !sl.due.empty() && sl.due.top().at <= now_) {
          auto& d = sl.due.top();
          sl.out.dst = d.sm;
          sl.out.seq = d.seq;
          sl.out.len = XB_RSP_LEN;
          sl.out.idx = 0;
          sl.due.pop();
        }
        if (sl.out.open() && this->chance(send)) {
          in_.rsp.flit[i] = make_flit(sl.out.dst, i, sl.out.idx, sl.out.len, sl.out.seq);
          in_.rsp.valid[i] = 1;
          ++sl.out.idx;
        }
      }
    }
  }

  std::string at(const char* dir, const char* what, uint32_t i) const {
    return load_.name + ", cycle " + std::to_string(now_) + ", " + dir + " " + std::to_string(i) + ": " + what;
  }

  void compare(const char* dir, const Net::In& in, const Net::Out& dut, const std::vector<uint8_t>& ok, const Net::Out& ref) {
    ++rep_.checks;
    for (uint32_t i = 0; i < ref.in_ready.size(); ++i) {
      if (dut.in_ready[i] != ref.in_ready[i])
        rep_.check(false, this->at(dir, "input taken differs from the golden", i));
      if (dut.in_ready[i] && !in.valid[i])
        rep_.check(false, this->at(dir, "took an input that was not there", i));
    }
    for (uint32_t i = 0; i < ref.valid.size(); ++i) {
      if (dut.valid[i] != ref.valid[i])
        rep_.check(false, this->at(dir, "output valid differs from the golden", i));
      if (!dut.valid[i])
        continue;
      if (!ok[i])
        rep_.check(false, this->at(dir, "payload damaged", i));
      if (ref.valid[i] && (dut.flit[i].data != ref.flit[i].data || dut.flit[i].head != ref.flit[i].head || dut.flit[i].tail != ref.flit[i].tail))
        rep_.check(false, this->at(dir, "flit differs from the golden", i));
    }
  }

  // The flits of a packet come together and in order.
  bool follows(const Flit& f, uint32_t node, uint64_t& last, bool& open) {
    uint64_t t = f.data;
    bool ok = tag::dst(t) == node && f.head == (tag::idx(t) == 0) && f.tail == (tag::idx(t) + 1 == tag::len(t));
    ok &= open ? (t == last + (uint64_t(1) << 16)) : f.head;
    last = t;
    open = !f.tail;
    return ok;
  }

  void observe() {
    auto& req = req_ref_.tick(in_.req);
    auto& rsp = rsp_ref_.tick(in_.rsp);
    this->compare("requests", in_.req, out_.req, out_.req_ok, req);
    this->compare("replies", in_.rsp, out_.rsp, out_.rsp_ok, rsp);

    for (uint32_t i = 0; i < M; ++i) {
      if (out_.req.in_ready[i])
        in_.req.valid[i] = 0;
    }
    for (uint32_t i = 0; i < L; ++i) {
      if (out_.rsp.in_ready[i])
        in_.rsp.valid[i] = 0;
      if (out_.req.valid[i] && in_.req.out_ready[i]) {
        auto& sl = slices_[i];
        auto& f = out_.req.flit[i];
        ++req_flits_;
        rep_.check(this->follows(f, i, sl.in, sl.in_open), this->at("requests", "packet broken", i));
        if (f.tail) {
          uint32_t sm = tag::src(f.data) % M;
          auto& q = pending_[sm * L + i];
          rep_.check(!q.empty() && q.front().seq == tag::seq(f.data) && q.front().len == tag::len(f.data),
                     this->at("requests", "lost, doubled or out of order", i));
          if (!q.empty())
            q.pop_front();
          ++sl.packets;
          int jitter = load_.jitter ? int(rng_() % (2 * load_.jitter + 1)) - int(load_.jitter) : 0;
          sl.due.push({now_ + std::max(1, wait_ + jitter), order_++, sm, tag::seq(f.data)});
        }
      }
    }
    for (uint32_t i = 0; i < M; ++i) {
      if (out_.rsp.valid[i] && in_.rsp.out_ready[i]) {
        auto& sm = sms_[i];
        auto& f = out_.rsp.flit[i];
        rep_.check(this->follows(f, i, sm.in, sm.in_open), this->at("replies", "packet broken", i));
        if (f.tail) {
          auto it = sm.waits.find(tag::seq(f.data));
          bool known = it != sm.waits.end() && it->second == tag::src(f.data);
          rep_.check(known, this->at("replies", "nobody waits for it", i));
          if (known) {
            sm.waits.erase(it);
            --sm.flying;
            ++sm.lines;
          }
        }
      }
    }
  }

  bool empty() const {
    for (uint32_t i = 0; i < M; ++i) {
      if (sms_[i].flying != 0 || in_.req.valid[i])
        return false;
    }
    return std::count(in_.rsp.valid.begin(), in_.rsp.valid.end(), 0) == int(L);
  }

  void count(Dut& dut) {
    dut.meter(meter_);
    cycles_ = now_;
    for (auto& q : pending_)
      rep_.check(q.empty(), load_.name + ": requests lost");
    bool same = true;
    uint64_t req[3] = {0, 0, 0}, rsp[3] = {0, 0, 0};
    for (uint32_t h = 0; h < 3; ++h) {
      for (uint32_t i = 0; i < meter_.req[h].size(); ++i) {
        same &= meter_.req[h][i] == req_ref_.flits(h, i) * this->beats(h);
        req[h] += meter_.req[h][i] / this->beats(h);
      }
      for (uint32_t i = 0; i < meter_.rsp[h].size(); ++i) {
        same &= meter_.rsp[h][i] == rsp_ref_.flits(h, i) * this->beats(h);
        rsp[h] += meter_.rsp[h][i] / this->beats(h);
      }
    }
    rep_.check(same, load_.name + ": link counters differ from the golden");
    rep_.check(req[0] == req[1] && req[1] == req[2] && rsp[0] == rsp[1] && rsp[1] == rsp[2],
               load_.name + ": flits on the lanes are not those sent");
  }

  Shape    shape_;
  Load     load_;
  Report&  rep_;
  std::mt19937 rng_;
  uint32_t M, L;        // SMs, slices
  Net      req_ref_, rsp_ref_;
  In       in_;
  Out      out_;
  std::vector<Sm> sms_;
  std::vector<Slice> slices_;
  std::vector<std::deque<Packet>> pending_;     // of an SM to a slice
  uint64_t now_ = 0, order_ = 0, req_flits_ = 0, cycles_ = 0;
  int      wait_ = 1;
  Meter    meter_;
};

// One packet for a busy receiver while its sender streams to others: every other
// source keeps receiver 0 busy, source `from` has a stream of its own and now and
// then a packet for receiver 0. Round robin alone gives no bound if the stream
// and the turn keep in step, so the longest wait is checked against the design's.
struct Lone {
  bool     replies = false;
  int      from = -1;           // -1: the last one
  uint32_t others_len = 1, own_len = 1, len = 1;
  bool     spread  = false;     // the stream goes to all the upper half, not to one
  bool     beside  = false;     // the stream goes to receivers behind the same switch as the busy one
  bool     mixed   = false;     // so do the others, the busy one among them
  bool     stopped = false;     // with packets stuck on the way to a receiver that takes none
  uint32_t packets = 40;
};

class LoneRun {
public:
  LoneRun(const Shape& shape, const Lone& c, uint32_t seed, Report& rep)
    : c_(c), cfg_(c.replies ? shape.rsp() : shape.req()), rep_(rep), rng_(seed)
    , S(cfg_.srcs()), D(cfg_.dsts())
    , req_(shape.req()), rsp_(shape.rsp()), src_(S), dst_(D), due_(S * D) {
    if (c_.from < 0)
      c_.from = S - 1;
    // Receivers of the stream: neither the busy one nor the one that may stop.
    for (uint32_t i = (D >= 8 && !c.beside) ? D / 2 + 2 : 1; i < (c.beside ? cfg_.row[1].ends : D); ++i) {
      if (i != 1 + D / 2)
        own_.push_back(i);
    }
    size_in(in_.req, shape.sms(), shape.slices(), 1);
    size_in(in_.rsp, shape.slices(), shape.sms(), 1);
    out_.req_ok.assign(shape.slices(), 1);
    out_.rsp_ok.assign(shape.sms(), 1);
    name_ = std::string("lone ") + (c.replies ? "reply" : "request") + " of " + std::to_string(c.len) + ", others "
          + std::to_string(c.others_len) + ", own " + std::to_string(c.own_len) + (c.beside ? " beside it" : c.spread ? " to many" : " to one") + (c.mixed ? ", all mixed" : "")
          + (c.stopped ? ", one stopped" : "");
  }

  // Cycles from the offer to the sight of the last flit. In the first switch each
  // other input passes the packet at most once, and once more by the choice made
  // before it came; its own input first ends one packet per output. In the second
  // it stands behind what its lane already holds. Each packet of a lane there waits
  // for one of every other lane, and that is also the pace at which credits let the
  // first switch go on.
  uint32_t bound() const {
    const auto a = cfg_.unit(0), b = cfg_.unit(1);
    const uint32_t other = c_.others_len;
    uint32_t ahead = (2 * a.inputs * other + b.in_depth) / other + 2;
    uint32_t flits = ahead * b.inputs * other + c_.len
                   + (c_.stopped ? 2 : (c_.spread || c_.beside) ? a.outputs : 1) * c_.own_len;
    return latency(cfg_) + a.in_depth + flits * cfg_.link(1).flit_cycles();
  }

  void operator()(Dut& dut) {
    dut.reset();
    const uint32_t limit = this->bound();
    auto& in  = c_.replies ? in_.rsp : in_.req;
    auto& out = c_.replies ? out_.rsp : out_.req;
    uint32_t served = 0, longest = 0, late = 0;
    uint64_t total = 0, next = 600, asked = 0, now = 0, quiet = 0;
    bool waits = false, more = true;
    uint32_t stuck = c_.stopped ? 4 : 0;
    for (; quiet < 300; ++now) {
      if (more && (served == c_.packets || late != 0))
        more = false;
      if (now > 500000) {
        rep_.check(false, name_ + ": does not drain");
        break;
      }
      bool sending = false;
      for (uint32_t s = 0; s < S; ++s) {
        auto& p = src_[s];
        if (!in.valid[s]) {
          if (p.idx == p.len && more) {
            p.dst = c_.mixed ? rng_() % cfg_.row[1].ends : 0;
            p.len = c_.others_len;
            if (int(s) == c_.from) {
              if (stuck != 0) {
                --stuck;
                p.dst = 1 + D / 2;
                p.len = cfg_.max_len;
              } else if (!waits && now >= next) {
                p.dst = 0;
                p.len = c_.len;
                waits = true;
                asked = now;
              } else {
                p.dst = own_[(c_.spread || c_.beside) ? rng_() % own_.size() : 0];
                p.len = c_.own_len;
              }
            }
            p.idx = 0;
            p.seq = seq_++;
            due_[s * D + p.dst].push_back(p.seq);
          }
          if (p.idx != p.len) {
            in.flit[s] = make_flit(p.dst, s, p.idx, p.len, p.seq);
            in.valid[s] = 1;
            ++p.idx;
          }
        }
        sending |= in.valid[s];
      }
      in.out_ready[1 + D / 2] = !c_.stopped || !more;
      dut.cycle(in_, out_);
      auto& req = req_.tick(in_.req);
      auto& rsp = rsp_.tick(in_.rsp);
      rep_.check(same(out_.req, req) && same(out_.rsp, rsp), name_ + ", cycle " + std::to_string(now) + ": differs from the golden");
      for (uint32_t i = 0; i < S; ++i) {
        if (out.in_ready[i])
          in.valid[i] = 0;
      }
      for (uint32_t i = 0; i < D; ++i) {
        if (!out.valid[i] || !in.out_ready[i])
          continue;
        sending = true;
        auto& f = out.flit[i];
        auto& q = due_[(tag::src(f.data) % S) * D + i];
        bool ok = tag::dst(f.data) == i && !q.empty() && q.front() == tag::seq(f.data) && tag::idx(f.data) == dst_[i];
        rep_.check(ok, name_ + ": lost, doubled or out of order");
        dst_[i] = f.tail ? 0 : dst_[i] + 1;
        if (!f.tail || !ok)
          continue;
        q.pop_front();
        if (i == 0 && int(tag::src(f.data)) == c_.from) {
          uint32_t wait = now - asked;
          longest = std::max(longest, wait);
          total += wait;
          ++served;
          waits = false;
          next = now + 20 + rng_() % 60;
        }
      }
      if (waits && more && now - asked > 10 * limit)
        ++late;
      quiet = (more || sending || waits) ? 0 : quiet + 1;
      if (rep_.errors > 20)
        break;
    }
    for (auto& q : due_)
      rep_.check(q.empty(), name_ + ": packets lost");
    std::printf("    %-62s longest %5u%s mean %6.1f, bound %4u\n", name_.c_str(), longest, late ? "+" : " ",
                double(total) / std::max(served, 1u), limit);
    rep_.check(late == 0 && longest <= limit, name_ + ": waits longer than the design allows");
  }

private:
  struct Packet { uint32_t dst = 0, len = 0, idx = 0, seq = 0; };

  static bool same(const Net::Out& a, const Net::Out& b) {
    for (uint32_t i = 0; i < b.valid.size(); ++i) {
      if (a.valid[i] != b.valid[i] || (a.valid[i] && a.flit[i].data != b.flit[i].data))
        return false;
    }
    return a.in_ready == b.in_ready;
  }

  Lone     c_;
  NetCfg   cfg_;
  Report&  rep_;
  std::mt19937 rng_;
  uint32_t S, D;        // sources and destinations of the direction
  Net      req_, rsp_;
  In       in_;
  Out      out_;
  std::vector<Packet> src_;
  std::vector<uint32_t> own_;
  std::vector<uint32_t> dst_;       // flits of the open packet seen
  std::vector<std::deque<uint32_t>> due_;
  uint32_t seq_ = 0;
  std::string name_;
};

// What the lanes allow each SM if every SM sends all it has to one slice: a link
// shared by n of them gives each 1/n of its flits.
inline double lane_share(const Shape& s, const std::vector<uint32_t>& to) {
  std::vector<uint32_t> req(s.cpcs * s.mps * s.lanes), rsp(s.cpcs * s.mps * s.lanes), slice(s.slices());
  const NetCfg a = s.req(), b = s.rsp();
  auto pair = [&](uint32_t sm) { return (sm / s.cpc_sms * s.mps + to[sm] / s.mp_slices) * s.lanes; };
  auto req_at = [&](uint32_t sm) { return pair(sm) + a.lane(sm % s.cpc_sms, to[sm] % s.mp_slices); };
  auto rsp_at = [&](uint32_t sm) { return pair(sm) + b.lane(to[sm] % s.mp_slices, sm % s.cpc_sms); };
  for (uint32_t i = 0; i < to.size(); ++i) {
    ++req[req_at(i)];
    ++rsp[rsp_at(i)];
    ++slice[to[i]];
  }
  double worst = 1.0 / s.end_cycles();
  for (uint32_t i = 0; i < to.size(); ++i) {
    double lane = std::max(req[req_at(i)], rsp[rsp_at(i)]);
    worst = std::min({worst, 1.0 / lane / s.lane_cycles(), 1.0 / slice[to[i]] / s.end_cycles()});
  }
  return worst;
}

// The brief's table. Lines per SM and cycle; a link that needs T cycles per
// flit scales the rates by 1/T.
inline int run_all(Dut& dut, const char* only, const Shape& shape = Shape()) {
  Report rep;
  for (auto& c : {shape.req(), shape.rsp()}) {
    if (c.refused()) {
      std::printf("noc_xbar: no such network: %s\n", c.refused());
      return 1;
    }
  }
  const uint32_t SMS = shape.sms(), SLS = shape.slices(), FULL = XB_REQ_LEN > 1 ? XB_REQ_LEN - 1 : 1;
  const double end = 1.0 / shape.end_cycles();
  // Lanes with twice the rate of the SMs behind them, and as many slices as SMs.
  const double speed = double(shape.mps * shape.lanes) / shape.cpc_sms * shape.end_cycles() / shape.lane_cycles();
  const bool   whole = speed >= 2 && SLS >= SMS;
  auto wanted = [&](const char* n) { return only == nullptr || std::strstr(only, n) != nullptr; };
  auto low = [](const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); };
  auto high = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };

  std::printf("noc_xbar: %u CPCs of %u SMs, %u MPs of %u slices, %u lanes each; latency empty: requests %u, replies %u cycles; "
              "flits of %u and %u bits%s\n", shape.cpcs, shape.cpc_sms, shape.mps, shape.mp_slices, shape.lanes,
              latency(shape.req()), latency(shape.rsp()), XB_REQ_W, XB_RSP_W, (XB_REQ_W > 64 || XB_RSP_W > 64) ? "" : " (tag only)");

  Load random;
  random.name = "random slices";
  random.dst = [=](uint32_t, std::mt19937& r) { return r() % SLS; };

  if (wanted("stalls")) {
    Load l = random;
    l.max_len = XB_REQ_LEN;
    l.warm = 0;
    // The reset before the next run is one cycle long and finds it full.
    l.name = "cut off by the reset";
    l.cut = true;
    for (uint32_t k = 0; k < 8 && dut.resets_full(); ++k) {
      l.measure = 300 + k;
      Run(shape, l, 1, rep)(dut);
    }
    l.cut = false;
    l.name = "random stalls";
    l.stalls = true;
    l.measure = 6000;
    Run run(shape, l, 1, rep);
    auto r = run(dut);
    std::printf("  %-30s %.3f\n", l.name.c_str(), r.rate);
    run.print_links();
    l.name = "random stalls, one slice";
    l.dst = [=](uint32_t s, std::mt19937& r) { return (r() % 2) ? 1 : (s + r() % 3) % SLS; };
    l.measure = 4000;
    Run(shape, l, 2, rep)(dut);
  }

  if (wanted("permutation")) {
    std::vector<std::pair<std::string, std::vector<uint32_t>>> perms;
    auto add = [&](const std::string& name, std::function<uint32_t(uint32_t)> f) {
      std::vector<uint32_t> p(SMS);
      for (uint32_t i = 0; i < SMS; ++i) p[i] = f(i) % SLS;
      perms.push_back({name, p});
    };
    // Neighbours stay together in the first three: a CPC's SMs all want one MP.
    add("own slice", [](uint32_t i) { return i; });
    add("reverse", [=](uint32_t i) { return SLS - 1 - i % SLS; });
    add("half shift", [=](uint32_t i) { return i + SLS / 2; });
    add("transpose", [=](uint32_t i) { return i % shape.cpc_sms * std::max(1u, SLS / shape.cpc_sms) + i / shape.cpc_sms; });
    std::mt19937 r(7);
    for (uint32_t k = 0; k < 2; ++k) {
      std::vector<uint32_t> p(std::max(SMS, SLS));
      for (uint32_t i = 0; i < p.size(); ++i) p[i] = i;
      std::shuffle(p.begin(), p.end(), r);
      add("shuffle " + std::to_string(k), [&](uint32_t i) { return p[i]; });
    }
    for (auto& p : perms) {
      Load l;
      l.name = "permutation, " + p.first;
      l.dst = [&](uint32_t i, std::mt19937&) { return p.second[i]; };
      l.warm = 800;
      l.measure = 1500;
      auto res = Run(shape, l, 3, rep)(dut);
      double want = lane_share(shape, p.second);
      std::printf("  %-30s %.3f, slowest SM %.3f, its lanes allow %.3f\n", l.name.c_str(), res.rate, low(res.sm), want);
      rep.check(low(res.sm) >= 0.95 * want, l.name + ": slower than its lanes");
    }
  }

  if (wanted("random")) {
    auto res = Run(shape, random, 4, rep)(dut);
    std::printf("  %-30s %.3f, slowest SM %.3f\n", random.name.c_str(), res.rate, low(res.sm));
    if (whole)
      rep.check(res.rate >= 0.85 * end, "random slices below 0.85");
  }

  // Consecutive lines, as the address map spreads them: over the MPs first.
  if (wanted("streams")) {
    for (uint32_t len : {1u, FULL}) {
      for (bool step : {false, true}) {
        std::vector<uint32_t> line(SMS);
        for (uint32_t i = 0; i < SMS; ++i) line[i] = step ? 0 : i * 7919u;
        Load l = random;
        l.name = std::string(len == 1 ? "reads" : "whole-line stores") + (step ? ", streams in step" : ", streams");
        l.min_len = l.max_len = len;
        l.dst = [&](uint32_t s, std::mt19937&) {
          uint32_t n = line[s]++;
          return n % shape.mps * shape.mp_slices + n / shape.mps % shape.mp_slices;
        };
        if (len != 1)
          l.window = 1u << 20;
        auto res = Run(shape, l, 7, rep)(dut);
        double rate = (len == 1) ? res.rate : res.req_flits * SLS / SMS;
        std::printf("  %-30s %.3f, slowest SM %.3f\n", l.name.c_str(), rate, low(res.sm) * len);
      }
    }
  }

  if (wanted("stores") && XB_REQ_LEN > 1) {
    // Saturated: no window, so the switches alone set the rate.
    struct { const char* name; uint32_t least, most; } kinds[] = {
      {"whole-line stores", FULL, FULL}, {"stores of 1 to 5 flits", 1, XB_REQ_LEN}, {"stores of 5 flits", XB_REQ_LEN, XB_REQ_LEN}};
    const uint32_t open = SLS - SLS / 8;
    for (auto& k : kinds) {
      for (uint32_t still : {0u, SLS - open}) {
        Load l = random;
        l.name = std::string(k.name) + (still ? ", others still" : "");
        if (still)
          l.dst = [=](uint32_t, std::mt19937& r) { return r() % open; };
        l.min_len = k.least;
        l.max_len = k.most;
        l.window = 1u << 20;
        l.still = still;
        auto res = Run(shape, l, 5, rep)(dut);
        double rate = res.req_flits * SLS / std::min(SMS, still ? open : SLS);
        std::printf("  %-30s %.3f of the ports of %s\n", l.name.c_str(), rate, still ? "the open slices" : "the SMs");
        if (whole && !still && k.least == FULL)
          rep.check(rate >= 0.90 * end, l.name + ": below 0.90");
      }
    }
    // One SM writes to every slice while the others keep slice 0 busy.
    Load l = random;
    for (uint32_t len : {uint32_t(XB_REQ_LEN), 1u}) {
      l.name = "a writer to all, others " + std::to_string(len);
      l.dst = [=](uint32_t s, std::mt19937& r) { return (s == SMS - 1) ? r() % SLS : 0; };
      l.lens = [=](uint32_t s) { return (s == SMS - 1) ? uint32_t(XB_REQ_LEN) : len; };
      auto res = Run(shape, l, 5, rep)(dut);
      std::printf("  %-30s %.3f of its port\n", l.name.c_str(), res.sm[SMS - 1] * XB_REQ_LEN);
    }
  }

  // Every start runs twice with the same lines of each SM, without and with the stop.
  // Lines per open slice and cycle, before and after, and what the stopped slices
  // hold of the SMs' windows at the end.
  struct Twin { double before, after, held; };
  auto twin = [&](Load l, std::function<uint32_t(uint32_t, std::mt19937&)> to, uint64_t stopped, uint32_t cycles, uint32_t seed) {
    std::vector<std::mt19937> own;
    l.dst = [&](uint32_t s, std::mt19937&) { return to(s, own[s]); };
    l.measure = cycles;
    Twin t{0, 0, 0};
    for (bool stop : {false, true}) {
      own.clear();
      for (uint32_t s = 0; s < SMS; ++s) own.emplace_back(seed * 64 + s);
      l.stopped = stop ? stopped : 0;
      auto res = Run(shape, l, seed, rep)(dut);
      double sum = 0;
      for (uint32_t i = 0; i < SLS; ++i) sum += (stopped >> i & 1) ? 0 : res.slice[i];
      (stop ? t.after : t.before) = sum / (SLS - __builtin_popcountll(stopped));
      t.held = res.held;
    }
    return t;
  };
  const bool shares = shape.req().share;

  if (wanted("stop")) {
    for (uint32_t len : {1u, FULL, uint32_t(XB_REQ_LEN)}) {
      Load l = random;
      l.min_len = l.max_len = len;
      l.name = "one slice stops, " + std::to_string(len);
      // Only while the stores of the CPCs and the lanes can hold what the SMs of a CPC
      // send to one slice in that time; else they fill up with it whoever goes first.
      const uint32_t cycles = 1000, starts = 8;
      const double sent = double(cycles) * shape.end_cycles() / shape.lane_cycles() * shape.cpc_sms / SLS;
      const bool fits = sent <= double(std::min(shape.lanes, shape.cpc_sms)) * shape.req().row[1].depth;
      double loss = 0, worst = 0, held = 0;
      uint32_t over = 0;
      for (uint32_t k = 0; k < starts; ++k) {
        Twin t = twin(l, [=](uint32_t, std::mt19937& r) { return r() % SLS; }, uint64_t(1) << (k * 3 + 3) % SLS, cycles, 40 + k);
        double lost = 1 - t.after / t.before;
        loss += lost / starts;
        held += t.held / starts;
        worst = std::max(worst, lost);
        over += t.after < 0.98 * t.before * (1 - t.held);
      }
      std::printf("  %-30s the others lose %.3f, at worst %.3f; its share of the windows at the end %.3f; more than that in %u of %u starts%s\n",
                  l.name.c_str(), loss, worst, held, over, starts, fits ? "" : " (no limit: the stores cannot hold what is sent to it)");
      if (whole && fits && shares)
        rep.check(over == 0, l.name + ": costs the others more than its share of the windows");
    }
  }

  // The first SM of each CPC has one destination that stands still, or in the second
  // row all others have such ones and only the first sends to an open slice.
  if (wanted("apart") && shape.cpc_sms > 1 && shape.mp_slices > 1) {
    const uint32_t SPM = shape.mp_slices, CS = shape.cpc_sms;
    for (uint32_t len : {1u, FULL, uint32_t(XB_REQ_LEN)}) {
      Load l = random;
      l.min_len = l.max_len = len;
      l.window = 1u << 20;
      l.name = "SMs that avoid it, " + std::to_string(len);
      const uint32_t still = std::min(3u, SLS - 1);
      Twin t = twin(l, [=](uint32_t s, std::mt19937& r) { return s % CS == 0 ? still : (still + 1 + r() % (SLS - 1)) % SLS; },
                    uint64_t(1) << still, 4000, 60);
      std::printf("  %-30s %.3f lines per open slice, %.3f before\n", l.name.c_str(), t.after, t.before);
      if (shares)
        rep.check(t.after >= 0.98 * t.before, l.name + ": lose to a slice they do not use");

      l.name = "one open slice, " + std::to_string(len);
      uint64_t stopped = 0;
      for (uint32_t i = 0; i < SLS; ++i) stopped |= uint64_t(i % SPM != 0) << i;
      auto to = [=](uint32_t s, std::mt19937& r) {
        return r() % (SLS / SPM) * SPM + (s % CS == 0 ? 0 : 1 + r() % (SPM - 1));
      };
      t = twin(l, to, stopped, 4000, 61);
      std::printf("  %-30s %.3f lines per open slice, %.3f before\n", l.name.c_str(), t.after, t.before);
      if (shares)
        rep.check(t.after > 0, l.name + ": a packet for a slice that holds nothing does not start");
    }
  }

  if (wanted("lone")) {
    uint32_t seed = 9;
    auto run = [&](Lone c) { LoneRun(shape, c, seed++, rep)(dut); };
    Lone c;
    for (uint32_t others : {uint32_t(XB_REQ_LEN), 1u}) {
      for (uint32_t own : {uint32_t(XB_REQ_LEN), 2u, 1u}) {
        for (bool spread : {false, true}) {
          c.others_len = others;
          c.own_len = own;
          c.spread = spread;
          run(c);
        }
      }
    }
    // With one queue per lane the SM's own packets for that MP are in front of it, in order.
    if (shape.req().share && shape.mp_slices > 2) {
      for (bool mixed : {false, true}) {
        for (uint32_t own : {uint32_t(XB_REQ_LEN), 1u}) {
          c = Lone();
          c.beside = true;
          c.mixed = mixed;
          c.others_len = XB_REQ_LEN;
          c.own_len = own;
          run(c);
        }
      }
    }
    c = Lone();
    c.others_len = c.own_len = c.len = XB_REQ_LEN;
    for (uint32_t from : {0u, SMS / 2, SMS - 1}) {
      c.from = from;
      run(c);
    }
    c.len = 1;
    c.stopped = true;
    run(c);
    c = Lone();
    c.replies = true;
    c.others_len = c.own_len = c.len = XB_RSP_LEN;
    run(c);
    c.spread = true;
    run(c);
  }

  if (wanted("hot")) {
    for (uint32_t home : {0u, SLS - 1}) {
      Load l;
      l.name = "all to slice " + std::to_string(home);
      l.dst = [=](uint32_t, std::mt19937&) { return home; };
      l.warm = 3000;
      l.measure = 100 * SMS * shape.lane_cycles();
      auto res = Run(shape, l, 6, rep)(dut);
      double share = end / SMS;
      std::printf("  %-30s slice %.3f, SMs %.4f to %.4f, a share is %.4f\n", l.name.c_str(), res.slice[home], low(res.sm), high(res.sm), share);
      rep.check(res.slice[home] >= 0.99 * end, "the one busy slice is not busy");
      rep.check(low(res.sm) >= 0.9 * share && high(res.sm) <= 1.1 * share, "an SM is more than 10 % off its share");
    }
  }

  std::printf("noc_xbar: %lu checks, %u errors\n", rep.checks, rep.errors);
  return rep.errors ? 1 : 0;
}

} // namespace xbar_cases
