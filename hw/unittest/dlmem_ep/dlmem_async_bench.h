// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// st.async / red.async bench of the DLMEM endpoints: async lanes, and in the order
// modes loads beside them, offered at each core's first LSU port, every one through
// the network, its own core's included, and checked where the destination's ingress
// performs them. Each request, like an instruction, has one op. It has no
// simulator dependency, so the RTL testbench and the SimX test run the same
// schedule and write the same latency rows.
//
// Checks: every lane is performed once at its destination. A reduction is its atomic
// op on the local-memory port and, in a later cycle than its response, one
// complete_tx of the lane's bytes on its mbarrier word (hart 0, all byte lanes).
// A store is, in a build with the TMA engine, a write on the local memory's DMA
// port; a complete_tx may then count several stores of one mbarrier, all written in
// earlier cycles. Without the engine it goes the way of a reduction. Nothing answers
// an async lane, the release unit counts none, and every endpoint drains. Requests of
// one core to one line of another are performed in issue order: a write on the DMA
// port only after the response of every older one, an access on the local-memory port
// only after every older one was taken.
//
// CSV rows (src,dst,op,seq,issue_cycle,done_cycle), seq numbered per source in
// schedule order of its lanes, two rows per lane: _ACC finishes when the
// destination's memory takes the access, _CX when it takes the complete_tx that
// counts it. issue_cycle is the first cycle the lane's request is offered.

#pragma once

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// The including file provides the VX_CFG_* configuration first.

namespace async {

static_assert(VX_CFG_NUM_CORES % VX_CFG_SOCKET_SIZE == 0, "NUM_CORES must be a multiple of SOCKET_SIZE");

constexpr uint32_t SOCKET_SIZE = VX_CFG_SOCKET_SIZE;
constexpr uint32_t NUM_SOCKETS = VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE;
constexpr uint32_t NCC         = NUM_SOCKETS * SOCKET_SIZE;
constexpr uint32_t NB          = VX_CFG_NUM_LSU_BLOCKS;
constexpr uint32_t NL          = VX_CFG_NUM_LSU_LANES;
constexpr uint32_t NP          = NCC * NB;
constexpr uint32_t NW          = VX_CFG_NUM_WARPS;
constexpr uint32_t LMEM_AW     = VX_CFG_LMEM_LOG_SIZE - 3;
constexpr uint32_t LINE_WORDS  = 128 / 8;
#ifdef VX_CFG_EXT_DXA_ENABLE
constexpr bool     ST_BY_DMA   = true;
#else
constexpr bool     ST_BY_DMA   = false;
#endif
constexpr uint32_t LRSP_DELAY  = 2;

constexpr uint32_t log2_up(uint32_t n) {
  uint32_t b = 0;
  while ((1u << b) < n) {
    ++b;
  }
  return b;
}
constexpr uint32_t NW_BITS = log2_up(NW);
constexpr uint32_t NT_BITS = log2_up(VX_CFG_NUM_THREADS);

// The st.async/red.async op field (funct5 of the instruction).
enum : uint8_t {
  F5_LD = 0,    // no async op: a plain load, answered to its core
  F5_ST = 1, F5_ADD = 2, F5_MIN_S = 3, F5_MAX_S = 4, F5_MIN_U = 5, F5_MAX_U = 6,
  F5_AND = 7, F5_OR = 8, F5_XOR = 9, F5_INC = 10, F5_DEC = 11
};

// The reductions a build has; only add has a 64-bit form.
inline std::vector<uint8_t> red_ops() {
  std::vector<uint8_t> v = {F5_ADD, F5_MIN_S, F5_MAX_S, F5_MIN_U, F5_MAX_U, F5_AND, F5_OR, F5_XOR};
#if VX_CFG_EXT_FPAMO_ENABLED
  v.push_back(F5_INC);
  v.push_back(F5_DEC);
#endif
  return v;
}

struct Lane {
  uint32_t src = 0;
  uint32_t req = 0;       // the request it belongs to
  uint32_t lane = 0;      // its LSU lane
  uint32_t seq = 0;       // per source, in issue order
  uint32_t dst = 0;
  uint8_t  op = F5_ST;    // funct5
  bool     red = false;   // red.async
  bool     ld = false;    // a load; neither: st.async
  bool     uns = false;   // the unsigned min/max
  bool     wide = false;  // .b64/.u64, else .b32/.u32
  uint32_t waddr = 0;     // destination word
  uint32_t mbar = 0;      // destination mbarrier word
  uint8_t  byteen = 0;
  uint64_t data = 0;
  uint32_t hart = 0;
  uint64_t issue = ~0ull;
  uint64_t acc = ~0ull;
  uint64_t acc_rsp = ~0ull;
  uint64_t cx = ~0ull;
};

struct Req {
  uint32_t src = 0;
  uint32_t mask = 0;
  uint32_t wid = 0;
  uint64_t release = 0;
  std::vector<Lane*> lanes = std::vector<Lane*>(NL, nullptr);
};

// What the bench drives in one cycle, before the clock edge: at most one
// request per core, on its first LSU port.
struct In {
  std::vector<const Req*> req = std::vector<const Req*>(NCC, nullptr);
  std::vector<uint8_t>  dma_ready = std::vector<uint8_t>(NCC, 1);
  std::vector<uint8_t>  lmem_ready = std::vector<uint8_t>(NCC, 1);
  std::vector<uint8_t>  lrsp_valid = std::vector<uint8_t>(NCC, 0);
  std::vector<uint32_t> lrsp_tag = std::vector<uint32_t>(NCC, 0);
};

struct LmemV {
  bool     fire = false;
  bool     rw = false;
  bool     amo = false;
  bool     uns = false;
  uint32_t amo_op = 0;
  uint8_t  byteen = 0;
  uint32_t waddr = 0;
  uint32_t hart = 0;
  uint32_t tag = 0;
  uint64_t data = 0;
};

struct DmaV {
  bool     fire = false;
  uint32_t words = 0;     // with a byte to write; the rest describes the last one
  uint32_t waddr = 0;
  uint8_t  byteen = 0;
  uint64_t data = 0;
};

// What the bench observes: handshakes of the cycle, then state after the edge.
struct Out {
  std::vector<uint8_t> req_fire = std::vector<uint8_t>(NCC, 0);
  std::vector<LmemV>   lmem = std::vector<LmemV>(NCC);
  std::vector<DmaV>    dma = std::vector<DmaV>(NCC);
  std::vector<uint8_t> reply = std::vector<uint8_t>(NCC, 0);     // this ingress answered somebody
  std::vector<uint8_t> counted = std::vector<uint8_t>(NCC, 0);   // this egress sent a store that is acknowledged
  std::vector<uint8_t> eg_empty = std::vector<uint8_t>(NCC, 0);
  std::vector<uint8_t> in_empty = std::vector<uint8_t>(NCC, 0);
};

class Dut {
public:
  virtual ~Dut() = default;
  virtual void cycle(const In& in, Out& out) = 0;
  // The local memory's atomic op code of a red.async op (funct5) and of an
  // mbarrier complete_tx.
  virtual uint32_t amo_code(uint8_t op) const = 0;
  virtual uint32_t amo_complete_tx() const = 0;
};

struct Options {
  // async (latency schedule), async-random, async-order (directed), async-lines (random on few lines)
  std::string mode = "async";
  uint32_t seed = 1;
  uint32_t reqs = 0;
  uint32_t watchdog = 2000;
};

inline std::vector<std::string> all_modes() {
  return {"async", "async-random", "async-order", "async-lines"};
}

class Bench {
public:
  Bench(Dut& dut, const Options& opts) : dut_(dut), opts_(opts), rng_(opts.seed) {
    queue_.resize(NCC);
    pending_.resize(NCC);
    lrsp_.resize(NCC);
    loads_to_.assign(NCC, 0);
    seq_.assign(NCC, 0);
  }

  uint32_t run() {
    generate();
    while (n_done_ < lanes_.size() && failures_ == 0) {
      clock();
      if (cycle_ - last_progress_ > opts_.watchdog) {
        fail(strf("watchdog: no progress for %u cycles", opts_.watchdog));
      }
    }
    done_cycle_ = cycle_;
    // A load is done here once its target's memory answers; its reply still has to
    // cross the network before the source's egress is empty.
    while (!drained() && failures_ == 0 && cycle_ - done_cycle_ <= opts_.watchdog) {
      clock();
    }
    // Nothing may follow.
    for (int i = 0; i < 16 && failures_ == 0; ++i) {
      clock();
    }
    for (uint32_t c = 0; c < NCC && failures_ == 0; ++c) {
      if (!out_.eg_empty[c] || !out_.in_empty[c]) {
        fail(strf("core %u: endpoints not empty after the run (egress %d ingress %d)", c, out_.eg_empty[c],
                  out_.in_empty[c]));
      }
    }
    for (auto& p : passes_) {
      if (failures_ == 0 && !(p.second->acc < p.first->acc_rsp)) {
        fail(strf("core %u: a store to word 0x%x waited for an atomic on another line, at word 0x%x", p.second->dst,
                  p.second->waddr, p.first->waddr));
      }
    }
    return failures_;
  }

  uint64_t cycles() const { return done_cycle_; }
  size_t lanes() const { return lanes_.size(); }
  uint64_t max_inflight() const { return max_inflight_; }
  const std::string& first_failure() const { return first_failure_; }

  void write_csv(const std::string& path) const {
    struct Row { uint32_t src, dst; const char* op; uint32_t seq; uint64_t issue, done; };
    std::vector<Row> rows;
    std::vector<std::vector<const Lane*>> by_src(NCC);
    for (auto& l : lanes_) {
      by_src[l.src].push_back(&l);
    }
    for (uint32_t s = 0; s < NCC; ++s) {
      auto& v = by_src[s];
      std::sort(v.begin(), v.end(), [](const Lane* a, const Lane* b) { return a->seq < b->seq; });
      for (auto* l : v) {
        rows.push_back({s, l->dst, l->red ? "RED_ASYNC_ACC" : "ST_ASYNC_ACC", 2 * l->seq, l->issue, l->acc});
        rows.push_back({s, l->dst, l->red ? "RED_ASYNC_CX" : "ST_ASYNC_CX", 2 * l->seq + 1, l->issue, l->cx});
      }
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
      return std::tie(a.src, a.seq) < std::tie(b.src, b.seq);
    });
    std::ofstream ofs(path);
    ofs << "src,dst,op,seq,issue_cycle,done_cycle\n";
    for (auto& r : rows) {
      ofs << r.src << "," << r.dst << "," << r.op << "," << r.seq << "," << r.issue << "," << r.done << "\n";
    }
  }

private:
  static std::string strf(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return buf;
  }

  void fail(const std::string& msg) {
    if (failures_ == 0) {
      first_failure_ = strf("[cycle %" PRIu64 "] ", cycle_) + msg;
      std::printf("FAIL %s\n", first_failure_.c_str());
    }
    ++failures_;
  }

  bool drained() const {
    for (uint32_t c = 0; c < NCC; ++c) {
      if (!out_.eg_empty[c] || !out_.in_empty[c]) {
        return false;
      }
    }
    return true;
  }

  uint32_t below(uint32_t n) {
    return std::uniform_int_distribution<uint32_t>(0, n - 1)(rng_);
  }

  bool chance(uint32_t pct) {
    return below(100) < pct;
  }

  // A request from core s of warp wid: its lanes' (dst, word, mbarrier, op, wide).
  void add_req(uint32_t s, uint32_t wid, uint64_t release,
               const std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint8_t, bool>>& lanes) {
    reqs_.emplace_back();
    Req& r = reqs_.back();
    r.src = s;
    r.wid = wid;
    r.release = release;
    for (uint32_t l = 0; l < lanes.size() && l < NL; ++l) {
      lanes_.emplace_back();
      Lane& x = lanes_.back();
      std::tie(x.dst, x.waddr, x.mbar, x.op, x.wide) = lanes[l];
      x.ld = (x.op == F5_LD);
      x.red = (x.op != F5_ST) && !x.ld;
      loads_to_[x.dst] += x.ld;
      x.uns = (x.op == F5_MIN_U || x.op == F5_MAX_U);
      x.src = s;
      x.req = uint32_t(reqs_.size() - 1);
      x.lane = l;
      x.waddr &= (1u << LMEM_AW) - 1;
      // Stores and reductions of one mbarrier are counted in requests of their own,
      // which look alike; separate ones tell them apart.
      x.mbar = (x.mbar & ((1u << LMEM_AW) - 2)) | uint32_t(x.red);
      uint32_t half = (x.waddr + l) & 1;
      x.byteen = x.wide ? 0xff : (half ? 0xf0 : 0x0f);
      uint64_t v = (uint64_t(s) << 48) ^ (uint64_t(lanes_.size()) << 16) ^ 0x0123456789abull;
      x.data = x.wide ? v : (half ? (v << 32) : (v & 0xffffffffull));
      x.hart = (s << (NW_BITS + NT_BITS)) | (wid << NT_BITS) | l;
      r.mask |= 1u << l;
      r.lanes[l] = &x;
    }
  }

  void generate() {
    const std::string& m = opts_.mode;
    if (m == "async") {
      // Phase A: one lane at a time, every source into every core, its own
      // included, both kinds and widths, the 32-bit reductions taking every
      // op in turn, far enough apart that none meet.
      const std::vector<uint8_t> rops = red_ops();
      uint64_t t = 8;
      uint32_t k = 0, nr = 0;
      for (uint32_t s = 0; s < NCC; ++s) {
        for (uint32_t d = 0; d < NCC; ++d, ++k) {
          bool wide = (k & 2) != 0;
          uint8_t op = !(k & 1) ? uint8_t(F5_ST) : wide ? uint8_t(F5_ADD) : rops[nr++ % rops.size()];
          add_req(s, k % NW, t, {{d, 16 * k, 1000 + 2 * k, op, wide}});
          t += 40;
        }
      }
      // Phase B: every source at once, all its lanes, into core 0 and the
      // last core, each with its own mbarrier: switches and ingress
      // slots contend. An instruction has one kind, so each request does:
      // one of each per source, in alternating order.
      for (uint32_t s = 0; s < NCC; ++s) {
        for (uint32_t i = 0; i < 2; ++i) {
          bool red = ((s & 1) != 0) != (i != 0);
          std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint8_t, bool>> v;
          for (uint32_t l = 0; l < NL; ++l) {
            uint32_t d = (l & 1) ? (NCC - 1) : 0;
            v.push_back({d, 512 + 16 * s + l, 2000 + 2 * s, red ? F5_ADD : F5_ST, (l & 2) != 0});
          }
          add_req(s, (s + i) % NW, t, v);
        }
      }
    } else if (m == "async-random") {
      const std::vector<uint8_t> rops = red_ops();
      uint32_t n = opts_.reqs ? opts_.reqs : 150;
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t s = below(NCC);
        uint32_t lanes = 1 + below(NL);
        uint8_t op = chance(40) ? rops[below(uint32_t(rops.size()))] : uint8_t(F5_ST);
        bool can_wide = (op == F5_ST || op == F5_ADD);
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint8_t, bool>> v;
        for (uint32_t l = 0; l < lanes; ++l) {
          v.push_back({below(NCC), below(1u << LMEM_AW), 2000 + 2 * below(4), op, can_wide && chance(50)});
        }
        add_req(s, below(NW), 8 + below(4 * n), v);
      }
      lmem_pct_ = 70;
      dma_pct_ = 70;
      rsp_delay_max_ = 6;
    } else if (m == "async-order") {
      // One core to one other, far apart in time, the local memory slow to answer.
      rsp_delay_min_ = rsp_delay_max_ = 20;
      uint64_t t = 8;
      uint32_t k = 0;
      for (uint32_t s = 0; s < NCC; ++s) {
        for (uint32_t hop : (NCC / 2 > 1) ? std::vector<uint32_t>{1, NCC / 2} : std::vector<uint32_t>{1}) {
          const uint32_t d = (s + hop) % NCC;
          // An atomic, a store and a load of one word in every order.
          std::vector<uint8_t> ops = {F5_LD, F5_ST, F5_ADD};
          do {
            const uint32_t w = LINE_WORDS * (k % 64) + k % LINE_WORDS;
            for (uint8_t op : ops) {
              add_req(s, k % NW, t, {{d, w, 2000 + 2 * (k % 4), op, true}});
            }
            ++k;
            t += 200;
          } while (std::next_permutation(ops.begin(), ops.end()));
          // Two lines: the atomic holds up the later store to its own, not the one to the other.
          const uint32_t w = LINE_WORDS * (k % 64);
          add_req(s, 0, t, {{d, w, 2000, F5_ADD, true}});
          Lane* atomic = &lanes_.back();
          add_req(s, 0, t, {{d, w + LINE_WORDS, 2002, F5_ST, true}});
          if (ST_BY_DMA) {
            passes_.push_back({atomic, &lanes_.back()});
          }
          add_req(s, 0, t, {{d, w + 1, 2004, F5_ST, true}});
          ++k;
          t += 200;
        }
      }
    } else if (m == "async-lines") {
      // Every core on the same two lines of the first and of the last core.
      const std::vector<uint8_t> rops = red_ops();
      uint32_t n = opts_.reqs ? opts_.reqs : 400;
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t s = below(NCC);
        uint32_t lanes = 1 + below(std::min<uint32_t>(NL, 4));
        uint8_t op = chance(30) ? uint8_t(F5_LD) : chance(50) ? rops[below(uint32_t(rops.size()))] : uint8_t(F5_ST);
        bool can_wide = (op != F5_LD) && (op == F5_ST || op == F5_ADD);
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint8_t, bool>> v;
        for (uint32_t l = 0; l < lanes; ++l) {
          uint32_t d = chance(50) ? 0 : (NCC - 1);
          if (op == F5_LD && d == s) {
            d = NCC - 1 - d;    // the core itself serves a load of its own window
          }
          v.push_back({d, below(2 * LINE_WORDS), 2000 + 2 * below(4), op, can_wide && chance(50)});
        }
        add_req(s, below(NW), 8 + i / 2, v);
      }
      lmem_pct_ = 70;
      dma_pct_ = 70;
      rsp_delay_max_ = 12;
    } else {
      fail("unknown mode " + m);
    }
    // Each core issues in release order; lanes take sequence numbers in issue order.
    std::vector<Req*> order;
    for (auto& r : reqs_) {
      order.push_back(&r);
    }
    std::stable_sort(order.begin(), order.end(), [](const Req* a, const Req* b) {
      return std::tie(a->src, a->release) < std::tie(b->src, b->release);
    });
    for (auto* r : order) {
      queue_[r->src].push_back(r);
      for (uint32_t l = 0; l < NL; ++l) {
        if (r->lanes[l]) {
          r->lanes[l]->seq = seq_[r->src]++;
        }
      }
    }
  }

  void clock() {
    In in;
    for (uint32_t c = 0; c < NCC; ++c) {
      auto& q = queue_[c];
      if (!q.empty() && q.front()->release <= cycle_) {
        in.req[c] = q.front();
        for (auto* l : q.front()->lanes) {
          if (l && l->issue == ~0ull) {
            l->issue = cycle_;
          }
        }
      }
      in.dma_ready[c] = (dma_pct_ >= 100) ? 1 : chance(dma_pct_);
      in.lmem_ready[c] = (lmem_pct_ >= 100) ? 1 : chance(lmem_pct_);
      auto& r = lrsp_[c];
      in.lrsp_valid[c] = !r.empty() && std::get<0>(r.front()) <= cycle_;
      in.lrsp_tag[c] = in.lrsp_valid[c] ? std::get<1>(r.front()) : 0;
    }

    dut_.cycle(in, out_);

    for (uint32_t c = 0; c < NCC; ++c) {
      if (out_.req_fire[c]) {
        if (!in.req[c]) {
          fail(strf("core %u: LSU port fired with nothing offered", c));
          continue;
        }
        queue_[c].pop_front();
        last_progress_ = cycle_;
      }
      if (in.lrsp_valid[c]) {
        Lane* l = std::get<2>(lrsp_[c].front());
        if (l) {
          l->acc_rsp = cycle_;
          if (l->ld) {
            ++n_done_;
            last_progress_ = cycle_;
          }
        }
        lrsp_[c].pop_front();
      }
      if (out_.counted[c]) {
        fail(strf("core %u: an async lane is counted for a release", c));
      }
      if (out_.reply[c] && loads_to_[c] == 0) {
        fail(strf("core %u: an async access is answered", c));
      }
      if (out_.lmem[c].fire) {
        check_lmem(c, out_.lmem[c]);
      }
      if (out_.dma[c].fire) {
        check_dma(c, out_.dma[c]);
      }
    }
    ++cycle_;
  }

  Lane* find_lane(uint32_t c, uint32_t waddr, uint64_t data, uint8_t byteen) {
    for (auto& l : lanes_) {
      if (!l.ld && l.dst == c && l.acc == ~0ull && l.issue != ~0ull && l.waddr == waddr && l.data == data && l.byteen == byteen) {
        return &l;
      }
    }
    return nullptr;
  }

  Lane* find_load(uint32_t c, uint32_t waddr, uint32_t hart) {
    for (auto& l : lanes_) {
      if (l.ld && l.dst == c && l.acc == ~0ull && l.issue != ~0ull && l.waddr == waddr && l.hart == hart) {
        return &l;
      }
    }
    return nullptr;
  }

  // The lanes of one request have no order among themselves.
  void check_order(const Lane& x) {
    for (auto& o : lanes_) {
      if (o.src != x.src || o.dst != x.dst || o.waddr / LINE_WORDS != x.waddr / LINE_WORDS || o.seq >= x.seq
       || o.req == x.req) {
        continue;
      }
      const bool by_dma = ST_BY_DMA && !x.red && !x.ld;
      if (o.acc == ~0ull || (by_dma && !(o.acc_rsp < cycle_))) {
        fail(strf("core %u: seq %u of core %u at word 0x%x (op %u) overtakes seq %u at word 0x%x (op %u)", x.dst, x.seq,
                  x.src, x.waddr, x.op, o.seq, o.waddr, o.op));
      }
    }
  }

  void check_dma(uint32_t c, const DmaV& d) {
    Lane* hit = (d.words == 1) ? find_lane(c, d.waddr, d.data, d.byteen) : nullptr;
    if (!hit || hit->red) {
      fail(strf("core %u: DMA write of %u words, the last at 0x%x, is no issued store's", c, d.words, d.waddr));
      return;
    }
    check_order(*hit);
    hit->acc = cycle_;
    hit->acc_rsp = cycle_;    // the port commits what it takes
    pending_[c].push_back(hit);
    last_progress_ = cycle_;
    max_inflight_ = std::max<uint64_t>(max_inflight_, pending_[c].size());
  }

  // A complete_tx of stores counts whole ones, the oldest of its mbarrier. The write
  // of this cycle is not among them yet.
  void check_stores_cx(uint32_t c, const LmemV& q) {
    uint64_t left = q.data;
    auto& v = pending_[c];
    for (auto it = v.begin(); it != v.end() && left != 0;) {
      Lane* l = *it;
      if (l->mbar != q.waddr) {
        ++it;
        continue;
      }
      uint64_t bytes = l->wide ? 8 : 4;
      if (bytes > left) {
        break;
      }
      left -= bytes;
      l->cx = cycle_;
      it = v.erase(it);
      ++n_done_;
    }
    if (q.data == 0 || left != 0 || q.rw || q.uns || q.byteen != 0xff || q.hart != 0) {
      fail(strf("core %u: complete_tx of %" PRIu64 " bytes on word 0x%x: %" PRIu64 " of them not written, "
                "rw %d uns %d byteen 0x%x hart %u", c, q.data, q.waddr, left, q.rw, q.uns, q.byteen, q.hart));
    }
    last_progress_ = cycle_;
  }

  // An access at core c must be some lane's, into c, not yet performed; a
  // complete_tx must follow the response of a performed lane's access.
  void check_lmem(uint32_t c, const LmemV& q) {
    bool is_cx = q.amo && (q.amo_op == dut_.amo_complete_tx());
    uint32_t delay = (rsp_delay_max_ > rsp_delay_min_) ? (rsp_delay_min_ + below(rsp_delay_max_ - rsp_delay_min_ + 1))
                                                       : rsp_delay_min_;
    if (is_cx && ST_BY_DMA && (q.waddr & 1) == 0) {
      check_stores_cx(c, q);
      lrsp_[c].push_back({cycle_ + delay, q.tag, nullptr});
      return;
    }
    if (is_cx) {
      Lane* hit = nullptr;
      for (auto* l : pending_[c]) {
        if (l->cx == ~0ull && l->acc_rsp != ~0ull && l->mbar == q.waddr) {
          hit = l;
          break;
        }
      }
      if (!hit) {
        fail(strf("core %u: complete_tx on word 0x%x with no performed lane awaiting it", c, q.waddr));
        return;
      }
      uint64_t bytes = hit->wide ? 8 : 4;
      if (q.rw || q.uns || q.byteen != 0xff || q.hart != 0 || q.data != bytes) {
        fail(strf("core %u: complete_tx on word 0x%x: rw %d uns %d byteen 0x%x hart %u data %" PRIu64
                  ", expected %" PRIu64 " bytes of hart 0", c, q.waddr, q.rw, q.uns, q.byteen, q.hart, q.data, bytes));
      }
      if (!(hit->acc_rsp < cycle_)) {
        fail(strf("core %u: complete_tx on word 0x%x before its access's response", c, q.waddr));
      }
      hit->cx = cycle_;
      pending_[c].erase(std::find(pending_[c].begin(), pending_[c].end(), hit));
      ++n_done_;
      last_progress_ = cycle_;
      lrsp_[c].push_back({cycle_ + delay, q.tag, nullptr});
      return;
    }
    if (!q.rw && !q.amo) {
      Lane* ld = find_load(c, q.waddr, q.hart);
      if (!ld) {
        fail(strf("core %u: load at word 0x%x of hart 0x%x is no issued one", c, q.waddr, q.hart));
        return;
      }
      check_order(*ld);
      ld->acc = cycle_;
      last_progress_ = cycle_;
      lrsp_[c].push_back({cycle_ + delay, q.tag, ld});
      return;
    }
    Lane* hit = find_lane(c, q.waddr, q.data, q.byteen);
    if (!hit) {
      fail(strf("core %u: local-memory access at word 0x%x is no issued lane's", c, q.waddr));
      return;
    }
    bool ok = hit->red ? (!q.rw && q.amo && q.amo_op == dut_.amo_code(hit->op) && q.uns == hit->uns)
                       : (q.rw && !q.amo && !ST_BY_DMA);
    if (!ok || q.hart != hit->hart) {
      fail(strf("core %u: access at word 0x%x: rw %d amo %d op %u uns %d hart 0x%x, expected %s (op %u uns %d) of"
                " hart 0x%x", c, q.waddr, q.rw, q.amo, q.amo_op, q.uns, q.hart, hit->red ? "a reduction" : "a store",
                hit->red ? dut_.amo_code(hit->op) : 0u, hit->uns, hit->hart));
    }
    check_order(*hit);
    hit->acc = cycle_;
    pending_[c].push_back(hit);
    last_progress_ = cycle_;
    lrsp_[c].push_back({cycle_ + delay, q.tag, hit});
    max_inflight_ = std::max<uint64_t>(max_inflight_, pending_[c].size());
  }

  Dut& dut_;
  Options opts_;
  std::mt19937 rng_;
  Out out_;
  std::deque<Req> reqs_;
  std::deque<Lane> lanes_;
  std::vector<std::deque<Req*>> queue_;
  std::vector<std::vector<Lane*>> pending_;
  std::vector<std::deque<std::tuple<uint64_t, uint32_t, Lane*>>> lrsp_;
  std::vector<uint32_t> seq_;
  std::vector<uint32_t> loads_to_;                    // per core, that it answers
  std::vector<std::pair<Lane*, Lane*>> passes_;       // the second is written before the first is answered
  uint32_t lmem_pct_ = 100;
  uint32_t dma_pct_ = 100;
  uint32_t rsp_delay_min_ = LRSP_DELAY;
  uint32_t rsp_delay_max_ = LRSP_DELAY;
  uint64_t n_done_ = 0;
  uint64_t max_inflight_ = 0;
  uint64_t cycle_ = 0;
  uint64_t last_progress_ = 0;
  uint64_t done_cycle_ = 0;
  uint32_t failures_ = 0;
  std::string first_failure_;
};

} // namespace async
