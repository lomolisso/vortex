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

// Line bench of the DLMEM endpoints: the 128-byte lines of the TMA engine's remote
// copies, offered at each SM's line port and checked where the target's ingress
// delivers them: the bytes on the local memory's DMA port, then a complete_tx of
// them on its local-memory port. It has no simulator dependency, so the RTL
// testbench and the SimX test run the same schedule and write the same latency
// rows.
//
// Checks: every line is written once, at its SM, with its address, bytes, mask and
// slot; the lines of one SM to one other SM for the same address are written in
// send order, others in any order; a complete_tx never counts a byte that is not
// written in an earlier cycle, and at the end every mbarrier has got exactly the
// bytes written under it; nothing answers a line on the reply network; every
// ingress drains.
//
// CSV rows (src,dst,op,seq,issue_cycle,done_cycle), two per line: TMA_LINE ends
// when the bytes are written, TMA_TX when the complete_tx that counts them is taken
// by the local memory. issue_cycle is the first cycle the line is offered.

#pragma once

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <list>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "sm2sm_ref.h"
#include "vx_hash.h"
#include "vx_hier.h"

// The including file provides the VX_CFG_* configuration first.

namespace rows {

static_assert(VX_CFG_NUM_CORES % VX_CFG_SOCKET_SIZE == 0, "NUM_CORES must be a multiple of SOCKET_SIZE");

constexpr uint32_t SOCKET_SIZE = VX_CFG_SOCKET_SIZE;
constexpr uint32_t NUM_SOCKETS = VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE;
constexpr uint32_t NCC         = NUM_SOCKETS * SOCKET_SIZE;
constexpr uint32_t NW          = VX_CFG_NUM_WARPS;
constexpr uint32_t WS          = 8;
constexpr uint32_t WORDS       = 128 / WS;
constexpr uint32_t LINES       = 1u << (VX_CFG_LMEM_LOG_SIZE - 7);     // of a local memory
constexpr uint32_t MBAR_TOP    = (1u << (VX_CFG_LMEM_LOG_SIZE - 3)) - 1;
constexpr uint32_t LRSP_DELAY  = 2;

struct Line {
  uint32_t src = 0;
  uint32_t seq = 0;       // per source, in send order
  uint32_t copy = 0;
  uint32_t dst = 0;
  uint32_t slot = 0;
  uint32_t addr = 0;      // in lines
  uint32_t mbar = 0;      // word address
  std::array<uint8_t, WORDS>  byteen{};
  std::array<uint64_t, WORDS> word{};
  uint64_t release = 0;
  uint64_t issue = ~0ull;
  uint64_t done = ~0ull;  // written
  uint64_t cx = ~0ull;    // counted

  uint32_t bytes() const {
    uint32_t n = 0;
    for (auto b : byteen) {
      n += __builtin_popcount(b);
    }
    return n;
  }
};

// What the bench drives in one cycle, before the clock edge.
struct In {
  std::vector<const Line*> line = std::vector<const Line*>(NCC, nullptr);
  std::vector<uint8_t>  dma_ready = std::vector<uint8_t>(NCC, 1);
  std::vector<uint8_t>  lmem_ready = std::vector<uint8_t>(NCC, 1);
  std::vector<uint8_t>  lrsp_valid = std::vector<uint8_t>(NCC, 0);
  std::vector<uint32_t> lrsp_tag = std::vector<uint32_t>(NCC, 0);
  std::vector<uint32_t> slot_valid = std::vector<uint32_t>(NCC, (NW >= 32) ? ~0u : ((1u << NW) - 1));
};

struct DmaV {
  bool     fire = false;
  uint32_t addr = 0;                     // in lines
  std::array<uint64_t, WORDS> word{};
  std::array<uint8_t, WORDS>  byteen{};
  uint32_t slot = 0;
  bool     remote = false;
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

// What the bench observes: handshakes of the cycle, then state after the edge.
struct Out {
  std::vector<uint8_t> line_fire = std::vector<uint8_t>(NCC, 0);
  std::vector<DmaV>    dma = std::vector<DmaV>(NCC);
  std::vector<LmemV>   lmem = std::vector<LmemV>(NCC);
  std::vector<uint8_t> rsp_inj = std::vector<uint8_t>(NCC, 0);
  std::vector<uint8_t> in_empty = std::vector<uint8_t>(NCC, 0);
};

class Dut {
public:
  virtual ~Dut() = default;
  virtual void cycle(const In& in, Out& out) = 0;
  // The local memory's atomic op code of an mbarrier complete_tx.
  virtual uint32_t amo_complete_tx() const = 0;
};

struct Options {
  std::string mode = "rows";   // rows (latency schedule), rows-random, rows-overtake, rows-retired
  uint32_t seed = 1;
  uint32_t copies = 0;
  uint32_t watchdog = 2000;
};

// An SM of the first GPC as a port of the network.
inline uint32_t port_of(uint32_t sm) {
  uint32_t cpcs = VX_CFG_CPCS_PER_GPC, socket = sm / SOCKET_SIZE;
  return (socket % cpcs * (NUM_SOCKETS / cpcs) + socket / cpcs) * SOCKET_SIZE + sm % SOCKET_SIZE;
}

class Bench {
public:
  Bench(Dut& dut, const Options& opts) : dut_(dut), opts_(opts), rng_(opts.seed) {
    queue_.resize(NCC);
    inflight_.resize(NCC);
    lrsp_.resize(NCC);
    open_.resize(NCC);
  }

  uint32_t run() {
    generate();
    while (n_cx_ < lines_.size() && failures_ == 0) {
      clock();
      if (cycle_ - last_progress_ > opts_.watchdog) {
        fail(strf("watchdog: no progress for %u cycles", opts_.watchdog));
      }
    }
    done_cycle_ = cycle_;
    for (int i = 0; i < 16 && failures_ == 0; ++i) {
      clock();
    }
    for (uint32_t c = 0; c < NCC && failures_ == 0; ++c) {
      if (!out_.in_empty[c]) {
        fail(strf("core %u: ingress not empty after the run", c));
      }
    }
    if (failures_ == 0 && opts_.mode == "rows-overtake") {
      check_overtaken();
    }
    return failures_;
  }

  uint64_t cycles() const { return done_cycle_; }
  size_t lines() const { return lines_.size(); }
  uint64_t compls() const { return n_compl_; }     // complete_tx requests, each for one or more lines
  uint64_t stalls() const { return n_stall_; }
  uint32_t overtaken() const { return n_overtaken_; }
  const std::string& first_failure() const { return first_failure_; }

  void write_csv(const std::string& path) const {
    std::vector<const Line*> v;
    for (auto& f : lines_) {
      v.push_back(&f);
    }
    std::sort(v.begin(), v.end(), [](const Line* a, const Line* b) {
      return std::tie(a->src, a->seq) < std::tie(b->src, b->seq);
    });
    std::ofstream ofs(path);
    ofs << "src,dst,op,seq,issue_cycle,done_cycle\n";
    for (auto* f : v) {
      ofs << f->src << "," << f->dst << ",TMA_LINE," << 2 * f->seq << "," << f->issue << "," << f->done << "\n";
      ofs << f->src << "," << f->dst << ",TMA_TX," << 2 * f->seq + 1 << "," << f->issue << "," << f->cx << "\n";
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

  uint32_t below(uint32_t n) {
    return std::uniform_int_distribution<uint32_t>(0, n - 1)(rng_);
  }

  // Line `addr` of a copy from SM s into SM d: the first and the last line of a copy
  // may be partial, and words may be missing or partial in between.
  Line& add_line(uint32_t copy, uint32_t s, uint32_t d, uint32_t addr, uint32_t mbar, uint64_t release, bool random_masks) {
    Line f;
    f.src = s;
    f.copy = copy;
    f.dst = d;
    f.slot = (copy + d) % NW;
    f.addr = addr % LINES;
    f.mbar = mbar;
    f.release = release;
    uint64_t id = lines_.size();
    for (uint32_t w = 0; w < WORDS; ++w) {
      f.byteen[w] = !random_masks ? 0xff : below(4) == 0 ? 0 : below(4) == 0 ? uint8_t(below(256)) : 0xff;
      f.word[w] = (id << 32) ^ (uint64_t(d) << 24) ^ (w * 0x0101ull) ^ 0x5a00000000001234ull;
    }
    if (f.bytes() == 0) {
      f.byteen[below(WORDS)] = 0x3c;
    }
    lines_.push_back(f);
    return lines_.back();
  }

  void add_copy(uint32_t s, uint32_t d, uint32_t addr, uint32_t n, uint32_t mbar, uint64_t release, bool random_masks) {
    uint32_t copy = n_copies_++;
    for (uint32_t i = 0; i < n; ++i) {
      add_line(copy, s, d, addr + i, mbar, release, random_masks);
    }
  }

  void generate() {
    const std::string& m = opts_.mode;
    if (m == "rows") {
      // Phase A: one copy at a time, every SM into every other, with releases far
      // enough apart that no two copies meet.
      uint64_t t = 8;
      for (uint32_t s = 0; s < NCC; ++s) {
        for (uint32_t d = 0; d < NCC; ++d) {
          if (s != d) {
            add_copy(s, d, 4 * (s * NCC + d), 3, MBAR_TOP - (s + d) % 64, t, false);
            t += 64;
          }
        }
      }
      // Phase B: every SM at once into the first and into the last one, half of them
      // under one mbarrier.
      for (uint32_t s = 0; s < NCC; ++s) {
        for (uint32_t d : {0u, NCC - 1}) {
          if (s != d) {
            add_copy(s, d, 8 * s, 6, MBAR_TOP - (s % 2 ? s : 0), t, false);
          }
        }
      }
    } else if (m == "rows-random") {
      // Few lines and few mbarriers, so that both meet.
      uint32_t n = opts_.copies ? opts_.copies : 200;
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t s = below(NCC);
        uint32_t d = (s + 1 + below(NCC - 1)) % NCC;
        add_copy(s, d, below(24), 1 + below(12), MBAR_TOP - below(3), 8 + below(16 * n / NCC), true);
      }
      dma_pct_ = 70;
      lmem_pct_ = 80;
    } else if (m == "rows-overtake") {
      this->generate_overtake();
    } else if (m == "rows-retired") {
      // The last core's slot 0 is free: the copy into it must stop the run.
      retired_core_ = NCC - 1;
      add_copy(0, NCC - 1, 64, 2, MBAR_TOP, 8, false);
      for (auto& f : lines_) {
        f.slot = 0;
      }
    } else {
      fail("unknown mode " + m);
    }
    // Each SM sends in release order.
    std::vector<Line*> order;
    for (auto& f : lines_) {
      order.push_back(&f);
    }
    std::stable_sort(order.begin(), order.end(), [](const Line* a, const Line* b) {
      return std::tie(a->src, a->release, a->copy) < std::tie(b->src, b->release, b->copy);
    });
    std::vector<uint32_t> seq(NCC, 0);
    for (auto* f : order) {
      f->seq = seq[f->src]++;
      queue_[f->src].push_back(f);
    }
  }

  // SM 0 copies a few lines at a time into the last SM while the others keep the way
  // of the copy's first line full: they send lines that hash to the same uplink into
  // the last SM's counterpart in the TPC before it, which shares every wire of that
  // way but the last. The copy's other lines take free ways.
  void generate_overtake() {
    const auto net = sm2sm_ref::built();
    if (net.cpcs < 2 || net.tpcs < 2) {
      fail("rows-overtake needs two CPCs of two TPCs");
      return;
    }
    const uint32_t victim = NCC - 1;
    const uint32_t busy   = victim - VX_CFG_CPCS_PER_GPC * SOCKET_SIZE;   // same CPC, TPC before
    const uint32_t first  = 256;
    auto way = [&](uint32_t line, uint32_t dst) {
      return vx_hash_sm2sm_path(line, port_of(dst), net.uplinks);
    };
    for (uint32_t s = 1; s < NCC; ++s) {
      if (s == victim || s == busy) {
        continue;
      }
      uint32_t copy = n_copies_++;
      for (uint32_t i = 0, line = 0; i < 64; ++line) {
        if (way(line, busy) == way(first, victim)) {
          add_line(copy, s, busy, line, MBAR_TOP - s, 8, false);
          ++i;
        }
      }
    }
    for (uint32_t i = 0; i < 8; ++i) {
      directed_.push_back(n_copies_);
      add_copy(0, victim, first + net.uplinks * i, net.uplinks, MBAR_TOP, 100 + 60 * i, false);
    }
  }

  void check_overtaken() {
    for (uint32_t copy : directed_) {
      const Line* a = nullptr;
      const Line* b = nullptr;
      for (auto& f : lines_) {
        if (f.copy == copy) {
          a = a ? a : &f;
          b = &f;
        }
      }
      n_overtaken_ += (b->done < a->done);
    }
    const bool one_way = (sm2sm_ref::built().topology == sm2sm_ref::FLAT);
    if (one_way && n_overtaken_ != 0) {
      fail(strf("the last line of %u copies overtook the first on a network with one way", n_overtaken_));
    }
    if (!one_way && n_overtaken_ == 0) {
      fail("no copy's last line overtook its first: the case does not test it");
    }
  }

  bool chance(uint32_t pct) {
    return below(100) < pct;
  }

  void clock() {
    In in;
    for (uint32_t c = 0; c < NCC; ++c) {
      auto& q = queue_[c];
      if (!q.empty() && q.front()->release <= cycle_) {
        in.line[c] = q.front();
        if (q.front()->issue == ~0ull) {
          q.front()->issue = cycle_;
        }
      }
      in.dma_ready[c] = (dma_pct_ >= 100) ? 1 : chance(dma_pct_);
      in.lmem_ready[c] = (lmem_pct_ >= 100) ? 1 : chance(lmem_pct_);
      auto& r = lrsp_[c];
      in.lrsp_valid[c] = !r.empty() && r.front().first <= cycle_;
      in.lrsp_tag[c] = in.lrsp_valid[c] ? r.front().second : 0;
      if (c == retired_core_) {
        in.slot_valid[c] &= ~1u;
      }
    }

    dut_.cycle(in, out_);

    for (uint32_t c = 0; c < NCC; ++c) {
      if (out_.line_fire[c]) {
        if (!in.line[c]) {
          fail(strf("core %u: line port fired with nothing offered", c));
          continue;
        }
        Line* f = queue_[c].front();
        queue_[c].pop_front();
        inflight_[f->dst].push_back(f);
        last_progress_ = cycle_;
      } else if (in.line[c]) {
        ++n_stall_;
      }
    }
    for (uint32_t c = 0; c < NCC; ++c) {
      if (in.lrsp_valid[c]) {
        lrsp_[c].pop_front();
      }
      if (out_.rsp_inj[c]) {
        fail(strf("core %u: a response left the ingress for a posted line", c));
      }
      // First what counts, then what is written in the same cycle.
      if (out_.lmem[c].fire) {
        check_lmem(c, out_.lmem[c]);
      }
      if (out_.dma[c].fire) {
        check_dma(c, out_.dma[c]);
      }
    }
    ++cycle_;
  }

  static bool same_bytes(const Line& f, const DmaV& d) {
    for (uint32_t w = 0; w < WORDS; ++w) {
      if (f.byteen[w] != 0 && f.word[w] != d.word[w]) {
        return false;
      }
    }
    return f.byteen == d.byteen;
  }

  void check_dma(uint32_t c, const DmaV& d) {
    auto& q = inflight_[c];
    auto it = std::find_if(q.begin(), q.end(), [&](const Line* f) {
      return f->addr == d.addr && same_bytes(*f, d);
    });
    if (it == q.end()) {
      fail(strf("core %u: DMA write of line 0x%x is none of the lines on their way", c, d.addr));
      return;
    }
    Line* f = *it;
    if (d.slot != f->slot || !d.remote) {
      fail(strf("core %u: DMA write of line 0x%x: slot %u remote %d, expected slot %u", c, d.addr, d.slot, d.remote, f->slot));
    }
    for (auto e = q.begin(); e != it; ++e) {
      if ((*e)->src == f->src && (*e)->addr == f->addr) {
        fail(strf("core %u: line 0x%x of core %u's copy %u is written before the same line of copy %u",
                  c, f->addr, f->src, f->copy, (*e)->copy));
        break;
      }
    }
    q.erase(it);
    f->done = cycle_;
    open_[c][f->mbar].push_back(f);
    last_progress_ = cycle_;
  }

  // The bytes of a complete_tx belong to whole lines, the oldest ones of its mbarrier.
  void check_lmem(uint32_t c, const LmemV& l) {
    if (l.rw || !l.amo || l.amo_op != dut_.amo_complete_tx() || l.uns || l.byteen != 0xff || l.hart != 0) {
      fail(strf("core %u: local-memory request at word 0x%x: rw %d amo %d op %u uns %d byteen 0x%x hart %u, "
                "expected a complete_tx", c, l.waddr, l.rw, l.amo, l.amo_op, l.uns, l.byteen, l.hart));
      return;
    }
    auto& q = open_[c][l.waddr];
    uint64_t left = l.data;
    while (left != 0 && !q.empty() && q.front()->bytes() <= left) {
      left -= q.front()->bytes();
      q.front()->cx = cycle_;
      q.pop_front();
      ++n_cx_;
    }
    if (l.data == 0 || left != 0) {
      fail(strf("core %u: complete_tx of %" PRIu64 " bytes at word 0x%x: %" PRIu64 " of them are not written yet",
                c, l.data, l.waddr, left));
    }
    lrsp_[c].push_back({cycle_ + LRSP_DELAY, l.tag});
    ++n_compl_;
    last_progress_ = cycle_;
  }

  Dut& dut_;
  Options opts_;
  std::mt19937 rng_;
  Out out_;
  std::deque<Line> lines_;
  std::vector<std::deque<Line*>> queue_;                      // per source
  std::vector<std::list<Line*>> inflight_;                    // per target, in send order
  std::vector<std::map<uint32_t, std::deque<Line*>>> open_;   // per target and mbarrier: written, not counted
  std::vector<std::deque<std::pair<uint64_t, uint32_t>>> lrsp_;
  std::vector<uint32_t> directed_;
  uint32_t dma_pct_ = 100;
  uint32_t lmem_pct_ = 100;
  uint32_t retired_core_ = ~0u;
  uint32_t n_copies_ = 0;
  uint64_t n_cx_ = 0;
  uint64_t n_compl_ = 0;
  uint64_t n_stall_ = 0;
  uint32_t n_overtaken_ = 0;
  uint64_t cycle_ = 0;
  uint64_t last_progress_ = 0;
  uint64_t done_cycle_ = 0;
  uint32_t failures_ = 0;
  std::string first_failure_;
};

} // namespace rows
