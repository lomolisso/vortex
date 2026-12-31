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

// Scenarios and checks of the WGMMA operand fetch, for the RTL bench
// (hw/unittest/tcu_fetch: VX_tcu_fetch and SimX's TcuFetch cycle by cycle on
// the same inputs) and for SimX alone (tests/unittest/tcu_fetch).
//
// Four blocks replay the micro-ops of WGMMA programs against a random shared
// memory. Every operand word is checked, when its micro-op leaves, against
// the element addresses of the descriptor golden.
//
//   layout   the 8 chunks of a piece lie in 8 columns, for every layout,
//            start and slot base: one access per piece is always enough
//   rate     one warpgroup, every reply latency from 1 to 8 cycles, warps 0,
//            1, 2, 40 and 200 cycles apart: cycles per WGMMA and row reads
//   late     one warp comes when the others are several WGMMAs ahead or have
//            finished: they never wait for it, and once it has caught up every
//            piece is read once again
//   crossed  two warpgroups that the blocks take in opposite order
//   long     hundreds of WGMMAs per warp, the warps of a warpgroup up to a
//            whole CTA apart
//   random   descriptors, types, warpgroup order, latency, back-pressure, CTA
//            restarts and new memory contents

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "VX_config.h"
#include "tcu_desc_ref.h"

namespace tcu_fetch_cases {

using namespace vortex;

constexpr uint32_t NB        = VX_CFG_NUM_TCU_BLOCKS;
constexpr uint32_t NUM_WG    = VX_CFG_NUM_WARPS / NB;
constexpr uint32_t LMEM_LOG  = VX_CFG_LMEM_LOG_SIZE;
constexpr uint32_t LMEM_SIZE = 1u << LMEM_LOG;
constexpr uint32_t COLS      = 8;
constexpr uint32_t ROW_BYTES = 16 * COLS;

static_assert(NB == 4 && VX_CFG_NUM_WARPS % NB == 0, "whole warpgroups of four blocks");

// Cycles from a warp's last micro-op to the first of its next WGMMA at the
// tensor unit's input, for a warp that issues them back to back: 4 to the
// commit and 29 through the front end (SimX, wgmma_h100 -s).
constexpr uint32_t FRONT_END = 33;

// The design's limits per WGMMA (m64n64k16 to fp32, m64n128k16 to fp16).
constexpr double LIMIT_F32 = 135, LIMIT_F16 = 200;

struct Op {
  bool     valid = false, first = false, packed = false, esize16 = true;
  uint32_t wid = 0, m = 0, n = 0, k = 0, cd = 0;
  uint64_t da = 0, db = 0;
  uint32_t base = 0;
};

struct Inputs {
  Op       op[NB];
  bool     req_ready = true;
  bool     rsp_valid = false;
  uint8_t  rsp_data[ROW_BYTES] = {};
  bool     start_valid = false;
  uint32_t start_wid = 0;
  bool     coming[VX_CFG_NUM_WARPS] = {}; // a micro-op between issue and its block
};

struct Req {
  bool     valid = false;
  bool     is_b = false;
  uint32_t block = 0, slot = 0;
  uint32_t col[COLS] = {};   // of each chunk
  uint32_t row[COLS] = {};   // of each column
  uint64_t tag = 0;          // the engine's own
  bool same(const Req& o) const {
    return valid == o.valid && (!valid || (is_b == o.is_b && block == o.block && slot == o.slot
        && !std::memcmp(col, o.col, sizeof(col)) && !std::memcmp(row, o.row, sizeof(row))));
  }
};

struct Outputs {
  bool     ready[NB] = {};
  uint32_t a[NB][32] = {};   // [4 * row + word]
  uint32_t b[NB][16] = {};   // [4 * lane column + word]
  Req      req;
};

// One model of the fetch engine. eval() is a cycle's combinational outputs;
// clock() ends the cycle with the micro-ops that left.
struct Engine {
  virtual ~Engine() = default;
  virtual const char* name() const = 0;
  virtual void eval(const Inputs& in, uint64_t rsp_tag, Outputs& out) = 0;
  virtual void clock(const bool fire[NB]) = 0;
};

struct Uop { uint32_t m, n, k; };

// The micro-op order of a WGMMA: the accumulator registers k-step by k-step;
// a packed f16 accumulator visits each register once per column parity.
inline std::vector<Uop> make_uops(uint32_t cd, bool packed) {
  const uint32_t lg = 3 + cd, nrc = 1u << lg;
  std::vector<Uop> u;
  for (uint32_t ctr = 0; ctr < (packed ? 4 : 2) * nrc; ++ctr) {
    const uint32_t r = ctr % nrc;
    if (packed)
      u.push_back({r & 1, 2 * (r >> 1) + ((ctr >> lg) & 1), ctr >> (lg + 1)});
    else
      u.push_back({(r >> 1) & 1, 2 * (r >> 2) + (r & 1), ctr >> lg});
  }
  return u;
}

struct Instr {
  uint64_t da = 0, db = 0;
  bool     e16 = true, packed = false;
  uint32_t cd = 2;
  std::vector<Uop> uops;
  uint32_t pieces() const { return 16 + 2 * (packed ? (4u << cd) : (2u << cd)); }
};

struct Cta {
  uint32_t base = 0;
  std::vector<Instr> prog;
};

struct Run {
  std::vector<Cta> ctas[NUM_WG];        // run one after the other on their warpgroup
  uint64_t start[NB] = {};              // first cycle of each block
  int      prefer[NB] = {-1, -1, -1, -1}; // the warpgroup a block takes when it can
  uint32_t gap = FRONT_END;
  uint32_t issue_ahead = ~0u;           // a warp's first micro-op leaves issue so long before it is at its block
  uint32_t late = 0;                    // these blocks start warpgroup 0 when
  uint32_t late_after = 0;              // the others have finished so many WGMMAs
  uint32_t lat_min = 2, lat_max = 2;
  bool     random = false;              // back-pressure, bubbles, warpgroup order
};

struct Result {
  std::vector<uint64_t> done[NB];       // cycle each WGMMA's last micro-op left
  uint64_t reads = 0;
  uint32_t in_flight = 0;               // most reads waiting for their reply
  uint32_t lead = 0;                    // most WGMMAs between two warps of a warpgroup
};

class Bench {
public:
  Bench(std::vector<Engine*> engines, uint64_t seed) : engines_(std::move(engines)), rng_(seed), lmem_(LMEM_SIZE) {
    this->fill_lmem();
  }

  int run_all(uint32_t phases) {
    this->layouts();
    this->rates();
    this->late();
    this->crossed();
    this->long_cta();
    this->random(phases);
    this->finish();
    std::printf("%s (%lu checks, %lu errors, %lu cycles, %lu micro-ops, %lu words)\n", errors_ ? "FAILED!" : "PASSED!",
                (unsigned long)checks_, (unsigned long)errors_, (unsigned long)cycle_, (unsigned long)fires_,
                (unsigned long)words_);
    return errors_ ? 1 : 0;
  }

private:
  uint32_t rnd(uint32_t n) { return uint32_t(rng_() % n); }

  void fill_lmem() {
    for (auto& b : lmem_) b = uint8_t(rng_());
  }

  void expect(bool ok, const std::string& what) {
    ++checks_;
    if (ok) return;
    if (errors_++ < 20)
      std::printf("ERROR: %s\n", what.c_str());
  }

  // ---- golden ----

  // Negative controls: deliberately wrong goldens that must disagree with the
  // operands somewhere, so a check that compares nothing cannot pass.
  enum { NEG_NONE = 0, NEG_NO_SWIZZLE, NEG_NO_BASE, NEG_MAJOR, NEG_ROW, NEG_COUNT };

  static uint32_t elem(uint64_t desc, uint32_t base, uint32_t esize, uint32_t mn, uint32_t k, int neg) {
    bool major = tcu_desc_ref::is_mn_major(desc);
    if (neg == NEG_MAJOR) major = !major;
    if (neg == NEG_ROW) mn ^= 1;
    if (neg == NEG_NO_BASE) base = 0;
    const uint32_t rel = (neg == NEG_NO_SWIZZLE)
        ? tcu_desc_ref::linear_addr(tcu_desc_ref::decode(desc), major, esize, mn, k)
        : tcu_desc_ref::operand_addr(desc, major, esize, mn, k);
    return (base + rel) & (LMEM_SIZE - 1);
  }

  uint32_t golden(uint64_t desc, uint32_t base, bool e16, uint32_t mn, uint32_t kstep, uint32_t kw, int neg = NEG_NONE) const {
    const uint32_t esize = e16 ? 2 : 1, per = 4 / esize;
    uint32_t w = 0;
    for (uint32_t t = 0; t < per; ++t) {
      const uint32_t a = elem(desc, base, esize, mn, (kstep * 4 + kw) * per + t, neg);
      for (uint32_t i = 0; i < esize; ++i)
        w |= uint32_t(lmem_[(a + i) & (LMEM_SIZE - 1)]) << (8 * (t * esize + i));
    }
    return w;
  }

  void check_word(const Engine& e, char op, uint32_t b, uint64_t desc, uint32_t base, bool e16, uint32_t mn,
                  uint32_t kstep, uint32_t kw, uint32_t got) {
    const uint32_t exp = this->golden(desc, base, e16, mn, kstep, kw);
    ++words_;
    if (got != exp) {
      char msg[256];
      std::snprintf(msg, sizeof(msg), "%s: %c of block %u, line %u, k-step %u, word %u: got %08x, expected %08x (desc %016llx, base %x)",
                    e.name(), op, b, mn, kstep, kw, got, exp, (unsigned long long)desc, base);
      this->expect(false, msg);
    }
    if (&e != engines_.front())
      return;
    for (int n = 1; n < NEG_COUNT; ++n) {
      if ((n == NEG_MAJOR && !e16) || (n == NEG_NO_SWIZZLE && (desc >> 62) == 0))
        continue;
      neg_[n] += this->golden(desc, base, e16, mn, kstep, kw, n) != got;
    }
  }

  // ---- the clock loop ----

  struct Block {
    int      wg = -1;
    size_t   ui = 0;
    uint32_t wait = 0;
    struct { size_t cta = 0, ii = 0; } pos[NUM_WG];
  };
  struct Reply { uint64_t at; uint8_t data[ROW_BYTES]; std::vector<uint64_t> tags; };

  Result run(const Run& r) {
    Result res;
    Block blk[NB];
    std::deque<Reply> replies;
    std::vector<Outputs> out(engines_.size());
    // Per warpgroup, the CTA that runs and how many of its warps have started.
    size_t   cta[NUM_WG] = {};
    uint32_t started[NUM_WG] = {};
    const uint64_t t0 = cycle_;
    uint64_t last_fire = cycle_, last_at = 0;
    for (uint32_t b = 0; b < NB; ++b)
      blk[b].wait = uint32_t(r.start[b]);

    for (;; ++cycle_) {
      Inputs in;
      // CTA starts, one warp per cycle in rank order.
      bool work = false;
      for (uint32_t g = 0; g < NUM_WG; ++g) {
        if (cta[g] < r.ctas[g].size() && started[g] == NB) {
          bool over = true;
          for (auto& k : blk) over &= k.pos[g].cta > cta[g];
          if (over) { ++cta[g]; started[g] = 0; }
        }
        if (cta[g] == r.ctas[g].size())
          continue;
        work = true;
        if (started[g] < NB && !in.start_valid) {
          in.start_valid = true;
          in.start_wid = g * NB + started[g];
        }
      }
      if (!work && replies.empty())
        break;
      if (cycle_ - last_fire > 20000) {
        this->expect(false, "no micro-op left for 20000 cycles");
        std::exit(1);
      }

      size_t least_done = ~size_t(0);
      for (uint32_t b = 0; b < NB; ++b) {
        if (!((r.late >> b) & 1)) least_done = std::min(least_done, res.done[b].size());
      }
      for (uint32_t b = 0; b < NB; ++b) {
        auto& k = blk[b];
        if (((r.late >> b) & 1) && least_done < r.late_after) continue;
        for (uint32_t g = 0; g < NUM_WG; ++g) {
          const bool runs = cta[g] < r.ctas[g].size() && started[g] == NB && k.pos[g].cta == cta[g];
          in.coming[g * NB + b] = runs && (r.random ? this->rnd(2) != 0 : k.wg == int(g) || k.wait < r.issue_ahead);
        }
        if (k.wait > 0) { --k.wait; continue; }
        if (k.wg < 0) {
          uint32_t can = 0;
          for (uint32_t g = 0; g < NUM_WG; ++g)
            can |= uint32_t(cta[g] < r.ctas[g].size() && started[g] == NB && k.pos[g].cta == cta[g]) << g;
          if (can == 0) continue;
          if (r.prefer[b] >= 0 && ((can >> r.prefer[b]) & 1)) {
            k.wg = r.prefer[b];
          } else {
            uint32_t g = r.random ? this->rnd(NUM_WG) : 0;
            while (!((can >> g) & 1)) g = (g + 1) % NUM_WG;
            k.wg = int(g);
          }
          k.ui = 0;
        }
        const auto& c = r.ctas[k.wg][cta[k.wg]];
        const auto& i = c.prog[k.pos[k.wg].ii];
        const auto& u = i.uops[k.ui];
        auto& o = in.op[b];
        o.valid = true; o.first = (k.ui == 0); o.packed = i.packed; o.esize16 = i.e16;
        o.wid = k.wg * NB + b; o.m = u.m; o.n = u.n; o.k = u.k; o.cd = i.cd;
        o.da = i.da; o.db = i.db; o.base = c.base;
      }
      in.req_ready = !r.random || this->rnd(4) != 0;
      in.rsp_valid = !replies.empty() && replies.front().at <= cycle_;
      if (in.rsp_valid)
        std::memcpy(in.rsp_data, replies.front().data, ROW_BYTES);
      else
        for (auto& d : in.rsp_data) d = 0xa5;

      for (size_t e = 0; e < engines_.size(); ++e) {
        out[e] = Outputs{};
        engines_[e]->eval(in, in.rsp_valid ? replies.front().tags[e] : 0, out[e]);
      }
      if (in.rsp_valid)
        replies.pop_front();

      const auto& ref = out.front();
      for (size_t e = 1; e < engines_.size(); ++e) {
        bool same = ref.req.same(out[e].req);
        for (uint32_t b = 0; b < NB; ++b)
          same &= !in.op[b].valid || ref.ready[b] == out[e].ready[b];
        ++checks_;
        if (!same) {
          this->diverged(ref, out[e], *engines_[e], cycle_ - t0);
          std::exit(1);
        }
      }

      if (ref.req.valid && in.req_ready) {
        Reply p;
        p.at = std::max(cycle_ + r.lat_min + this->rnd(r.lat_max - r.lat_min + 1), last_at + 1);
        last_at = p.at;
        for (uint32_t c = 0; c < COLS; ++c)
          std::memcpy(p.data + 16 * c, &lmem_[ref.req.row[c] * ROW_BYTES + 16 * c], 16);
        for (auto& o : out) p.tags.push_back(o.req.tag);
        replies.push_back(p);
        ++res.reads;
        res.in_flight = std::max<uint32_t>(res.in_flight, uint32_t(replies.size()));
      }

      bool fire[NB] = {};
      for (uint32_t b = 0; b < NB; ++b) {
        auto& k = blk[b];
        const auto& o = in.op[b];
        if (!o.valid || !ref.ready[b] || (r.random && this->rnd(8) == 0))
          continue;
        fire[b] = true;
        ++fires_;
        last_fire = cycle_;
        for (size_t e = 0; e < engines_.size(); ++e) {
          for (uint32_t kw = 0; kw < 4; ++kw) {
            for (uint32_t i = 0; i < 8; ++i)
              this->check_word(*engines_[e], 'A', b, o.da, o.base, o.esize16, 16 * b + 8 * o.m + i, o.k, kw, out[e].a[b][4 * i + kw]);
            for (uint32_t q = 0; q < 4; ++q)
              this->check_word(*engines_[e], 'B', b, o.db, o.base, o.esize16, 8 * (o.n >> 1) + 2 * q + (o.n & 1), o.k, kw, out[e].b[b][4 * q + kw]);
          }
        }
        this->cover('A', o.da, o.esize16);
        this->cover('B', o.db, o.esize16);
        const auto& c = r.ctas[k.wg][cta[k.wg]];
        auto& pos = k.pos[k.wg];
        if (++k.ui == c.prog[pos.ii].uops.size()) {
          res.done[b].push_back(cycle_ - t0);
          ++pos.ii;
          for (const auto& o : blk) {
            const auto& p = o.pos[k.wg];
            if (p.cta == pos.cta && p.ii < pos.ii) res.lead = std::max(res.lead, uint32_t(pos.ii - p.ii));
          }
          if (pos.ii == c.prog.size()) { pos.ii = 0; ++pos.cta; }
          k.wg = -1;
          k.wait = r.random ? this->rnd(4) : r.gap - 1;
        } else if (r.random) {
          k.wait = this->rnd(6) == 0;
        }
      }
      if (in.start_valid)
        ++started[in.start_wid / NB];
      for (auto* e : engines_)
        e->clock(fire);
    }
    return res;
  }

  void diverged(const Outputs& a, const Outputs& b, const Engine& eb, uint64_t t) {
    this->expect(false, std::string(engines_.front()->name()) + " and " + eb.name() + " differ in cycle " + std::to_string(t) + " of the run");
    for (auto* o : {&a, &b}) {
      std::printf("  ready %d%d%d%d, request %d: %c%u of block %u, columns", o->ready[0], o->ready[1], o->ready[2], o->ready[3],
                  o->req.valid, o->req.is_b ? 'b' : 'a', o->req.slot, o->req.block);
      for (auto c : o->req.col) std::printf(" %u", c);
      std::printf(", rows");
      for (auto c : o->req.row) std::printf(" %x", c);
      std::printf("\n");
    }
  }

  // ---- scenarios ----

  // A piece's chunks take all 8 columns in every layout a descriptor can
  // name. The columns depend on the address bits below 1 KB only.
  void layouts() {
    uint64_t bad = 0, n = 0;
    for (uint32_t layout = 0; layout < 4; ++layout)
      for (uint32_t mn = 0; mn < 2; ++mn)
        for (uint32_t start = 0; start < 2048; start += 16)
          for (uint32_t base = 0; base < ROW_BYTES; base += 16) {
            const uint64_t d = tcu_desc_ref::encode(start, 0, 0, layout, mn != 0);
            uint32_t cols = 0;
            for (uint32_t c = 0; c < COLS; ++c)
              cols |= 1u << (((base + tcu_desc_ref::chunk_addr(d, mn != 0, 2, c, 0)) / 16) % COLS);
            ++n;
            bad += cols != (1u << COLS) - 1;
          }
    std::printf("layout: %lu pieces, %lu that need more than one access\n", (unsigned long)n, (unsigned long)bad);
    this->expect(bad == 0, "a layout needs more than one access per piece");
  }

  // Canonical 128-byte swizzled K-major operands, a new pair per WGMMA.
  std::vector<Instr> stream(uint32_t n, bool packed, uint32_t cd = 2) {
    std::vector<Instr> v;
    for (uint32_t i = 0; i < n; ++i) {
      Instr x;
      x.packed = packed;
      x.cd = cd;
      x.da = tcu_desc_ref::encode(16 * (i % 4), 0, 1024, tcu_desc_ref::LAYOUT_128B);
      x.db = tcu_desc_ref::encode(0x8000 + 16 * (i % 4), 0, 1024, tcu_desc_ref::LAYOUT_128B);
      x.uops = make_uops(x.cd, packed);
      v.push_back(x);
    }
    return v;
  }

  void rates() {
    constexpr uint32_t N = 24, WARM = 8;
    for (int packed = 0; packed < 2; ++packed) {
      const double limit = packed ? LIMIT_F16 : LIMIT_F32;
      const uint32_t pieces = packed ? 48 : 32;
      for (uint32_t gap : {FRONT_END, 1u}) {
        for (uint32_t skew : {0u, 1u, 2u, 40u, 200u}) {
          std::printf("rate: %s, %2u cycles between WGMMAs, warps %3u apart:", packed ? "f16" : "f32", gap, skew);
          for (uint32_t lat = 1; lat <= 8; ++lat) {
            Run r;
            r.ctas[0].push_back({0x10000, this->stream(N, packed)});
            r.gap = gap;
            r.lat_min = r.lat_max = lat;
            for (uint32_t b = 0; b < NB; ++b) r.start[b] = 8 + b * skew;
            const auto res = this->run(r);
            double worst = 0;
            for (auto& d : res.done)
              worst = std::max(worst, double(d.at(N - 1) - d.at(WARM)) / (N - 1 - WARM));
            std::printf(" %.1f", worst);
            const std::string what = std::string(packed ? "f16" : "f32") + " gap " + std::to_string(gap) + " skew "
                                   + std::to_string(skew) + " latency " + std::to_string(lat);
            this->expect(worst <= limit, what + ": " + std::to_string(worst) + " cycles per WGMMA");
            this->expect(res.reads == N * pieces, what + ": " + std::to_string(res.reads) + " row reads for " + std::to_string(N) + " WGMMAs");
            if (lat == 8)
              this->expect(res.in_flight >= 4, what + ": only " + std::to_string(res.in_flight) + " reads in flight");
          }
          std::printf(" cycles at latency 1-8\n");
        }
      }
    }
  }

  // Three warps must run without the fourth, whose first WGMMA may wait for
  // something that they do after theirs.
  void late() {
    constexpr uint32_t N = 16, MORE = 8;  // the start and the end of both runs are the same
    for (uint32_t cd : {2u, 0u}) {
      for (int packed = 0; packed < 2; ++packed) {
        for (uint32_t after : {1u, 4u, N}) {
          for (uint32_t b : {0u, 3u}) {
            uint64_t reads[2];
            uint32_t pieces = 0;
            for (int more = 0; more < 2; ++more) {
              const uint32_t n = N + more * MORE;
              Run r;
              r.ctas[0].push_back({0x10000, this->stream(n, packed, cd)});
              r.late = 1u << b;
              r.late_after = after == N ? n : after;
              reads[more] = this->run(r).reads;
              pieces = r.ctas[0].front().prog.front().pieces() - 16;
            }
            const double tail = double(reads[1] - reads[0]) / MORE;
            const std::string what = std::string(packed ? "f16" : "f32") + " cd " + std::to_string(cd) + " warp "
                                   + std::to_string(b) + " " + std::to_string(after) + " WGMMAs late";
            std::printf("late: %s: %lu row reads for %u pieces, %.1f per WGMMA in steady state\n", what.c_str(),
                        (unsigned long)reads[0], N * (pieces + 16), tail);
            // Alone, the late warp reads every B piece again.
            this->expect(tail == pieces + 16 + (after < N ? 0 : pieces), what + ": reads per WGMMA");
          }
        }
      }
    }
  }

  // Blocks 0 and 1 take warpgroup 0's long WGMMAs first, 2 and 3 warpgroup
  // 1's: each half fills the B buffer with pieces the other half has not
  // reached. Progress needs replacement, which costs repeated reads.
  void crossed() {
    if (NUM_WG < 2) {
      std::printf("crossed: needs two warpgroups, not run\n");
      return;
    }
    Run r;
    uint64_t least = 0;
    for (uint32_t g = 0; g < 2; ++g) {
      r.ctas[g].push_back({0x10000 + 0x8000 * g, this->stream(6, true)});
      least += 6 * 48;
    }
    for (uint32_t b = 0; b < NB; ++b) { r.prefer[b] = b / 2; r.start[b] = 16; }
    const auto res = this->run(r);
    std::printf("crossed: %lu row reads, %lu without replacement\n", (unsigned long)res.reads, (unsigned long)least);
    this->expect(res.reads > least, "the crossed warpgroups never needed a replacement");
  }

  // Hundreds of WGMMAs per warp: once with the blocks picking warpgroups at
  // random, once crossed, where warps of a warpgroup run a whole CTA apart.
  void long_cta() {
    constexpr uint32_t N = 200;
    for (int cross = 0; cross < (NUM_WG < 2 ? 1 : 2); ++cross) {
      Run r;
      r.random = true;
      r.lat_max = 8;
      uint64_t least = 0;
      for (uint32_t g = 0; g < NUM_WG; ++g) {
        Cta cta;
        cta.base = 0x400 * g;
        for (uint32_t n = 0; n < N; ++n) {
          cta.prog.push_back(this->rand_instr(0));
          least += cta.prog.back().pieces();
        }
        r.ctas[g].push_back(cta);
      }
      for (uint32_t b = 0; b < NB; ++b) {
        r.start[b] = cross ? 16 : 50 * b;
        if (cross) r.prefer[b] = b / 2;
      }
      const auto res = this->run(r);
      std::printf("long%s: %u WGMMAs per warp, warps up to %u apart, %lu row reads, %lu without replacement\n",
                  cross ? " crossed" : "", N, res.lead, (unsigned long)res.reads, (unsigned long)least);
      this->expect(res.reads >= least, "long: fewer row reads than pieces");
      this->expect(!cross || res.lead > 100, "long crossed: the warps of a warpgroup stayed together");
    }
  }

  Instr rand_instr(uint32_t cd) {
    Instr i;
    i.e16 = this->rnd(4) != 0;
    i.packed = i.e16 && this->rnd(2);
    i.cd = cd;
    i.da = this->rand_desc(i.e16 && this->rnd(2));
    i.db = this->rand_desc(i.e16 && this->rnd(2));
    i.uops = make_uops(i.cd, i.packed);
    return i;
  }

  // A random descriptor; half the strides are canonical, the rest anywhere in
  // the 14-bit field.
  uint64_t rand_desc(bool mn) {
    const uint32_t layout = this->rnd(4), w = tcu_desc_ref::swizzle_chunks(layout);
    uint32_t lbo = this->rnd(1u << 14) * 16, sbo = this->rnd(1u << 14) * 16;
    if (this->rnd(2)) {
      sbo = 128 * w * (1 + this->rnd(4));
      lbo = mn ? 128 * w * (1 + this->rnd(8)) : 128 * (1 + this->rnd(32));
    }
    return tcu_desc_ref::encode(this->rnd(1u << 14) * 16, lbo, sbo, layout, mn);
  }

  void random(uint32_t phases) {
    uint64_t reads = 0, least = 0;
    for (uint32_t p = 0; p < phases && errors_ == 0; ++p) {
      Run r;
      r.random = true;
      r.lat_max = 1 + this->rnd(8);
      r.lat_min = 1 + this->rnd(r.lat_max);
      const uint32_t groups = 1 + this->rnd(NUM_WG);
      for (uint32_t g = 0; g < groups; ++g) {
        for (uint32_t c = 1 + this->rnd(3); c > 0; --c) {
          Cta cta;
          cta.base = this->rnd(4) ? this->rnd(LMEM_SIZE >> 10) << 10 : this->rnd(LMEM_SIZE >> 4) << 4;
          for (uint32_t n = 1 + this->rnd(4); n > 0; --n) {
            cta.prog.push_back(this->rand_instr(this->rnd(3)));
            least += cta.prog.back().pieces();
          }
          r.ctas[g].push_back(cta);
        }
      }
      for (auto& s : r.start) s = this->rnd(2) ? this->rnd(8) : this->rnd(300);
      reads += this->run(r).reads;
      this->fill_lmem();
    }
    std::printf("random: %u phases, %lu row reads, %lu without replacement\n", phases, (unsigned long)reads, (unsigned long)least);
    this->expect(reads >= least, "fewer row reads than pieces");
  }

  void cover(char op, uint64_t desc, bool e16) {
    char key[32];
    std::snprintf(key, sizeof(key), "%c-L%d-%s-e%d", op, int(desc >> 62), tcu_desc_ref::is_mn_major(desc) ? "mn" : "k", e16 ? 16 : 8);
    ++cover_[key];
  }

  void finish() {
    for (char op : {'A', 'B'})
      for (int l = 0; l < 4; ++l)
        for (const char* t : {"k-e16", "k-e8", "mn-e16"}) {
          const std::string key = std::string(1, op) + "-L" + std::to_string(l) + "-" + t;
          this->expect(cover_[key] != 0, "coverage: " + key + " not exercised");
        }
    static const char* const name[NEG_COUNT] = {"", "swizzle dropped", "slot base dropped", "major flipped", "line off by one"};
    for (int n = 1; n < NEG_COUNT; ++n)
      this->expect(neg_[n] != 0, std::string("negative control never caught: ") + name[n]);
  }

  std::vector<Engine*> engines_;
  std::mt19937_64      rng_;
  std::vector<uint8_t> lmem_;
  std::map<std::string, uint64_t> cover_;
  uint64_t neg_[NEG_COUNT] = {};
  uint64_t cycle_ = 0, fires_ = 0, words_ = 0, checks_ = 0, errors_ = 0;
};

inline int main_args(int argc, char** argv, std::vector<Engine*> engines) {
  uint64_t seed = 1;
  uint32_t phases = 60;
  for (int i = 1; i < argc; ++i) {
    if (!std::strncmp(argv[i], "--seed=", 7)) seed = std::strtoull(argv[i] + 7, nullptr, 0);
    else if (!std::strncmp(argv[i], "--phases=", 9)) phases = std::strtoul(argv[i] + 9, nullptr, 0);
  }
  std::printf("tcu_fetch: seed %lu, %u warpgroups, models:", (unsigned long)seed, NUM_WG);
  for (auto* e : engines) std::printf(" %s", e->name());
  std::printf("\n");
  return Bench(std::move(engines), seed).run_all(phases);
}

} // namespace tcu_fetch_cases
