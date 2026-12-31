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

// Operand fetch of WGMMA on the H100 SM path (VX_tcu_fetch.sv).
//
// The unit of fetch is a piece: the 8 chunks of 16 bytes that 8 rows or
// columns of an operand hold in one k-step. An A piece (k, h) is private to
// a block; a B piece (k, j) serves the four warps of a warpgroup. In every
// layout the chunks of a piece lie in eight different 16-byte columns of the
// shared memory: they follow each other at the swizzle's row size (16 bytes
// without swizzle), and the swizzle turns the address bits that this stride
// leaves out of the column number into column bits. A swizzled piece's chunks
// may lie in eight different rows; the read port takes one row per column and
// returns any piece in one access.
//
//   A, per block: two tiles of 4 pieces, filled in order.
//   B, shared: 16 pieces keyed by warpgroup, instruction number, k and j. A
//      piece stays until every block has used it. Each block has a walker
//      that runs ahead of its micro-ops and allocates the pieces it does not
//      find: the leading warp's walker fetches, the others' find.
//
// A warpgroup whose warps are under way reads every piece once, in step or not:
// a leading warp waits for the slots until the last one has used them. It must
// not wait for a warp that has not come, which may need something the leading
// one does first. A block stuck on a missing piece may therefore replace
//   - a piece that it has still to use itself, which it cannot reach, and
//   - a piece that only waits for warps not under way: a warp is under way with
//     its instruction open in its block or a micro-op between issue and its
//     block, unless another warpgroup's stuck instruction stands in that block.
// The first rule serves a late warp and warpgroups that cross, the second one a
// leading warp. A piece read for a stuck block stays until that block has used
// it, so every replacement ends in an executed micro-op. A late warp reads again
// what was replaced; a free slot goes to the warpgroup's last warp first, so it
// catches up and from then on every piece is read once again.

#include <array>
#include <bitset>
#include <cstring>
#include "tcu_h100.h"
#include "mem/sm_sram.h"

namespace vortex {

class TcuFetch {
public:
  static constexpr uint32_t NB       = VX_CFG_NUM_TCU_BLOCKS;
  static constexpr uint32_t KW       = tcu_h100::KW;
  static constexpr uint32_t CHUNKS   = 8;
  static constexpr uint32_t A_TILES  = 2;
  static constexpr uint32_t A_PIECES = 4;    // per tile: 2 k-steps x 2 halves
  static constexpr uint32_t B_PIECES = 16;
  static constexpr uint32_t KSTEPS   = 2;
  // Instruction numbers of a warp. Nothing bounds how far the warps of a
  // warpgroup run apart when their blocks serve a second warpgroup, so half
  // the range must exceed any lead: 8 M WGMMAs, over half a billion cycles.
  static constexpr uint32_t SEQ_W    = 24;
  static constexpr uint32_t COLS     = SmSram::RD_COLS;

  struct Perf {
    uint64_t stalls = 0;     // cycles a micro-op waited on A or B, per operand
    uint64_t hits   = 0;     // cycles B was resident for a micro-op
  };

  void reset() {
    ctx_.fill(Ctx{});
    for (auto& t : a_) t.fill(Buf{});
    b_.fill(BBuf{});
    seq_.fill(SEQ_START);
    s1_ = Stage{};
    coming_.reset();
    reads_ = 0;
    perf_ = Perf{};
  }

  // A CTA starts on warp wid; its warps start in rank order, so nothing of the
  // warpgroup's new pieces exists when its first warp does.
  void warp_start(uint32_t wid) {
    if (wid % NB != 0)
      return;
    for (uint32_t w = wid; w < wid + NB && w < VX_CFG_NUM_WARPS; ++w)
      seq_.at(w) = SEQ_START;
    for (auto& e : b_) {
      if (e.valid && e.wg == wid / NB)
        e.used = ALL;
    }
  }

  // The warps with a tensor micro-op between issue and their block.
  using Warps = std::bitset<VX_CFG_NUM_WARPS>;
  void set_coming(const Warps& w) { coming_ = w; }

  // The engine's cycle: the address stage sends to the array, the pick stage
  // chooses the next piece from the state at the start of the cycle, and the
  // array's reply is written (usable from the next cycle).
  void tick(SimChannel<SmSramRowRd>& req_ch, SimChannel<SmSramRowRsp>& rsp_ch, uint64_t now) {
    for (auto& e : b_) {
      if (e.valid && e.used == ALL && e.buf.filled)
        e.valid = false;
    }
    if (s1_.valid && !req_ch.full()) {
      this->send(req_ch, now);
      s1_.valid = false;
    }
    this->look();
    this->walk();
    if (!s1_.valid)
      this->pick(now);
    if (!rsp_ch.empty()) {
      this->write(rsp_ch.peek(), now);
      rsp_ch.pop();
    }
  }

  // Which blocks' micro-ops have both operands. A WGMMA's first micro-op
  // opens its instruction, whose first piece is picked from the next cycle.
  std::array<bool, NB> observe(const std::array<TcuH100Obs, NB>& obs, uint64_t now) {
    std::array<bool, NB> ready{};
    bool hit = false;
    for (uint32_t b = 0; b < NB; ++b) {
      const auto& o = obs.at(b);
      if (!o.valid)
        continue;
      auto& c = ctx_.at(b);
      if (!c.active) {
        __assert(o.first, "WGMMA micro-op without its first: block " << b);
        c.active = true;
        c.wid    = o.wid;
        c.seq    = seq_.at(o.wid);
        c.desc_a = o.desc_a;
        c.desc_b = o.desc_b;
        c.base   = o.slot_base;
        c.esize  = o.esize16 ? 2 : 1;
        c.packed = o.packed;
        c.lg_n   = log2ceil(tcu_h100::nrc(o.cd_nregs));
        c.ctr    = 0;
        c.a_next = 0;
        c.walk   = 0;
        c.tile   = (c.tile + 1) % A_TILES;
        for (uint32_t p = 0; p < A_PIECES; ++p)
          a_.at(b).at(this->a_slot(c, p)) = Buf{};
        this->check_lead(c.wid);
        this->check_same_b(b);
        ++perf_.stalls;
        continue;
      }
      __assert(c.wid == o.wid && c.k() == o.step_k && c.h() == o.step_m && c.j() == (o.step_n >> 1),
               "the fetch engine lost step with block " << b);
      const bool a_ok = usable(a_.at(b).at(this->a_slot(c, c.a_piece())), now);
      const int32_t e = this->find(c, c.b_piece());
      const bool b_ok = e >= 0 && usable(b_.at(e).buf, now);
      hit |= b_ok;
      perf_.stalls += !a_ok + !b_ok;
      ready.at(b) = a_ok && b_ok;
    }
    perf_.hits += hit;
    return ready;
  }

  // The operand words of block b's micro-op: aw[i] for row 8h + i, bw[q] for
  // column 8j + 2q + e.
  void words(uint32_t b, uint32_t e, uint32_t aw[8][KW], uint32_t bw[4][KW]) const {
    const auto& c = ctx_.at(b);
    const auto& pa = a_.at(b).at(this->a_slot(c, c.a_piece())).data;
    const auto& pb = b_.at(this->find(c, c.b_piece())).buf.data;
    const bool mn_a = tcu_desc_ref::is_mn_major(c.desc_a);
    const bool mn_b = tcu_desc_ref::is_mn_major(c.desc_b);
    for (uint32_t kw = 0; kw < KW; ++kw) {
      for (uint32_t i = 0; i < 8; ++i)
        aw[i][kw] = word(pa, mn_a, i, kw);
      for (uint32_t q = 0; q < 4; ++q)
        bw[q][kw] = word(pb, mn_b, 2 * q + e, kw);
    }
  }

  // Block b's micro-op left for the datapath.
  void fired(uint32_t b) {
    auto& c = ctx_.at(b);
    if (c.b_last_use())
      b_.at(this->find(c, c.b_piece())).used |= 1u << b;
    if (++c.ctr == c.uops()) {
      c.active = false;
      seq_.at(c.wid) = (c.seq + 1) & SEQ_MASK;
    }
  }

  uint64_t reads() const { return reads_; }
  const Perf& perf() const { return perf_; }

private:
  static constexpr uint32_t ALL       = (1u << NB) - 1;
  static constexpr uint32_t SEQ_MASK  = (1u << SEQ_W) - 1;
  static constexpr uint32_t SEQ_HALF  = 1u << (SEQ_W - 1);
  static constexpr uint32_t SEQ_START = SEQ_MASK - 3; // short CTAs cross the wrap too
  static constexpr uint32_t ROW_BYTES = SmSram::ROW_BYTES;

  using Piece = std::array<std::array<uint8_t, 16>, CHUNKS>;

  struct Buf {
    bool     filled = false;
    uint64_t fill_cycle = 0;
    Piece    data{};
  };

  struct BBuf {
    bool     valid = false;
    uint32_t used  = 0;    // blocks past the piece's last use
    uint32_t wg    = 0;
    uint32_t seq   = 0;
    uint32_t piece = 0;    // k * J + j
    Buf      buf;
  };

  // A block's open instruction. ctr is the next micro-op to fire; its order
  // is tcu_h100::uop_fill's.
  struct Ctx {
    bool     active = false;
    uint32_t wid    = 0;
    uint32_t seq    = 0;
    uint64_t desc_a = 0;
    uint64_t desc_b = 0;
    uint64_t base   = 0;
    uint32_t esize  = 2;
    bool     packed = false;
    uint32_t lg_n   = 3;     // accumulator registers
    uint32_t ctr    = 0;
    uint32_t a_next = 0;     // next A piece to fetch
    uint32_t walk   = 0;     // next B piece to look for
    uint32_t tile   = 0;

    uint32_t groups() const { return 1u << (packed ? lg_n - 1 : lg_n - 2); }
    uint32_t lg_k()   const { return packed ? lg_n + 1 : lg_n; }
    uint32_t uops()   const { return KSTEPS << this->lg_k(); }
    uint32_t r()      const { return ctr & ((1u << lg_n) - 1); }
    uint32_t k()      const { return ctr >> this->lg_k(); }
    uint32_t h()      const { return packed ? (this->r() & 1) : ((this->r() >> 1) & 1); }
    uint32_t j()      const { return packed ? (this->r() >> 1) : (this->r() >> 2); }
    uint32_t a_piece() const { return 2 * this->k() + this->h(); }
    uint32_t b_piece() const { return this->k() * this->groups() + this->j(); }
    bool     b_last_use() const {
      return packed ? (((ctr >> lg_n) & 1) && (ctr & 1)) : ((ctr & 3) == 3);
    }
    // The micro-op that uses B piece p last.
    uint32_t last_use(uint32_t p) const {
      const uint32_t pk = p / this->groups(), pj = p % this->groups();
      return packed ? ((pk << (lg_n + 1)) | (1u << lg_n) | (pj << 1) | 1u)
                    : ((pk << lg_n) | (pj << 2) | 3u);
    }
  };

  // The piece whose addresses are computed.
  struct Stage {
    bool     valid = false;
    bool     is_b  = false;
    uint32_t block = 0;      // A: the block
    uint32_t slot  = 0;
    uint64_t desc  = 0;
    uint64_t base  = 0;
    uint32_t esize = 2;
    uint32_t line  = 0;      // K-major: the first row; MN-major: the first k-row
    uint32_t chunk = 0;
  };

  static bool usable(const Buf& p, uint64_t now) {
    return p.filled && p.fill_cycle < now;
  }

  static uint32_t a_slot(const Ctx& c, uint32_t piece) {
    return c.tile * A_PIECES + piece;
  }

  int32_t find(const Ctx& c, uint32_t piece) const {
    for (uint32_t i = 0; i < B_PIECES; ++i) {
      const auto& e = b_.at(i);
      if (e.valid && e.wg == c.wid / NB && e.seq == c.seq && e.piece == piece)
        return int32_t(i);
    }
    return -1;
  }

  // A lead of half the range would read as a lag. It grows by one per WGMMA.
  void check_lead(uint32_t wid) const {
    const uint32_t base = wid - wid % NB;
    for (uint32_t w = base; w < base + NB && w < VX_CFG_NUM_WARPS; ++w) {
      const uint32_t d = (seq_.at(wid) - seq_.at(w)) & SEQ_MASK;
      __assert(d != SEQ_HALF,
               "warps " << wid << " and " << w << " of a warpgroup are too many WGMMAs apart");
    }
  }

  // One block reads B for all four.
  void check_same_b(uint32_t b) const {
    const auto& c = ctx_.at(b);
    for (const auto& o : ctx_) {
      __assert(!o.active || o.wid / NB != c.wid / NB || o.seq != c.seq
               || (o.desc_b == c.desc_b && o.base == c.base && o.lg_n == c.lg_n && o.packed == c.packed),
               "warps " << o.wid << " and " << c.wid << " name different B operands in one WGMMA of a warpgroup");
    }
  }

  // The blocks already past a piece when it is read again after a replacement.
  uint32_t past_mask(const Ctx& c, uint32_t piece) const {
    uint32_t m = 0;
    for (uint32_t b = 0; b < NB; ++b) {
      const uint32_t w = (c.wid / NB) * NB + b;
      const uint32_t d = (seq_.at(w) - c.seq) & SEQ_MASK;
      if (d != 0) {
        if (d < SEQ_HALF)
          m |= 1u << b;
        continue;
      }
      const auto& o = ctx_.at(b);
      if (o.active && o.wid == w && o.ctr > c.last_use(piece))
        m |= 1u << b;
    }
    return m;
  }

  // Every block's current piece: its slot, or stuck_ if it is absent.
  void look() {
    stuck_ = reading_ = 0;
    for (uint32_t b = 0; b < NB; ++b) {
      const auto& c = ctx_.at(b);
      if (!c.active)
        continue;
      const int32_t e = this->find(c, c.b_piece());
      if (e < 0)
        stuck_ |= 1u << b;
      else
        reading_ |= 1u << e;
    }
  }

  // Some warp that still has to use the piece is under way.
  bool held(const BBuf& e) const {
    for (uint32_t b = 0; b < NB; ++b) {
      if ((e.used >> b) & 1)
        continue;
      const auto& c = ctx_.at(b);
      const uint32_t w = e.wg * NB + b;
      if (c.active && c.wid == w)
        return true;
      if (coming_.test(w) && !((stuck_ >> b) & 1))
        return true;
    }
    return false;
  }

  // The absent piece a block needs first, or -1.
  int32_t wants(uint32_t b) const {
    return ((stuck_ >> b) & 1) ? int32_t(ctx_.at(b).b_piece()) : ahead_.at(b);
  }

  // A warp of the block's warpgroup lacks an earlier piece.
  bool yields(uint32_t b) const {
    const auto& c = ctx_.at(b);
    for (uint32_t o = 0; o < NB; ++o) {
      const auto& x = ctx_.at(o);
      if (!x.active || x.wid / NB != c.wid / NB || this->wants(o) < 0)
        continue;
      const uint32_t d = (x.seq - c.seq) & SEQ_MASK;
      if (d >= SEQ_HALF || (d == 0 && this->wants(o) < this->wants(b)))
        return true;
    }
    return false;
  }

  // The slot for a new B piece of block b, or -1.
  int32_t victim(uint32_t b) const {
    for (uint32_t i = 0; i < B_PIECES; ++i) {
      if (!b_.at(i).valid)
        return this->yields(b) ? -1 : int32_t(i);
    }
    if (!((stuck_ >> b) & 1))
      return -1;
    // First what the block itself is past, then other instructions' pieces,
    // last its own instruction's.
    const auto& c = ctx_.at(b);
    int32_t best = -1;
    uint32_t best_rank = 3;
    for (uint32_t i = 0; i < B_PIECES; ++i) {
      const auto& e = b_.at(i);
      if (!e.buf.filled || ((reading_ >> i) & 1))
        continue;
      const bool used = (e.used >> b) & 1;
      if (used && this->held(e))
        continue;
      const uint32_t rank = used ? 0 : (e.wg != c.wid / NB || e.seq != c.seq) ? 1 : 2;
      if (rank < best_rank) {
        best = int32_t(i);
        best_rank = rank;
      }
    }
    return best;
  }

  // Every walker passes one present piece per cycle.
  void walk() {
    for (uint32_t b = 0; b < NB; ++b) {
      auto& c = ctx_.at(b);
      ahead_.at(b) = -1;
      if (!c.active || c.walk == KSTEPS * c.groups())
        continue;
      if (this->find(c, c.walk) >= 0)
        ++c.walk;
      else
        ahead_.at(b) = int32_t(c.walk);
    }
  }

  void pick(uint64_t now) {
    // 1. a block's current B piece that is not there
    for (uint32_t b = 0; b < NB; ++b) {
      if (!((stuck_ >> b) & 1))
        continue;
      const int32_t slot = this->victim(b);
      if (slot >= 0) {
        this->start_b(b, ctx_.at(b).b_piece(), slot, now);
        return;
      }
    }
    // 2. A of the k-step in use, first halves first
    if (this->pick_a(true, now))
      return;
    // 3. B ahead of the micro-ops
    for (uint32_t b = 0; b < NB; ++b) {
      if (ahead_.at(b) < 0 || ((stuck_ >> b) & 1))
        continue;
      const int32_t slot = this->victim(b);
      if (slot >= 0) {
        this->start_b(b, uint32_t(ahead_.at(b)), slot, now);
        return;
      }
    }
    // 4. A of the next k-step
    this->pick_a(false, now);
  }

  bool pick_a(bool in_use, uint64_t now) {
    for (uint32_t h = 0; h < 2; ++h) {
      for (uint32_t b = 0; b < NB; ++b) {
        auto& c = ctx_.at(b);
        if (!c.active || c.a_next == A_PIECES || (c.a_next & 1) != h || (c.a_next / 2 <= c.k()) != in_use)
          continue;
        const bool mn = tcu_desc_ref::is_mn_major(c.desc_a);
        const uint32_t k = c.a_next / 2;
        s1_ = Stage{true, false, b, a_slot(c, c.a_next), c.desc_a, c.base, c.esize,
                    mn ? 8 * k : 16 * b + 8 * h, mn ? 2 * b + h : k};
        if (tcu_csv_on())
          tcu_csv(now, "fetch", int32_t(b), "a_pick", "k" + std::to_string(k) + " h" + std::to_string(h));
        ++c.a_next;
        return true;
      }
    }
    return false;
  }

  void start_b(uint32_t b, uint32_t piece, uint32_t slot, uint64_t now) {
    auto& c = ctx_.at(b);
    auto& e = b_.at(slot);
    const bool replaced = e.valid;
    const uint32_t k = piece / c.groups(), j = piece % c.groups();
    const uint32_t used = this->past_mask(c, piece);
    e = BBuf{};
    e.valid = true;
    e.used  = used;
    e.wg    = c.wid / NB;
    e.seq   = c.seq;
    e.piece = piece;
    c.walk  = piece + 1;
    const bool mn = tcu_desc_ref::is_mn_major(c.desc_b);
    s1_ = Stage{true, true, b, slot, c.desc_b, c.base, c.esize, mn ? 8 * k : 8 * j, mn ? j : k};
    if (tcu_csv_on())
      tcu_csv(now, "fetch", int32_t(b), replaced ? "b_replace" : "b_pick", "k" + std::to_string(k) + " j" + std::to_string(j));
  }

  void send(SimChannel<SmSramRowRd>& req_ch, uint64_t now) {
    constexpr uint64_t lmem_mask = (uint64_t(1) << VX_CFG_LMEM_LOG_SIZE) - 1;
    const bool mn = tcu_desc_ref::is_mn_major(s1_.desc);
    SmSramRowRd rq;
    uint32_t cols = 0;
    uint64_t map = 0;
    for (uint32_t c = 0; c < CHUNKS; ++c) {
      const uint32_t rel  = tcu_desc_ref::chunk_addr(s1_.desc, mn, s1_.esize, s1_.line + c, s1_.chunk);
      const uint64_t addr = (s1_.base + (rel & tcu_desc_ref::FIELD_MASK)) & lmem_mask;
      const uint32_t col  = uint32_t(addr % ROW_BYTES) / 16;
      __assert(addr % 16 == 0, "a slot of the shared memory must be 16-byte aligned");
      cols |= 1u << col;
      rq.row.at(col) = uint32_t(addr / ROW_BYTES);
      map |= uint64_t(col) << (4 * c);
    }
    __assert(cols == (1u << COLS) - 1, "two chunks of a piece share a column of the shared memory");
    rq.tag = map | (uint64_t(s1_.is_b) << 32) | (uint64_t(s1_.block) << 33) | (uint64_t(s1_.slot) << 40);
    req_ch.send(rq, 1);
    ++reads_;
    if (tcu_csv_on())
      tcu_csv(now, "fetch", int32_t(s1_.block), "req", (s1_.is_b ? "b" : "a") + std::to_string(s1_.slot));
  }

  void write(const SmSramRowRsp& r, uint64_t now) {
    const bool     is_b  = (r.tag >> 32) & 1;
    const uint32_t block = (r.tag >> 33) & 0x3f;
    const uint32_t slot  = (r.tag >> 40) & 0xff;
    auto& p = is_b ? b_.at(slot).buf : a_.at(block).at(slot);
    for (uint32_t c = 0; c < CHUNKS; ++c) {
      std::memcpy(p.data.at(c).data(), r.data.data() + 16 * ((r.tag >> (4 * c)) & 0xf), 16);
    }
    p.filled = true;
    p.fill_cycle = now;
  }

  // Word kw (32 bits of K) of line i of a piece. K-major: chunk i is the
  // line. MN-major (16-bit): the k-rows 2kw and 2kw + 1 are chunks.
  static uint32_t word(const Piece& p, bool mn, uint32_t i, uint32_t kw) {
    uint32_t w;
    if (!mn) {
      std::memcpy(&w, p.at(i).data() + 4 * kw, 4);
      return w;
    }
    uint16_t lo, hi;
    std::memcpy(&lo, p.at(2 * kw).data() + 2 * i, 2);
    std::memcpy(&hi, p.at(2 * kw + 1).data() + 2 * i, 2);
    return uint32_t(lo) | (uint32_t(hi) << 16);
  }

  std::array<Ctx, NB> ctx_{};
  std::array<std::array<Buf, A_TILES * A_PIECES>, NB> a_{};
  std::array<BBuf, B_PIECES> b_{};
  std::array<uint32_t, VX_CFG_NUM_WARPS> seq_{};
  std::array<int32_t, NB> ahead_{};   // the absent piece a walker stands at, or -1
  uint32_t stuck_   = 0;              // blocks whose current B piece is absent
  uint32_t reading_ = 0;              // slots that hold a block's current piece
  Warps    coming_;
  Stage    s1_;
  uint64_t reads_ = 0;
  Perf     perf_;
};

} // namespace vortex
