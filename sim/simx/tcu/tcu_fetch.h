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
// a block; a B piece (k, j) serves all four. In every layout the chunks of a
// piece lie in eight different 16-byte columns of the shared memory: they
// follow each other at the swizzle's row size (16 bytes without swizzle), and
// the swizzle turns the address bits that this stride leaves out of the column
// number into column bits. A swizzled piece's chunks may lie in eight different
// rows; the read port takes one row per column and returns any piece in one
// access.
//
//   A, per block: two tiles of 4 pieces, one tile per operation under way.
//   B, shared: a ring of 16 pieces, in the order in which they are used.
//
// The four blocks compute in step, so a plain reader is enough. It reads the
// pieces of the operations in the order in which their micro-ops need them,
// each once, and runs into the next operation as far as the ring allows. Only a
// full ring stops it, and the pieces in front of a missing one have then all
// been read: the ring always empties.

#include <array>
#include <cstring>
#include "tcu_h100.h"
#include "mem/sm_sram.h"

namespace vortex {

class TcuFetch {
public:
  static constexpr uint32_t NB       = VX_CFG_NUM_TCU_BLOCKS;
  static constexpr uint32_t KW       = tcu_h100::KW;
  static constexpr uint32_t CHUNKS   = 8;
  static constexpr uint32_t OPS      = 2;    // one computes, the next one reads
  static constexpr uint32_t A_PIECES = 4;    // per operation: 2 k-steps x 2 halves
  static constexpr uint32_t B_PIECES = 16;
  static constexpr uint32_t COLS     = SmSram::RD_COLS;

  struct Perf {
    uint64_t stalls = 0;     // cycles a micro-op waited on A or B, per operand
    uint64_t hits   = 0;     // cycles B was there for a micro-op
  };

  void reset() {
    ops_.fill(Open{});
    head_ = count_ = unread_ = 0;
    for (auto& t : a_) t.fill(Buf{});
    b_.fill(Buf{});
    b_head_ = b_count_ = 0;
    k_ = n_ = 0;
    s1_ = Stage{};
    reads_ = 0;
    perf_ = Perf{};
  }

  uint32_t count() const { return count_; }   // operations under way
  bool full() const { return count_ == OPS; }

  // Takes the next operation; its first piece is picked from the next cycle.
  void start(const TcuOp& op) {
    __assert(!this->full(), "no room for an operation");
    const uint32_t i = (head_ + count_) % OPS;
    ops_.at(i) = Open{op, 0};
    for (auto& t : a_) {
      for (uint32_t p = 0; p < A_PIECES; ++p)
        t.at(i * A_PIECES + p).filled = false;
    }
    ++count_;
    ++unread_;
  }

  // The engine's cycle: the address stage sends to the array, the pick stage
  // chooses the next piece from the state at the start of the cycle, and the
  // array's reply is written (usable from the next cycle).
  void tick(SimChannel<SmSramRowRd>& req_ch, SimChannel<SmSramRowRsp>& rsp_ch, uint64_t now) {
    if (s1_.valid && !req_ch.full()) {
      this->send(req_ch, now);
      s1_.valid = false;
    }
    if (!s1_.valid)
      this->pick(now);
    if (!rsp_ch.empty()) {
      this->write(rsp_ch.peek(), now);
      rsp_ch.pop();
    }
  }

  // An operation computes: op() and step() are its next micro-op's.
  bool valid() const { return count_ != 0; }
  const TcuOp& op() const { return ops_.at(head_).op; }
  tcu_h100::Step step() const { return tcu_h100::step(this->op(), ops_.at(head_).ctr); }
  bool first() const { return ops_.at(head_).ctr == 0; }
  bool last() const { return ops_.at(head_).ctr + 1 == tcu_h100::uop_count(this->op()); }

  // Whether that micro-op has the operands of all four blocks.
  bool ready(uint64_t now) {
    if (!this->valid())
      return false;
    const auto s = this->step();
    bool a_ok = true;
    for (uint32_t b = 0; b < NB; ++b)
      a_ok &= usable(a_.at(b).at(a_slot(head_, s.k, s.h)), now);
    const bool b_ok = b_count_ != 0 && usable(b_.at(b_head_), now);
    perf_.stalls += !a_ok + !b_ok;
    perf_.hits += b_ok;
    return a_ok && b_ok;
  }

  // Block b's operand words: aw[i] for row 8h + i, bw[q] for column 8j + 2q + e.
  void words(uint32_t b, uint32_t aw[8][KW], uint32_t bw[4][KW]) const {
    const auto s = this->step();
    const auto& pa = a_.at(b).at(a_slot(head_, s.k, s.h)).data;
    const auto& pb = b_.at(b_head_).data;
    const bool mn_a = tcu_desc_ref::is_mn_major(this->op().desc_a);
    const bool mn_b = tcu_desc_ref::is_mn_major(this->op().desc_b);
    for (uint32_t kw = 0; kw < KW; ++kw) {
      for (uint32_t i = 0; i < 8; ++i)
        aw[i][kw] = word(pa, mn_a, i, kw);
      for (uint32_t q = 0; q < 4; ++q)
        bw[q][kw] = word(pb, mn_b, 2 * q + s.e, kw);
    }
  }

  // The micro-op left for the datapath, in all four blocks.
  void fired() {
    const bool last = this->last();
    if ((ops_.at(head_).ctr++ & 3) == 3) {
      b_head_ = (b_head_ + 1) % B_PIECES;
      --b_count_;
    }
    if (last) {
      head_ = (head_ + 1) % OPS;
      --count_;
    }
  }

  uint64_t reads() const { return reads_; }
  const Perf& perf() const { return perf_; }

private:
  static constexpr uint32_t ROW_BYTES = SmSram::ROW_BYTES;

  using Piece = std::array<std::array<uint8_t, 16>, CHUNKS>;

  struct Buf {
    bool     filled = false;
    uint64_t fill_cycle = 0;
    Piece    data{};
  };

  struct Open {
    TcuOp    op;
    uint32_t ctr = 0;     // next micro-op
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

  static uint32_t a_slot(uint32_t i, uint32_t k, uint32_t h) {
    return i * A_PIECES + 2 * k + h;
  }

  // A k-step's pieces in order of need: the four blocks' first halves of A and
  // the first B piece, their second halves, the other B pieces.
  void pick(uint64_t now) {
    if (unread_ == 0)
      return;
    const uint32_t i = (head_ + count_ - unread_) % OPS;
    const auto& op = ops_.at(i).op;
    const uint32_t groups = tcu_h100::groups(op);
    const uint32_t h = n_ > NB;
    const bool is_b = n_ == NB || n_ > 2 * NB;
    if (is_b) {
      if (b_count_ == B_PIECES)
        return;
      const uint32_t j = h ? n_ - 2 * NB : 0;
      const uint32_t slot = (b_head_ + b_count_) % B_PIECES;
      const bool mn = tcu_desc_ref::is_mn_major(op.desc_b);
      b_.at(slot).filled = false;
      ++b_count_;
      s1_ = Stage{true, true, 0, slot, op.desc_b, op.base, op.esize, mn ? 8 * k_ : 8 * j, mn ? j : k_};
      if (tcu_csv_on())
        tcu_csv(now, "fetch", -1, "b_pick", "k" + std::to_string(k_) + " j" + std::to_string(j));
    } else {
      const uint32_t b = n_ - h * (NB + 1);
      const bool mn = tcu_desc_ref::is_mn_major(op.desc_a);
      s1_ = Stage{true, false, b, a_slot(i, k_, h), op.desc_a, op.base, op.esize,
                  mn ? 8 * k_ : 16 * b + 8 * h, mn ? 2 * b + h : k_};
      if (tcu_csv_on())
        tcu_csv(now, "fetch", int32_t(b), "a_pick", "k" + std::to_string(k_) + " h" + std::to_string(h));
    }
    if (++n_ == 2 * NB + groups) {
      n_ = 0;
      if (++k_ == tcu_h100::KSTEPS) {
        k_ = 0;
        --unread_;
      }
    }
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
    auto& p = is_b ? b_.at(slot) : a_.at(block).at(slot);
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

  std::array<Open, OPS> ops_{};
  uint32_t head_   = 0;     // the operation that computes
  uint32_t count_  = 0;
  uint32_t unread_ = 0;     // operations with pieces to pick, the youngest ones
  uint32_t k_ = 0, n_ = 0;  // k-step and place in it of the next piece to pick
  std::array<std::array<Buf, OPS * A_PIECES>, NB> a_{};
  std::array<Buf, B_PIECES> b_{};
  uint32_t b_head_  = 0;    // the piece in use
  uint32_t b_count_ = 0;
  Stage    s1_;
  uint64_t reads_ = 0;
  Perf     perf_;
};

} // namespace vortex
