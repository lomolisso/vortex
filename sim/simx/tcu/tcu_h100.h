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

// WGMMA as on the H100 (VX_CFG_EXT_TCU_ENABLE): an operation of the tensor
// unit, the order of its micro-ops, and the event trace.

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "types.h"
#include "debug.h"
#include "tcu_desc_ref.h"

namespace vortex {

// An operation: one WGMMA of the four warps of a warpgroup, one warp per TCU
// block. All four warps issue the same one.
struct TcuOp {
  uint32_t wg     = 0;
  uint32_t fmt_s  = 0;
  uint32_t fmt_d  = 0;
  uint32_t esize  = 2;     // bytes of an A or B element
  bool     packed = false; // a packed f16 D
  uint32_t lg_n   = 3;     // accumulator registers
  uint64_t desc_a = 0;
  uint64_t desc_b = 0;
  uint64_t base   = 0;     // the CTA's byte offset in the shared memory

  bool operator==(const TcuOp& o) const {
    return wg == o.wg && fmt_s == o.fmt_s && fmt_d == o.fmt_d && lg_n == o.lg_n
        && desc_a == o.desc_a && desc_b == o.desc_b && base == o.base;
  }
};

// Operand-fetch events as CSV on stderr (VORTEX_TCU_CSV=1), in the format the
// RTL's trace uses, so the two request streams can be diffed line by line:
//   TCSV,cycle,unit,block,event,addr_or_step
inline bool tcu_csv_on() {
  static const bool on = [] {
    const char* p = std::getenv("VORTEX_TCU_CSV");
    return p && p[0] == '1';
  }();
  return on;
}

// block < 0 prints "-" (the shared B pieces, the sequencer).
inline void tcu_csv(uint64_t cycle, const char* unit, int32_t block, const char* event,
                    const std::string& arg) {
  if (!tcu_csv_on())
    return;
  if (block < 0)
    std::fprintf(stderr, "TCSV,%lu,%s,-,%s,%s\n", (unsigned long)cycle, unit, event, arg.c_str());
  else
    std::fprintf(stderr, "TCSV,%lu,%s,%d,%s,%s\n", (unsigned long)cycle, unit, block, event, arg.c_str());
}

// The micro-ops of an operation: k-step by k-step, in it one group of 8 columns
// after the other, and in a group the two row halves h and the two column
// parities e, so a B piece is used in four cycles in a row. Micro-op (k, j, h, e)
// computes rows 8h..8h+7 of the warp's 16 and the columns 8j + 2q + e. An f32
// accumulator has a register for each (j, h, e); a packed f16 one holds both
// parities in a register, whose halves e are written in turn after h.
namespace tcu_h100 {

constexpr uint32_t KW       = 4;   // 32-bit k-words per micro-op
constexpr uint32_t FMT_FP16 = 2;

inline uint32_t nrc(uint32_t cd_nregs) {
  return (cd_nregs == 0) ? 8 : (cd_nregs == 1) ? 16 : 32;
}

inline bool packed(uint32_t fmt_d) {
  return fmt_d == FMT_FP16;
}

constexpr uint32_t KSTEPS = 2;

struct Step {
  uint32_t k, j, h, e;
};

// 8-column groups of an operation.
inline uint32_t groups(const TcuOp& op) {
  return 1u << (op.packed ? op.lg_n - 1 : op.lg_n - 2);
}

inline uint32_t uop_count(const TcuOp& op) {
  return KSTEPS * 4 * groups(op);
}

inline Step step(const TcuOp& op, uint32_t ctr) {
  const uint32_t x = ctr & 3, g = ctr >> 2;
  Step s;
  s.j = g % groups(op);
  s.k = g / groups(op);
  s.h = op.packed ? (x & 1) : (x >> 1);
  s.e = op.packed ? (x >> 1) : (x & 1);
  return s;
}

// The accumulator register of a micro-op.
inline uint32_t acc_reg(const TcuOp& op, const Step& s) {
  return op.packed ? ((s.j << 1) | s.h) : ((s.j << 2) | (s.h << 1) | s.e);
}

} // namespace tcu_h100

} // namespace vortex
