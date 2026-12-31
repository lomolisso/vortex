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

// WGMMA as on the H100 (VX_CFG_EXT_TCU_ENABLE): what a block shows the operand
// fetch (tcu_fetch.h) of a micro-op, the event trace, and the micro-op order.

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "types.h"
#include "instr.h"
#include "debug.h"
#include "tcu_desc_ref.h"
#include <vx_fe_isa.h>

namespace vortex {

// A WGMMA compute micro-op at a TCU block's input in one cycle, as the
// operand fetch sees it, with the block's slot base.
struct TcuH100Obs {
  bool     valid    = false;
  bool     first    = false;
  bool     a_smem   = false;
  bool     esize16  = false;
  uint32_t step_m   = 0;
  uint32_t step_n   = 0;
  uint32_t step_k   = 0;
  uint32_t cd_nregs = 0;
  uint32_t wid      = 0;
  bool     packed   = false;  // a packed f16 D
  uint64_t desc_a   = 0;
  uint64_t desc_b   = 0;
  uint64_t slot_base = 0;  // the block's byte offset in the local memory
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

// block < 0 prints "-" (the shared B pieces).
inline void tcu_csv(uint64_t cycle, const char* unit, int32_t block, const char* event,
                    const std::string& arg) {
  if (!tcu_csv_on())
    return;
  if (block < 0)
    std::fprintf(stderr, "TCSV,%lu,%s,-,%s,%s\n", (unsigned long)cycle, unit, event, arg.c_str());
  else
    std::fprintf(stderr, "TCSV,%lu,%s,%d,%s,%s\n", (unsigned long)cycle, unit, block, event, arg.c_str());
}

// Micro-op expansion of a WGMMA: ctr runs over the NRC accumulator registers
// and, outside them, over the k-steps (and for a packed f16 D the two halves),
// so every register is revisited NRC micro-ops later. Micro-op (h, n' = 2j+e,
// k) computes rows 8h..8h+7 of the warp's 16 and the B columns 8j + 2q + e.
namespace tcu_h100 {

constexpr uint32_t KW       = 4;   // 32-bit k-words per micro-op
constexpr uint32_t FMT_FP16 = 2;

inline uint32_t nrc(uint32_t cd_nregs) {
  return (cd_nregs == 0) ? 8 : (cd_nregs == 1) ? 16 : 32;
}

inline bool packed(uint32_t fmt_d) {
  return fmt_d == FMT_FP16;
}

inline uint32_t uop_count(const IntrTcuArgs& args) {
  return nrc(args.cd_nregs) * (packed(args.fmt_d) ? 4 : 2);
}

// The accumulator register of a micro-op, from the steps it carries.
inline uint32_t acc_reg(const IntrTcuArgs& args) {
  const uint32_t j = args.step_n >> 1;
  return packed(args.fmt_d) ? ((j << 1) | args.step_m)
                            : ((j << 2) | (args.step_m << 1) | (args.step_n & 1));
}

// The micro-ops name no accumulator: the tensor unit reads and writes f0..NRC-1
// at the register file itself, and the scoreboard holds the others off.
inline void uop_fill(Instr& uop, const IntrTcuArgs& args, uint32_t ctr, uint32_t total) {
  const uint32_t n  = nrc(args.cd_nregs);
  const uint32_t lg = log2ceil(n);
  const uint32_t r  = ctr % n;
  uint32_t h, j, e, k;
  if (packed(args.fmt_d)) {
    h = r & 1; j = r >> 1; e = (ctr >> lg) & 1; k = ctr >> (lg + 1);
  } else {
    e = r & 1; h = (r >> 1) & 1; j = r >> 2; k = ctr >> lg;
  }
  const bool first = (ctr == 0);
  const bool last  = (ctr == total - 1);
  uop.set_op_type(TcuType::WGMMA);
  uop.set_args(IntrTcuArgs{args.is_a_smem, args.cd_nregs, args.fmt_s, args.fmt_d,
                           h, 2 * j + e, k, first ? 1u : 0u, last ? 1u : 0u, 0});
  if (first) {
    uop.set_src_reg(0, VX_FE_UR_WG_DESC, RegType::Uniform);
    uop.set_src_reg(1, VX_FE_UR_WG_DESC + 1, RegType::Uniform);
  }
  uop.set_fu_lock(first);
  uop.set_fu_unlock(last);
}

} // namespace tcu_h100

} // namespace vortex
