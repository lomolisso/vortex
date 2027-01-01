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

#include "types.h"
#include "instr_trace.h"
#include <array>
#include <deque>
#include <unordered_map>
#include <vector>

namespace vortex {

// Tracks per-warp register reservations between issue and writeback.
class Scoreboard : public SimObject<Scoreboard> {
public:
  struct reg_use_t {
    RegType  reg_type;
    uint32_t reg_id;
    FUType   fu_type;
    OpType   op_type;
    uint64_t uuid;
  };

  Scoreboard(const SimContext& ctx, const char* name);
  ~Scoreboard();

  bool in_use(instr_trace_t* trace) const;

  std::vector<reg_use_t> get_uses(instr_trace_t* trace) const;

  void reserve(instr_trace_t* trace);

  void release(instr_trace_t* trace);

  // Per-packet commit notifier. Returns true when every SIMD-split packet
  // for the instruction owning this destination register has committed
  // (i.e., when the caller should call release()). For non-split traces
  // (num_pkts==1) this returns true on the first call. Independent of the
  // dispatcher's `eop` flag — eop fires on the last DISPATCHED packet,
  // but cache responses may complete out of order, so we count COMMITS.
  bool commit_packet(instr_trace_t* trace);

  // Program order between a warp's FP ops and its accesses to fflags and frm,
  // which both sides reach at execute: a CSR access to the flags or a write of
  // frm waits for the older FP ops, and FP ops wait for older such accesses.
  // FP ops do not wait for each other. Every issued and every committed
  // packet passes here; other instructions are ignored.
  void reserve_fcsr(instr_trace_t* trace);
  void commit_fcsr(const instr_trace_t* trace);

#ifdef VX_CFG_EXT_TCU_ENABLE
  // The accumulators of a WGMMA. The tensor unit writes f0..NRC-1 at the
  // register file, so they carry no reservation: each of the blocks f0-7, f8-15
  // and f16-31 holds the number of the last WGMMA that uses it, and every other
  // instruction that names one waits until that WGMMA is done. WGMMAs of a warp
  // run in order and do not wait for each other.
  void reserve_acc(const instr_trace_t* trace);

  // A WGMMA waits at issue for a number, and warp 0 of a warpgroup, whose
  // command the tensor unit stores, for a place in its queue.
  bool acc_full(const instr_trace_t* trace) const;

  // The oldest WGMMA of the four warps of warpgroup wg starts (its command
  // leaves the queue), or writes its last register, in `cycle`.
  void acc_started_at(uint32_t wg, uint64_t cycle);
  void acc_done_at(uint32_t wg, uint64_t cycle);

  // Applies what has started and is done by now, before the cycle's issue decision.
  void acc_update();

  uint8_t acc_issued(uint32_t wid) const { return acc_.at(wid).issued; }
  uint8_t acc_done(uint32_t wg) const { return acc_wg_.at(wg).done; }
  bool acc_pending(uint32_t wid) const { return this->acc_issued(wid) != this->acc_done(wid / 4); }
#endif

protected:
  void on_reset();

private:
  enum : uint8_t { FCSR_FFLAGS = 1, FCSR_FRM = 2 };

  struct fcsr_use_t {
    uint8_t fp;    // FP op: raises flags, reads the dynamic rounding mode
    uint8_t csr;   // CSR access: touches the flags, writes frm
  };

  struct fcsr_state_t {
    uint32_t fp_ops;  // flag-raising FP ops in flight
    uint8_t  csr;     // fields held by the CSR access in flight
  };

  static fcsr_use_t get_fcsr_use(const instr_trace_t* trace);

  static uint32_t get_reg_id(const RegOpd& reg, uint32_t wid) {
    return (wid << RegOpd::ID_BITS) | reg.id();
  }

  static_assert(VX_CFG_UREG_COUNT >= MAX_NUM_REGS, "one mask width for GPRs and URs");
  std::vector<std::vector<std::bitset<VX_CFG_UREG_COUNT>>> in_use_regs_;
  std::unordered_map<uint32_t, instr_trace_t*> owners_;
  std::unordered_map<uint32_t, uint32_t> commit_counts_;
  std::vector<fcsr_state_t> fcsr_;
  std::unordered_map<uint64_t, uint32_t> fcsr_commits_;  // by issue_id
  uint64_t issues_ = 0;

#ifdef VX_CFG_EXT_TCU_ENABLE
  static constexpr uint32_t ACC_BLOCKS = 3;

  struct acc_state_t {
    uint8_t issued = 0;
    std::array<uint8_t, ACC_BLOCKS> number{};
    std::array<bool, ACC_BLOCKS> valid{};
  };

  // Counted once for the four warps of a warpgroup: a WGMMA is theirs together.
  struct acc_wg_t {
    uint8_t started = 0;
    uint8_t done = 0;
  };

  std::vector<acc_state_t> acc_;
  std::vector<acc_wg_t> acc_wg_;
  std::deque<std::pair<uint64_t, uint32_t>> acc_started_;  // cycle, warpgroup
  std::deque<std::pair<uint64_t, uint32_t>> acc_done_;

  bool acc_marked(uint32_t wid, const RegOpd& reg) const;
  uint32_t acc_older_writers(const instr_trace_t* trace) const;
#endif

  friend class SimObject<Scoreboard>;
};

}
