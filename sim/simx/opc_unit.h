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

#include "instr_trace.h"
#include "ram_stats.h"
#include <array>
#include <deque>

namespace vortex {

class Core;

// Operand collector partition. Each (issue_lane, opc_idx) pair owns the
// integer + float register files for the warps it serves.
// Routing math:
//   lane = wid % VX_CFG_ISSUE_WIDTH       — selects which Operands instance
//   wis  = wid / VX_CFG_ISSUE_WIDTH       — warp-in-slice index
//   opc  = wis % VX_CFG_NUM_OPCS          — which OpcUnit within the lane
//   slot = wis / VX_CFG_NUM_OPCS          — local slot inside this OpcUnit
class OpcUnit : public SimObject<OpcUnit> {
public:
  SimChannel<instr_trace_t *> Input;
  SimChannel<instr_trace_t *> Output;

  OpcUnit(const SimContext& ctx, const char* name,
          uint32_t num_warp_slots, uint32_t num_threads);
  virtual ~OpcUnit();

  // Functional regfile writeback applied at unit-tick.
  void writeback(instr_trace_t* trace, uint32_t wid);

  // Read one source operand for `wid` into `out[t]`
  void read_src(RegDataVec& out,
                uint32_t wid,
                uint32_t src_index,
                const RegOpd& reg) const;

  // UR `idx` (quad: UR[idx..idx+3] into lanes 0..3, other lanes 0); URZ reads 0.
  void read_ur(RegDataVec& out, uint32_t wid, uint32_t idx, bool quad) const;
  uint32_t total_stalls() const {
    return total_stalls_;
  }

  // The tensor unit's own access to an accumulator: it addresses the bank
  // itself and wins there against the collector's read and the commit stage's
  // write of that cycle. Booked ahead, in cycle order; the values move at once,
  // as the scoreboard keeps everybody else away from them.
  using freg_t = std::array<uint64_t, VX_CFG_NUM_THREADS>;
  const freg_t& acc_read(uint32_t wid, uint32_t reg, uint64_t cycle);
  void acc_write(uint32_t wid, uint32_t reg, const freg_t& data, const ThreadMask& tmask,
                 uint8_t bytesel, uint64_t cycle);

  // Does the tensor unit write the bank of this result in this cycle?
  bool acc_write_hits(const instr_trace_t* trace);

  // DTM debug-only accessor: returns a mutable ref to the integer
  // register file entry for warp slot `slot`, register `reg`, lane `lane`.
  // Used exclusively by sim/simx/dtm/debug_module.cpp (single-hart debug,
  // typically slot=0 lane=0).
  Word& dtm_ireg(uint32_t slot, uint32_t reg, uint32_t lane = 0) {
    return regs_.at(slot).ireg_file.at(reg).at(lane);
  }

protected:
  virtual void on_reset();
  virtual void on_tick();

private:
  // Register files sized by the build's thread count: lane loops get a
  // constant trip count and no per-register indirection.
  struct warp_regs_t {
    std::array<std::array<Word, VX_CFG_NUM_THREADS>, MAX_NUM_REGS>     ireg_file{};   // [reg][thread]
    std::array<std::array<uint64_t, VX_CFG_NUM_THREADS>, MAX_NUM_REGS> freg_file{};   // [reg][thread]
    std::array<Word, VX_CFG_UREG_COUNT> ureg_file{};
  };

  std::vector<warp_regs_t> regs_;     // indexed by warp_slot

  uint32_t total_stalls_ = 0;
  instr_trace_t* cur_trace_ = nullptr;
  uint32_t       passes_done_ = 0;
  std::vector<uint32_t> pass_banks_;  // [pass] banks the held uop reads

  struct acc_access_t { uint64_t cycle; uint32_t bank; };
  std::deque<acc_access_t> acc_reads_;
  std::deque<acc_access_t> acc_writes_;
  RamStats       ram_stats_;

  void plan_passes(const instr_trace_t* trace, uint32_t stalls);

  void count_reads(const instr_trace_t* trace);
  void count_write(const instr_trace_t* trace);

  friend class SimObject<OpcUnit>;
  friend class Operands;  // Operands::get_exit_code reads regs_ directly
};

} // namespace vortex
