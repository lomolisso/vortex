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
#include <mempool.h>
#include <array>
#include "instr_trace.h"
#include "instr.h"
#include "func_unit.h"
#include "tcu_tbuf.h"

// WGMMA as on the H100: one warpgroup of four 32-thread warps over shared
// memory addressed relative to the block's local-memory slot.
static_assert(VX_CFG_XLEN == 64, "H100 WGMMA requires XLEN 64");
#ifndef VX_CFG_EXT_DXA_ENABLE
#error "H100 WGMMA requires DXA"
#endif
#if !defined(VX_CFG_TCU_TYPE_TFR) && !defined(VX_CFG_TCU_TYPE_DPI)
#error "H100 WGMMA needs the TFR or DPI backend"
#endif
static_assert(VX_CFG_NUM_THREADS == 32, "H100 WGMMA requires 32 threads");
static_assert(VX_CFG_ISSUE_WIDTH == 4 && VX_CFG_NUM_TCU_BLOCKS == 4,
              "H100 WGMMA requires ISSUE_WIDTH 4 (one warpgroup)");

namespace vortex {

class Core;

///////////////////////////////////////////////////////////////////////////////

// Micro-op generator for TCU instructions (WMMA/WGMMA).
// Owned by each per-warp Sequencer.
class TcuUopGen {
public:
  TcuUopGen(PoolAllocator<Instr, 64>& pool) : pool_(pool) {}

  // Returns total micro-op count for a macro instruction (>1 means macro-op).
  static uint32_t uop_count(const Instr& instr);

  // Generate micro-op Instr at uop_index for the given macro instruction.
  Instr::Ptr get(const Instr& macro_instr, uint32_t uop_index);

private:
  PoolAllocator<Instr, 64>& pool_;
};

///////////////////////////////////////////////////////////////////////////////

class TcuUnit : public FuncUnit<VX_CFG_NUM_TCU_BLOCKS> {
public:
  using Ptr = std::shared_ptr<TcuUnit>;

  static op_string_t op_string(TcuType tcu_type, IntrTcuArgs args);

	struct PerfStats {
		uint64_t latency = 0;
		uint64_t tbuf_stalls = 0;      // cycles a micro-op waited on A or B, per operand
		uint64_t tbuf_cache_hits = 0;  // cycles the B operand was there
		uint64_t lmem_reads = 0;       // shared-memory rows read by the operand fetch

		PerfStats& operator+=(const PerfStats& rhs) {
			this->latency          += rhs.latency;
			this->tbuf_stalls      += rhs.tbuf_stalls;
			this->tbuf_cache_hits  += rhs.tbuf_cache_hits;
			this->lmem_reads       += rhs.lmem_reads;
			return *this;
		}
	};

  TcuUnit(const SimContext &ctx, const char* name, Core* core);
  virtual ~TcuUnit();

  // The dispatcher's block-slot events: each warp's slot and the slot pitch.
  // Operand addresses are relative to the issuing block's slot, as TMA's are.
  SimChannel<CtaSlotEvt> SlotIn;

  // Per block: the warp whose wgmma wait_group is satisfied.
  std::vector<SimChannel<uint32_t>> UnlockOut;

  // UnlockOut's delay: the scheduler's stall register. A wait satisfied in
  // cycle T is sent at T+1, so the warp can be picked at T+2.
  static constexpr uint32_t WAIT_UNLOCK_DELAY = 1;

	// The operand fetch, exposed so that `Core` can bind its shared-memory port.
	TcuTbuf::Ptr& tbuf();

	const PerfStats& perf_stats() const;

  // Warp wid issues a wgmma.commit_group behind its WGMMA number `issued`.
  void commit_group(uint32_t wid, uint8_t issued);

  // Warp wid is at its end with WGMMAs that are not done: stops the simulation
  // if another warp of its warpgroup can never issue them.
  void check_mates(uint32_t wid) const;

protected:
  void on_reset() override;
  void on_tick() override;

private:
	class Impl;
	Impl* impl_;

	TcuTbuf::Ptr tbuf_;
};

} // namespace vortex
