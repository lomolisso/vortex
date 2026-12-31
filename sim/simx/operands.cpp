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

#include "operands.h"
#include <util.h>
#include "core.h"
#include "debug.h"
#include "scheduler.h"

using namespace vortex;

// wid → which OpcUnit within the issue lane owns this warp.
inline static constexpr uint32_t wid_to_opc_idx(uint32_t wid) {
  return (wid / VX_CFG_ISSUE_WIDTH) % VX_CFG_NUM_OPCS;
}

// wid → slot inside that OpcUnit. Inverse of OpcUnit's
// (wis / VX_CFG_NUM_OPCS) packing — see opc_unit.h for the lane/wis/opc/slot
// breakdown.
inline static constexpr uint32_t wid_to_slot(uint32_t wid) {
  return (wid / VX_CFG_ISSUE_WIDTH) / VX_CFG_NUM_OPCS;
}

namespace {

// Emit a "DEBUG SrcN Reg: <reg>={values...} (#uuid)" line for trace_csv.py.
inline void log_src_operand(uint32_t src_index,
                            const RegOpd& reg,
                            const RegDataVec& values,
                            const ThreadMask& tmask,
                            uint64_t uuid) {
  // All five params are referenced only inside DPH/DPN, which expand to
  // no-ops under NDEBUG. Suppress unused-warnings in release builds.
  __unused(src_index);
  __unused(reg);
  __unused(values);
  __unused(tmask);
  __unused(uuid);
  switch (reg.type) {
  case RegType::None:
    break;
  case RegType::Integer: {
    DPH(2, "Src" << src_index << " Reg: " << reg << "={");
    for (uint32_t t = 0; t < tmask.size(); ++t) {
      if (t) DPN(2, ", ");
      if (!tmask.test(t)) {
        DPN(2, "-");
        continue;
      }
      DPN(2, "0x" << std::hex << values[t].u << std::dec);
    }
    DPN(2, "} (#" << std::dec << uuid << ")" << std::endl);
  } break;
  case RegType::Float: {
    DPH(2, "Src" << src_index << " Reg: " << reg << "={");
    for (uint32_t t = 0; t < tmask.size(); ++t) {
      if (t) DPN(2, ", ");
      if (!tmask.test(t)) {
        DPN(2, "-");
        continue;
      }
      // NaN-boxed single-precision value lives in the low 32b; print just
      // those bits so the trace doesn't show the box pattern as noise.
      if ((values[t].u64 >> 32) == 0xffffffff) {
        DPN(2, "0x" << std::hex << values[t].u32 << std::dec);
      } else {
        DPN(2, "0x" << std::hex << values[t].u64 << std::dec);
      }
    }
    DPN(2, "} (#" << std::dec << uuid << ")" << std::endl);
  } break;
  default:
    std::abort();
  }
}

} // namespace

Operands::Operands(const SimContext &ctx, const char* name, Core* core)
    : SimObject<Operands>(ctx, name)
    , Input(this)
    , Output(this)
    , core_(core)
    , opc_units_(VX_CFG_NUM_OPCS)
    , merge_arb_(ArbiterType::RoundRobin, 1u << log2ceil(VX_CFG_NUM_OPCS))
    , seq_opc_((uint32_t)FUType::Count, -1) {
  static_assert(VX_CFG_NUM_OPCS <= PER_ISSUE_WARPS, "invalid VX_CFG_NUM_OPCS value");
  char sname[100];

  // Per-OPC warp slot count: each OPC owns the warps where
  //   (wid % VX_CFG_ISSUE_WIDTH == lane) && ((wid/IW) % VX_CFG_NUM_OPCS == opc_idx)
  // Slot count = ceil(VX_CFG_NUM_WARPS / (VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS)).
  uint32_t num_warps   = VX_CFG_NUM_WARPS;
  uint32_t num_threads = VX_CFG_NUM_THREADS;
  uint32_t per_opc_warps = (num_warps + (VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS) - 1) / (VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_OPCS);

  for (uint32_t i = 0; i < VX_CFG_NUM_OPCS; i++) {
    snprintf(sname, 100, "%s-opc%d", name, i);
    opc_units_.at(i) = SimPlatform::instance().create_object<OpcUnit>(sname, per_opc_warps, num_threads);
  }

  if (VX_CFG_NUM_OPCS < 2) {
    // pass-thru
    this->Input.bind(&opc_units_.at(0)->Input);
    opc_units_.at(0)->Output.bind(&this->Output);
  }
}

Operands::~Operands() {
  //--
}

void Operands::on_reset() {
  merge_arb_.reset();
  collecting_ = 0;
  std::fill(seq_opc_.begin(), seq_opc_.end(), -1);
}

void Operands::on_tick() {
  // pass-thru with a single collector: the input is bound to it
  if (VX_CFG_NUM_OPCS < 2 || (collecting_ == 0 && Input.size() == 0)) {
    this->tick_sleep();
    return;
  }

  // Merge the collectors. Warps leave their collectors out of issue order, so
  // a unit takes a uop sequence from one collector until its last uop has
  // passed. The other units stay open to the other collectors.
  BitVector<> requests(1u << log2ceil(VX_CFG_NUM_OPCS));
  for (uint32_t i = 0; i < VX_CFG_NUM_OPCS; ++i) {
    auto& collected = opc_units_.at(i)->Output;
    if (collected.empty())
      continue;
    int owner = seq_opc_.at((uint32_t)collected.peek()->fu_type);
    requests.set(i, owner < 0 || owner == (int)i);
  }
  if (requests.any()) {
    uint32_t i = merge_arb_.grant(requests);
    auto& collected = opc_units_.at(i)->Output;
    auto trace = collected.peek();
    if (this->Output.try_send(trace, (VX_CFG_NUM_OPCS > 2) ? 1 : 0)) {
      bool first = trace->instr_ptr->get_fu_lock();
      bool last = trace->instr_ptr->get_fu_unlock();
      if (first != last) {
        seq_opc_.at((uint32_t)trace->fu_type) = first ? (int)i : -1;
      }
      collected.pop();
      --collecting_;
    }
  }

  // process requests
  if (Input.empty())
    return;
  auto trace = this->Input.peek();
  if (opc_units_.at(wid_to_opc_idx(trace->wid))->Input.try_send(trace)) {
    Input.pop();
    ++collecting_;
  }
}

uint32_t Operands::total_stalls() const {
  uint32_t total = 0;
  for (const auto& opc_unit : opc_units_) {
    total += opc_unit->total_stalls();
  }
  return total;
}

Word& Operands::dtm_ireg(uint32_t wid, uint32_t reg) {
  // DTM debug single-hart access: lane is selected by Core (we are inside
  // one issue-lane already), so the wid we receive is whole-warp; we look
  // up its OpcUnit + slot here.
  return opc_units_.at(wid_to_opc_idx(wid))->dtm_ireg(wid_to_slot(wid), reg);
}

int Operands::get_exit_code() const {
  // x3 of warp 0, thread 0 (RISC-V _exit convention). Warp 0 routes to
  // opc_units_[0] slot 0, so read directly via Operands' friend access.
  return static_cast<int>(opc_units_.at(0)->regs_.at(0).ireg_file.at(3).at(0));
}

void Operands::fetch_operands(instr_trace_t* trace) {
  assert(trace != nullptr);
  auto* opc = opc_units_.at(wid_to_opc_idx(trace->wid)).get();

  // Read operands from the warp's current tmask; None-typed entries keep
  // default values (downstream units gate on src_regs[i].type).
  auto& tmask = core_->scheduler().warp(trace->wid).tmask;
  for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) {
    if (trace->src_regs[i].type == RegType::None)
      continue;
    if (trace->src_regs[i].type == RegType::Uniform) {
      opc->read_ur(trace->src_data[i], trace->wid, trace->src_regs[i].idx, (trace->instr_ptr->get_ur_quad() >> i) & 1);
#if (VX_CFG_FLEN == 32)
      // SimX holds an F32 register NaN-boxed; the hardware FPU at FLEN 32 takes the raw bits.
      if (trace->fu_type == FUType::FPU) {
        for (auto& d : trace->src_data[i])
          d.u64 |= 0xffffffff00000000ull;
      }
#endif
      DP(2, "Src" << i << " Reg: " << trace->src_regs[i] << "=0x" << std::hex << trace->src_data[i][0].u64
            << std::dec << " (#" << trace->uuid << ")");
      continue;
    }
    opc->read_src(trace->src_data[i], trace->wid, i, trace->src_regs[i]);
    // Per-instruction trace line consumed by ci/trace_csv.py to match
    // each Src to its uuid.
    log_src_operand(i, trace->src_regs[i], trace->src_data[i], tmask, trace->uuid);
  }
}

void Operands::writeback(instr_trace_t* trace) {
  assert(trace != nullptr);
  auto* opc = opc_units_.at(wid_to_opc_idx(trace->wid)).get();
  opc->writeback(trace, trace->wid);
}

const OpcUnit::freg_t& Operands::acc_read(uint32_t wid, uint32_t reg, uint64_t cycle) {
  return opc_units_.at(wid_to_opc_idx(wid))->acc_read(wid, reg, cycle);
}

void Operands::acc_write(uint32_t wid, uint32_t reg, const OpcUnit::freg_t& data, const ThreadMask& tmask,
                         uint8_t bytesel, uint64_t cycle) {
  opc_units_.at(wid_to_opc_idx(wid))->acc_write(wid, reg, data, tmask, bytesel, cycle);
}

bool Operands::acc_write_hits(const instr_trace_t* trace) {
  return opc_units_.at(wid_to_opc_idx(trace->wid))->acc_write_hits(trace);
}
