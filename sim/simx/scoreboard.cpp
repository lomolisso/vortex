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

#include "scoreboard.h"
#include "VX_types.h"
#include <algorithm>

using namespace vortex;

Scoreboard::Scoreboard(const SimContext& ctx, const char* name)
  : SimObject<Scoreboard>(ctx, name)
  , in_use_regs_(VX_CFG_NUM_WARPS)
  , fcsr_(VX_CFG_NUM_WARPS) {
  for (auto& in_use_reg : in_use_regs_) {
    in_use_reg.resize((int)RegType::Count);
  }
  this->on_reset();
}

Scoreboard::~Scoreboard() {
}

void Scoreboard::on_reset() {
  for (auto& in_use_reg : in_use_regs_) {
    for (auto& mask : in_use_reg) {
      mask.reset();
    }
  }
  owners_.clear();
  commit_counts_.clear();
  std::fill(fcsr_.begin(), fcsr_.end(), fcsr_state_t{0, 0});
  fcsr_commits_.clear();
  issues_ = 0;
}

Scoreboard::fcsr_use_t Scoreboard::get_fcsr_use(const instr_trace_t* trace) {
  fcsr_use_t use{0, 0};
  if (auto fpu_type = std::get_if<FpuType>(&trace->op_type)) {
    switch (*fpu_type) {
    case FpuType::FSGNJ:
    case FpuType::FCLASS:
    case FpuType::FMVXW:
    case FpuType::FMVWX:
      break;
    default:
      use.fp = FCSR_FFLAGS;
      if (std::get<IntrFpuArgs>(trace->instr_ptr->get_args()).frm == 0x7)
        use.fp |= FCSR_FRM;
      break;
    }
  } else if (auto csr_type = std::get_if<CsrType>(&trace->op_type)) {
    auto args = std::get<IntrCsrArgs>(trace->instr_ptr->get_args());
    bool write = (*csr_type == CsrType::CSRRW)
              || (args.is_imm ? (args.imm != 0) : (trace->src_regs[0].idx != 0));
    if (args.csr == VX_CSR_FFLAGS || args.csr == VX_CSR_FCSR)
      use.csr |= FCSR_FFLAGS;
    if (write && (args.csr == VX_CSR_FRM || args.csr == VX_CSR_FCSR))
      use.csr |= FCSR_FRM;
  }
  return use;
}

void Scoreboard::reserve_fcsr(instr_trace_t* trace) {
  auto use = get_fcsr_use(trace);
  trace->issue_id = ++issues_;
  auto& state = fcsr_.at(trace->wid);
  if (use.fp)
    ++state.fp_ops;
  state.csr |= use.csr;
}

void Scoreboard::commit_fcsr(const instr_trace_t* trace) {
  auto use = get_fcsr_use(trace);
  if (!use.fp && !use.csr)
    return;
  if (++fcsr_commits_[trace->issue_id] < trace->num_pkts)
    return;
  fcsr_commits_.erase(trace->issue_id);
  auto& state = fcsr_.at(trace->wid);
  if (use.fp) {
    assert(state.fp_ops != 0);
    --state.fp_ops;
  }
  assert((state.csr & use.csr) == use.csr);
  state.csr &= ~use.csr;
}

bool Scoreboard::in_use(instr_trace_t* trace) const {
  auto fcsr_use = get_fcsr_use(trace);
  auto& fcsr = fcsr_.at(trace->wid);
  if ((fcsr_use.csr && fcsr.fp_ops != 0) || ((fcsr_use.csr | fcsr_use.fp) & fcsr.csr))
    return true;
  if (trace->wb) {
    assert(trace->dst_reg.type != RegType::None);
    if (in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).test(trace->dst_reg.idx)) {
      return true;
    }
  }
  for (uint32_t i = 0; i < trace->src_regs.size(); ++i) {
    if (trace->src_regs[i].type != RegType::None) {
      if (in_use_regs_.at(trace->wid).at((int)trace->src_regs[i].type).test(trace->src_regs[i].idx)) {
        return true;
      }
    }
  }
  for (uint32_t i = 0; i < 2; ++i) {
    if (!((trace->instr_ptr->get_ur_quad() >> i) & 1))
      continue;
    for (uint32_t j = 1; j < 4; ++j) {
      if (in_use_regs_.at(trace->wid).at((int)RegType::Uniform).test(trace->src_regs[i].idx + j))
        return true;
    }
  }
  return false;
}

std::vector<Scoreboard::reg_use_t> Scoreboard::get_uses(instr_trace_t* trace) const {
  std::vector<reg_use_t> out;
  if (trace->wb) {
    assert(trace->dst_reg.type != RegType::None);
    if (in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).test(trace->dst_reg.idx)) {
      uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
      auto owner = owners_.at(reg_id);
      out.push_back({trace->dst_reg.type, trace->dst_reg.idx, owner->fu_type, owner->op_type, owner->uuid});
    }
  }
  for (uint32_t i = 0; i < trace->src_regs.size(); ++i) {
    if (trace->src_regs[i].type != RegType::None) {
      if (in_use_regs_.at(trace->wid).at((int)trace->src_regs[i].type).test(trace->src_regs[i].idx)) {
        uint32_t reg_id = get_reg_id(trace->src_regs[i], trace->wid);
        auto owner = owners_.at(reg_id);
        out.push_back({trace->src_regs[i].type, trace->src_regs[i].idx, owner->fu_type, owner->op_type, owner->uuid});
      }
    }
  }
  for (uint32_t i = 0; i < 2; ++i) {
    if (!((trace->instr_ptr->get_ur_quad() >> i) & 1))
      continue;
    for (uint32_t j = 1; j < 4; ++j) {
      RegOpd r{RegType::Uniform, trace->src_regs[i].idx + j};
      if (in_use_regs_.at(trace->wid).at((int)RegType::Uniform).test(r.idx)) {
        auto owner = owners_.at(get_reg_id(r, trace->wid));
        out.push_back({r.type, r.idx, owner->fu_type, owner->op_type, owner->uuid});
      }
    }
  }
  return out;
}

void Scoreboard::reserve(instr_trace_t* trace) {
  uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
  assert(trace->wb);
  in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).set(trace->dst_reg.idx);
  assert(owners_.count(reg_id) == 0);
  owners_[reg_id] = trace;
}

void Scoreboard::release(instr_trace_t* trace) {
  uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
  assert(trace->wb);
  assert(in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).test(trace->dst_reg.idx));
  assert(owners_.count(reg_id) != 0);
  owners_.erase(reg_id);
  commit_counts_.erase(reg_id);
  in_use_regs_.at(trace->wid).at((int)trace->dst_reg.type).reset(trace->dst_reg.idx);
}

bool Scoreboard::commit_packet(instr_trace_t* trace) {
  uint32_t reg_id = get_reg_id(trace->dst_reg, trace->wid);
  auto& n = commit_counts_[reg_id];
  ++n;
  if (n >= trace->num_pkts) {
    // All packets committed; release() will erase the counter entry.
    return true;
  }
  return false;
}
