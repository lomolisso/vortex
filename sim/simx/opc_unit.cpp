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

#include "opc_unit.h"
#include "core.h"
#include <iostream>
#include <iomanip>
#include "types.h"

using namespace vortex;

// wid → local slot index inside this OpcUnit.
inline static constexpr uint32_t wid_to_opc_slot(uint32_t wid) {
  return (wid / VX_CFG_ISSUE_WIDTH) / VX_CFG_NUM_OPCS;
}

// A register is read and written one packet of lanes at a time.
inline static constexpr uint32_t SIMD_PACKETS = VX_CFG_NUM_THREADS / VX_CFG_SIMD_WIDTH;

OpcUnit::OpcUnit(const SimContext &ctx, const char* name,
                 uint32_t num_warp_slots, uint32_t num_threads)
  : SimObject<OpcUnit>(ctx, name)
  , Input(this)
  , Output(this) {
  __assert(num_threads == VX_CFG_NUM_THREADS, "register file sized for VX_CFG_NUM_THREADS");
  regs_.resize(num_warp_slots);
  ram_stats_ = RamStats("register file", this->name(), RamStats::Shape{
    VX_CFG_NUM_GPR_BANKS,
    MAX_NUM_REGS * 2 / VX_CFG_NUM_GPR_BANKS * num_warp_slots * SIMD_PACKETS,
    VX_CFG_SIMD_WIDTH * VX_CFG_XLEN, 8});
  this->on_reset();
}

OpcUnit::~OpcUnit() {}

void OpcUnit::on_reset() {
  total_stalls_ = 0;
  cur_trace_ = nullptr;
  passes_done_ = 0;
  acc_reads_.clear();
  acc_writes_.clear();
  // The register files are excluded: they are storage, not pipeline state, and
  // a launch is not a device reset. A slot that skips its startup relies on the
  // stack pointer that startup left behind, so clearing them here would strand
  // it at zero. They are zero-initialized at construction.
}

static bool packet_active(const instr_trace_t* trace, uint32_t p) {
  for (uint32_t t = p * VX_CFG_SIMD_WIDTH; t < (p + 1) * VX_CFG_SIMD_WIDTH; ++t) {
    if (trace->tmask.test(t))
      return true;
  }
  return false;
}

void OpcUnit::count_reads(const instr_trace_t* trace) {
  for (const auto& src : trace->src_regs) {
    if ((src.type != RegType::Integer && src.type != RegType::Float)
     || (src.type == RegType::Integer && src.idx == 0))
      continue;
    for (uint32_t p = 0; p < SIMD_PACKETS; ++p) {
      if (packet_active(trace, p))
        ram_stats_.read(src.idx % VX_CFG_NUM_GPR_BANKS);
    }
  }
}

void OpcUnit::count_write(const instr_trace_t* trace) {
  auto& dst = trace->dst_reg;
  if (dst.type != RegType::Integer && dst.type != RegType::Float)
    return;
  const uint32_t bytes = __builtin_popcount(trace->dst_bytesel & ((1u << (VX_CFG_XLEN / 8)) - 1));
  for (uint32_t p = 0; p < SIMD_PACKETS; ++p) {
    uint32_t lanes = 0;
    for (uint32_t t = p * VX_CFG_SIMD_WIDTH; t < (p + 1) * VX_CFG_SIMD_WIDTH; ++t)
      lanes += trace->tmask.test(t);
    if (lanes != 0)
      ram_stats_.write(dst.idx % VX_CFG_NUM_GPR_BANKS, uint64_t(lanes) * bytes * 8);
  }
}

static uint32_t compute_bank_conflicts(const instr_trace_t* trace) {
  uint32_t stalls = 0;
  for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) {
    for (uint32_t j = i + 1; j < NUM_SRC_REGS; ++j) {
      if ((trace->src_regs[i].type == RegType::None)
       || (trace->src_regs[j].type == RegType::None))
        continue;
      if (trace->src_regs[i].type == RegType::Uniform || trace->src_regs[j].type == RegType::Uniform)
        continue; // a UR source takes no GPR bank port
      if ((trace->src_regs[i].type == RegType::Integer && trace->src_regs[i].id() == 0)
       || (trace->src_regs[j].type == RegType::Integer && trace->src_regs[j].id() == 0))
        continue; // skip x0
      uint32_t bank_i = trace->src_regs[i].idx % VX_CFG_NUM_GPR_BANKS;
      uint32_t bank_j = trace->src_regs[j].idx % VX_CFG_NUM_GPR_BANKS;
      if (bank_i == bank_j)
        ++stalls;
    }
  }
  return stalls;
}

#include <uniform_ref.h>
static uint32_t ur_read_slots(const instr_trace_t* trace) {
  uint32_t n = 0;
  for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) {
    if (trace->src_regs[i].type == RegType::Uniform)
      ++n;
  }
  return n;
}

// One pass per cycle: each bank serves one source in it.
void OpcUnit::plan_passes(const instr_trace_t* trace, uint32_t stalls) {
  pass_banks_.assign(1 + stalls, 0);
  passes_done_ = 0;
  uint32_t used[VX_CFG_NUM_GPR_BANKS] = {};
  for (const auto& src : trace->src_regs) {
    if ((src.type != RegType::Integer && src.type != RegType::Float)
     || (src.type == RegType::Integer && src.idx == 0))
      continue;
    const uint32_t bank = src.idx % VX_CFG_NUM_GPR_BANKS;
    pass_banks_.at(used[bank]++) |= 1u << bank;
  }
}

template <typename Q>
static bool acc_hits(Q& booked, uint64_t cycle, uint32_t banks) {
  while (!booked.empty() && booked.front().cycle < cycle)
    booked.pop_front();
  return !booked.empty() && booked.front().cycle == cycle && ((banks >> booked.front().bank) & 1);
}

void OpcUnit::on_tick() {
  auto cur_cycle = SimPlatform::instance().cycles();

  if (cur_trace_ != nullptr && passes_done_ < pass_banks_.size()) {
    if (acc_hits(acc_reads_, cur_cycle, pass_banks_.at(passes_done_))) {
      ++total_stalls_;
    } else {
      ++passes_done_;
    }
  }

  // forward held uop once its collection phase has elapsed
  if (cur_trace_ != nullptr && passes_done_ == pass_banks_.size()) {
    if (!Output.try_send(cur_trace_, 1))
      return;
    DT(3, this->name() << "-pipeline operands: " << *cur_trace_);
    cur_trace_ = nullptr;
  }

  // accept next uop into the holding slot
  if (cur_trace_ == nullptr && !Input.empty()) {
    auto trace = Input.peek();
    uint32_t stalls = compute_bank_conflicts(trace);
    total_stalls_ += stalls;
    cur_trace_ = trace;
    if (ram_stats_)
      this->count_reads(trace);
    stalls = uniform_ref::collect_stalls(stalls, ur_read_slots(trace));
    this->plan_passes(trace, stalls);
    Input.pop();
  }

  if (cur_trace_ == nullptr && Input.size() == 0) {
    this->tick_sleep();
  }
}

void OpcUnit::read_src(RegDataVec& out,
                       uint32_t wid,
                       uint32_t src_index,
                       const RegOpd& reg) const {
  __unused(src_index);
  const auto& slot = regs_[wid_to_opc_slot(wid)];
  switch (reg.type) {
  case RegType::Integer: {
    const auto& src = slot.ireg_file[reg.idx];
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      out[t].u = src[t];
    }
  } break;
  case RegType::Float: {
    const auto& src = slot.freg_file[reg.idx];
    for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
      out[t].u64 = src[t];
    }
  } break;
  case RegType::None:
    break;
  default:
    std::abort();
  }
}

// Expand an 8-bit bytesel mask into a per-byte 64-bit mask:
// each set bit i in `bs` produces 0xFF in byte i of the result.
static inline uint64_t expand_bytesel64(uint8_t bs) {
  uint64_t m = 0;
  for (uint32_t b = 0; b < 8; ++b) {
    if (bs & (1u << b)) m |= 0xFFull << (8 * b);
  }
  return m;
}

void OpcUnit::writeback(instr_trace_t* trace, uint32_t wid) {
  if (trace->dst_data.empty())
    return;
  if (ram_stats_)
    this->count_write(trace);
  uint32_t warp_slot = wid_to_opc_slot(wid);
  auto& rdest = trace->dst_reg;
  constexpr uint32_t num_threads = VX_CFG_NUM_THREADS;
  // Bytesel: 0xFF (default) collapses to full overwrite. Partial-width writers
  // (packLD uops) supply a sub-mask so we OR-merge into the regfile slot.
  uint64_t mask = expand_bytesel64(trace->dst_bytesel);
  switch (rdest.type) {
  case RegType::None:
    break;
  case RegType::Integer: {
    auto& bank = regs_.at(warp_slot).ireg_file.at(rdest.idx);
    DPH(2, "Dest Reg: " << rdest << "={");
    for (uint32_t t = 0; t < num_threads; ++t) {
      if (t) DPN(2, ", ");
      if (!trace->tmask.test(t)) {
        DPN(2, "-");
        continue;
      }
      Word cur = bank.at(t);
      Word incoming = trace->dst_data[t].i;
      bank.at(t) = (cur & ~Word(mask)) | (incoming & Word(mask));
      DPN(2, "0x" << std::hex << trace->dst_data[t].u << std::dec);
    }
    DPN(2, "} (#" << std::dec << trace->uuid << ")" << std::endl);
  } break;
  case RegType::Float: {
    auto& bank = regs_.at(warp_slot).freg_file.at(rdest.idx);
    DPH(2, "Dest Reg: " << rdest << "={");
    for (uint32_t t = 0; t < num_threads; ++t) {
      if (t) DPN(2, ", ");
      if (!trace->tmask.test(t)) {
        DPN(2, "-");
        continue;
      }
      uint64_t cur = bank.at(t);
      uint64_t incoming = trace->dst_data[t].u64;
      bank.at(t) = (cur & ~mask) | (incoming & mask);
      if ((bank.at(t) >> 32) == 0xffffffff) {
        DPN(2, "0x" << std::hex << uint32_t(bank.at(t)) << std::dec);
      } else {
        DPN(2, "0x" << std::hex << bank.at(t) << std::dec);
      }
    }
    DPN(2, "} (#" << std::dec << trace->uuid << ")" << std::endl);
  } break;
  case RegType::Uniform: {
    uint32_t t = 0;
    while (t < num_threads && !trace->tmask.test(t))
      ++t;
    if (t < num_threads && rdest.idx != VX_CFG_UREG_COUNT - 1) {
      regs_.at(warp_slot).ureg_file.at(rdest.idx) = trace->dst_data[t].i;
      DPH(2, "Dest Reg: " << rdest << "=0x" << std::hex << trace->dst_data[t].u << std::dec
             << " (#" << trace->uuid << ")" << std::endl);
    }
  } break;
  default:
    std::cout << "Unrecognized register write back type: " << rdest.type << std::endl;
    std::abort();
    break;
  }
}

const OpcUnit::freg_t& OpcUnit::acc_read(uint32_t wid, uint32_t reg, uint64_t cycle) {
  const uint32_t bank = reg % VX_CFG_NUM_GPR_BANKS;
  while (!acc_reads_.empty() && acc_reads_.front().cycle < SimPlatform::instance().cycles())
    acc_reads_.pop_front();
  acc_reads_.push_back({cycle, bank});
  if (ram_stats_)
    ram_stats_.read(bank);
  return regs_.at(wid_to_opc_slot(wid)).freg_file.at(reg);
}

void OpcUnit::acc_write(uint32_t wid, uint32_t reg, const freg_t& data, const ThreadMask& tmask,
                        uint8_t bytesel, uint64_t cycle) {
  const uint32_t bank = reg % VX_CFG_NUM_GPR_BANKS;
  while (!acc_writes_.empty() && acc_writes_.front().cycle < SimPlatform::instance().cycles())
    acc_writes_.pop_front();
  acc_writes_.push_back({cycle, bank});
  const uint64_t mask = expand_bytesel64(bytesel);
  auto& dst = regs_.at(wid_to_opc_slot(wid)).freg_file.at(reg);
  uint32_t lanes = 0;
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    if (!tmask.test(t))
      continue;
    dst.at(t) = (dst.at(t) & ~mask) | (data.at(t) & mask);
    ++lanes;
  }
  if (ram_stats_ && lanes != 0)
    ram_stats_.write(bank, uint64_t(lanes) * __builtin_popcount(bytesel) * 8);
}

bool OpcUnit::acc_write_hits(const instr_trace_t* trace) {
  auto& dst = trace->dst_reg;
  if (dst.type != RegType::Integer && dst.type != RegType::Float)
    return false;
  return acc_hits(acc_writes_, SimPlatform::instance().cycles(), 1u << (dst.idx % VX_CFG_NUM_GPR_BANKS));
}

void OpcUnit::read_ur(RegDataVec& out, uint32_t wid, uint32_t idx, bool quad) const {
  const auto& urf = regs_[wid_to_opc_slot(wid)].ureg_file;
  auto ur = [&](uint32_t i) -> uint64_t {
    return (i >= VX_CFG_UREG_COUNT - 1) ? 0 : uint64_t(urf.at(i));
  };
  for (uint32_t t = 0; t < VX_CFG_NUM_THREADS; ++t) {
    out[t].u64 = quad ? ((t < 4) ? ur(idx + t) : 0) : ur(idx);
  }
}
