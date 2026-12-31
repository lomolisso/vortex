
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

#include <VX_types.h>
#include "tcu_unit.h"
#include "tensor_cfg.h"
#include <rvfloats.h>
#include "core.h"
#include "scheduler.h"
#include "local_mem.h"
#include "processor_impl.h"
#include "mem/memory.h"
#include "stack_interleave.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>
#include <bitset>
#include <deque>
#include "tcu_desc_ref.h"
#include "tcu_fedp_ref.h"

using namespace vortex;

namespace vt = vortex::tensor;
using cfg    = vt::wmma_config_t<VX_CFG_NUM_THREADS>;
using wg_cfg = vt::wgmma_config_t<VX_CFG_NUM_THREADS, vt::fp32, vt::fp32>;
static constexpr uint32_t kFedpWords = wg_cfg::fedpK;
static constexpr bool kFedp2K = false;

// Dot-product pipeline depth of the configured tensor-PE type.
static constexpr uint32_t kFedpLatency = VX_CFG_TCU_LATENCY;
// End-to-end MMA uop cost: dispatch plus the dot-product pipeline (an
// unblocked result bypasses the landing queue).
static constexpr uint32_t kMmaLatency = 1 + kFedpLatency;

inline uint64_t nan_box(uint32_t value) {
  return value | 0xffffffff00000000;
}

static inline uint8_t unpack_u8(uint32_t word, uint32_t idx) {
  return (word >> (idx * 8)) & 0xffu;
}

// FMA<It, Ot>: fused multiply-add returning an Ot-typed accumulator (bit-packed in uint32).
// Widens narrow inputs/accumulator to fp32, performs mul+add, rounds once to Ot.
template <typename It, typename Ot>
struct FMA {
  using itype = typename It::dtype;
  using otype = typename Ot::dtype;
  static uint32_t eval(itype a, itype b, uint32_t c) {
    otype fa = static_cast<otype>(a);
    otype fb = static_cast<otype>(b);
    otype fc = bit_cast<otype>(c);
    return bit_cast<uint32_t>(fa * fb + fc);
  }
};

// -- fp16 inputs --
template <> struct FMA<vt::fp16, vt::fp32> {
  static uint32_t eval(uint16_t a, uint16_t b, uint32_t c) {
    auto fa = rv_htof_s(a, 0, nullptr);
    auto fb = rv_htof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
template <> struct FMA<vt::fp16, vt::fp16> {
  static uint32_t eval(uint16_t a, uint16_t b, uint32_t c) {
    auto fa = rv_htof_s(a, 0, nullptr);
    auto fb = rv_htof_s(b, 0, nullptr);
    auto fc = rv_htof_s(uint16_t(c), 0, nullptr);
    return rv_ftoh_s(rv_fmadd_s(fa, fb, fc, 0, nullptr), 0, nullptr);
  }
};

// -- bf16 inputs --
template <> struct FMA<vt::bf16, vt::fp32> {
  static uint32_t eval(uint16_t a, uint16_t b, uint32_t c) {
    auto fa = rv_btof_s(a, 0, nullptr);
    auto fb = rv_btof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
template <> struct FMA<vt::bf16, vt::bf16> {
  static uint32_t eval(uint16_t a, uint16_t b, uint32_t c) {
    auto fa = rv_btof_s(a, 0, nullptr);
    auto fb = rv_btof_s(b, 0, nullptr);
    auto fc = rv_btof_s(uint16_t(c), 0, nullptr);
    return rv_ftob_s(rv_fmadd_s(fa, fb, fc, 0, nullptr), 0, nullptr);
  }
};

// -- fp8 inputs --
template <> struct FMA<vt::fp8, vt::fp32> {
  static uint32_t eval(uint8_t a, uint8_t b, uint32_t c) {
    auto fa = rv_e4m3tof_s(a, 0, nullptr);
    auto fb = rv_e4m3tof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
template <> struct FMA<vt::fp8, vt::fp8> {
  static uint32_t eval(uint8_t a, uint8_t b, uint32_t c) {
    auto fa = rv_e4m3tof_s(a, 0, nullptr);
    auto fb = rv_e4m3tof_s(b, 0, nullptr);
    auto fc = rv_e4m3tof_s(uint8_t(c), 0, nullptr);
    return rv_ftoe4m3_s(rv_fmadd_s(fa, fb, fc, 0, nullptr), 0, nullptr);
  }
};

// -- bf8 inputs --
template <> struct FMA<vt::bf8, vt::fp32> {
  static uint32_t eval(uint8_t a, uint8_t b, uint32_t c) {
    auto fa = rv_e5m2tof_s(a, 0, nullptr);
    auto fb = rv_e5m2tof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
template <> struct FMA<vt::bf8, vt::bf8> {
  static uint32_t eval(uint8_t a, uint8_t b, uint32_t c) {
    auto fa = rv_e5m2tof_s(a, 0, nullptr);
    auto fb = rv_e5m2tof_s(b, 0, nullptr);
    auto fc = rv_e5m2tof_s(uint8_t(c), 0, nullptr);
    return rv_ftoe5m2_s(rv_fmadd_s(fa, fb, fc, 0, nullptr), 0, nullptr);
  }
};

// -- tf32 inputs --
template <> struct FMA<vt::tf32, vt::fp32> {
  static uint32_t eval(uint32_t a, uint32_t b, uint32_t c) {
    auto fa = rv_tf32tof_s(a, 0, nullptr);
    auto fb = rv_tf32tof_s(b, 0, nullptr);
    return rv_fadd_s(rv_fmul_s(fa, fb, 0, nullptr), c, 0, nullptr);
  }
};
template <> struct FMA<vt::tf32, vt::tf32> {
  static uint32_t eval(uint32_t a, uint32_t b, uint32_t c) {
    auto fa = rv_tf32tof_s(a, 0, nullptr);
    auto fb = rv_tf32tof_s(b, 0, nullptr);
    auto fc = rv_tf32tof_s(c, 0, nullptr);
    return rv_ftotf32_s(rv_fmadd_s(fa, fb, fc, 0, nullptr), 0, nullptr);
  }
};

// Generic FEDP: universal rule keyed on output width.
//   * Wide Ot (fp32): accumulate Σ(a_k*b_k) in fp32, add c_val last.
//   * Narrow Ot (fp16/bf16/fp8/bf8/…): chain FMA<It,Ot> so the accumulator is
//     rounded to Ot each step.
template <typename It, typename Ot>
struct FEDP {
  using itype = typename It::dtype;
  static uint32_t eval(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val) {
    return eval_n(a_row, b_col, c_val, cfg::tcK);
  }

  static uint32_t eval_n(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val, uint32_t k_words) {
    constexpr uint32_t i_ratio = sizeof(uint32_t) / sizeof(itype);
    static_assert(i_ratio * sizeof(itype) == sizeof(uint32_t), "FEDP: tcK * i_ratio must be <= 32");
    if constexpr (std::is_same_v<Ot, vt::fp32>) {
      uint32_t acc = 0;
      for (uint32_t z = 0; z < k_words; ++z) {
        auto a = reinterpret_cast<const itype *>(&a_row[z].u32);
        auto b = reinterpret_cast<const itype *>(&b_col[z].u32);
        uint32_t prod = 0;
        for (uint32_t i = 0; i < i_ratio; ++i) {
          prod = FMA<It, vt::fp32>::eval(a[i], b[i], prod);
        }
        acc = rv_fadd_s(prod, acc, 0, nullptr);
      }
      return rv_fadd_s(c_val, acc, 0, nullptr);
    } else {
      uint32_t acc = c_val;
      for (uint32_t z = 0; z < k_words; ++z) {
        auto a = reinterpret_cast<const itype *>(&a_row[z].u32);
        auto b = reinterpret_cast<const itype *>(&b_col[z].u32);
        for (uint32_t i = 0; i < i_ratio; ++i) {
          acc = FMA<It, Ot>::eval(a[i], b[i], acc);
        }
      }
      return acc;
    }
  }
};

template <>
struct FEDP<vt::int4, vt::int32>{
  static uint32_t eval(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val) {
    return eval_n(a_row, b_col, c_val, cfg::tcK);
  }

  static uint32_t eval_n(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val, uint32_t k_words) {
    auto acc = bit_cast<int32_t>(c_val);
    for (uint32_t z = 0; z < k_words; ++z) {
      auto a = a_row[z].u32;
      auto b = b_col[z].u32;
      for (uint32_t i = 0; i < 8; ++i) { // 8 * 4 bits = 32 bits
        int32_t a_val = (a >> (i * 4)) & 0xF;
        int32_t b_val = (b >> (i * 4)) & 0xF;
        if (a_val & 0x8) {
          a_val |= 0xFFFFFFF0;
        }
        if (b_val & 0x8) {
          b_val |= 0xFFFFFFF0;
        }
        acc += a_val * b_val;
      }
    }
    return bit_cast<uint32_t>(acc);
  }
};

template <>
struct FEDP<vt::uint4, vt::int32>{
  static uint32_t eval(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val) {
    return eval_n(a_row, b_col, c_val, cfg::tcK);
  }

  static uint32_t eval_n(const reg_data_t *a_row, const reg_data_t *b_col, uint32_t c_val, uint32_t k_words) {
    auto acc = bit_cast<int32_t>(c_val);
    for (uint32_t z = 0; z < k_words; ++z) {
      auto a = a_row[z].u32;
      auto b = b_col[z].u32;
      for (uint32_t i = 0; i < 8; ++i) { // 8 * 4 bits = 32 bits
        int32_t a_val = (a >> (i * 4)) & 0xF;
        int32_t b_val = (b >> (i * 4)) & 0xF;
        acc += a_val * b_val;
      }
    }
    return bit_cast<uint32_t>(acc);
  }
};

using PFN_FEDP_N = uint32_t (*)(const reg_data_t*, const reg_data_t*, uint32_t, uint32_t);

static PFN_FEDP_N select_FEDP_N(uint32_t IT, uint32_t OT) {
  switch (OT) {
  case vt::fp32::id:
    switch (IT) {
    case vt::fp16::id:
      return FEDP<vt::fp16, vt::fp32>::eval_n;
    case vt::bf16::id:
      return FEDP<vt::bf16, vt::fp32>::eval_n;
    case vt::fp8::id:
      return FEDP<vt::fp8, vt::fp32>::eval_n;
    case vt::bf8::id:
      return FEDP<vt::bf8, vt::fp32>::eval_n;
    case vt::tf32::id:
      return FEDP<vt::tf32, vt::fp32>::eval_n;
    default:
      break;
    }
    break;
  case vt::fp16::id:
    if (IT == vt::fp16::id)
      return FEDP<vt::fp16, vt::fp16>::eval_n;
    break;
  case vt::bf16::id:
    if (IT == vt::bf16::id)
      return FEDP<vt::bf16, vt::bf16>::eval_n;
    break;
  case vt::fp8::id:
    if (IT == vt::fp8::id)
      return FEDP<vt::fp8, vt::fp8>::eval_n;
    break;
  case vt::bf8::id:
    if (IT == vt::bf8::id)
      return FEDP<vt::bf8, vt::bf8>::eval_n;
    break;
  case vt::tf32::id:
    if (IT == vt::tf32::id)
      return FEDP<vt::tf32, vt::tf32>::eval_n;
    break;
  case vt::int32::id:
    switch (IT) {
    case vt::int8::id:
      return FEDP<vt::int8, vt::int32>::eval_n;
    case vt::uint8::id:
      return FEDP<vt::uint8, vt::int32>::eval_n;
    case vt::int4::id:
      return FEDP<vt::int4, vt::int32>::eval_n;
    case vt::uint4::id:
      return FEDP<vt::uint4, vt::int32>::eval_n;
    default:
      break;
    }
    break;
  default:
    break;
  }
  std::cout << "Error: unsupported mma format: " << IT << " -> " << OT << "!" << std::endl;
  std::abort();
}

class TcuUnit::Impl {
public:

  Impl(TcuUnit* simobject, Core* core)
    : simobject_(simobject)
    , core_(core)
    , perf_stats_()
  {
    exec_done_.fill(false);
  }

  ~Impl() {}

  void reset() {
    perf_stats_ = PerfStats();
    exec_done_.fill(false);
    this->wg_reset();
    this->h100_reset();
  }

  void tick() {
    this->h100_tick();
  }

  const PerfStats& perf_stats() const {
    // lmem_reads: shared-memory rows read by the fetch engine.
    perf_stats_.lmem_reads = simobject_->tbuf()->reads();
    return perf_stats_;
  }

private:
  uint32_t elem_bits(uint32_t fmt_s) const {
    switch (fmt_s) {
    case vt::fp32::id:
    case vt::tf32::id:
    case vt::int32::id:
      return 32;
    case vt::fp16::id:
    case vt::bf16::id:
      return 16;
    case vt::fp8::id:
    case vt::bf8::id:
    case vt::int8::id:
    case vt::uint8::id:
    case vt::mxfp8::id:
    case vt::mxbf8::id:
      return 8;
    case vt::int4::id:
    case vt::uint4::id:
    case vt::mxfp4::id:
    case vt::nvfp4::id:
      return 4;
    default:
      std::abort();
    }
  }

  TcuUnit*   simobject_;
  Core*         core_;
  mutable PerfStats perf_stats_;
  // Per-block guard: execute already happened for this trace; reset on pop().
  std::array<bool, VX_CFG_NUM_TCU_BLOCKS> exec_done_;

public:
  // wgmma commit/wait groups, as VX_tcu_groups: per warp, `issued` WGMMAs
  // (first compute uop accepted), `done` ones (last compute result retired),
  // and the commit_group boundaries; a group is pending while its boundary
  // exceeds `done`. Retires, waits and commits drop the boundaries at or
  // below `done`.
  static constexpr uint32_t kGroupDepth = 8;

  struct wg_groups_t {
    uint32_t issued = 0;
    uint32_t done = 0;
    std::deque<uint32_t> bounds;
    bool waiting = false;
    uint32_t wait_n = 0;
  };

  void wg_reset() {
    wg_.fill(wg_groups_t{});
    for (auto& r : wg_ready_) r.reset();
    for (auto& q : wg_out_last_) q.clear();
  }

  static uint32_t wg_pending(const wg_groups_t& g, uint32_t done) {
    uint32_t n = 0;
    for (auto bound : g.bounds) {
      n += (bound > done);
    }
    return n;
  }

  // One release per block per cycle, lowest warp first.
  void wg_unlock_step() {
    for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
      auto& ready = wg_ready_.at(b);
      if (ready.none())
        continue;
      uint32_t wid = 0;
      while (!ready.test(wid)) ++wid;
      ready.reset(wid);
      DT(2, simobject_->name() << " wait-unlock: wid=" << wid);
      // An unbound channel would keep the release and hang the warp silently.
      __assert(simobject_->UnlockOut.at(b).sink() != nullptr, "TCU unlock channel is not bound");
      simobject_->UnlockOut.at(b).send(wid, TcuUnit::WAIT_UNLOCK_DELAY);
    }
  }

  void wg_result_arrived(uint32_t b, instr_trace_t* trace) {
    auto tcu_type = std::get<TcuType>(trace->op_type);
    bool last = false;
    if (tcu_is_wgmma(tcu_type)) {
      auto args = std::get<IntrTcuArgs>(trace->instr_ptr->get_args());
      last = args.is_last_uop && !args.is_setup_uop;
    }
    wg_out_last_.at(b).push_back(last ? int32_t(trace->wid) : -1);
  }

  void wg_result_retired(uint32_t b) {
    auto& order = wg_out_last_.at(b);
    int32_t wid = order.front();
    order.pop_front();
    if (wid < 0)
      return;
    this->h100_wg_retired(uint32_t(wid));
  }

private:
  std::array<wg_groups_t, VX_CFG_NUM_WARPS> wg_;
  // Per block: warps whose wait is satisfied, awaiting their release.
  std::array<std::bitset<VX_CFG_NUM_WARPS>, VX_CFG_NUM_TCU_BLOCKS> wg_ready_;
  // Per block, per result in Outputs: the warp of a WGMMA's last result, else -1.
  std::array<std::deque<int32_t>, VX_CFG_NUM_TCU_BLOCKS> wg_out_last_;
#include "tcu_h100_impl.h"
};

///////////////////////////////////////////////////////////////////////////////

op_string_t TcuUnit::op_string(TcuType tcu_type, IntrTcuArgs args) {
  bool is_sparse = tcu_is_sparse(tcu_type);
  switch (tcu_type) {
  case TcuType::WMMA:
  case TcuType::WMMA_SP:
    return {"WMMA." + std::string(is_sparse ? "SP." : "") + std::string(vt::fmt_string(args.fmt_s)) + "." + std::string(vt::fmt_string(args.fmt_d))
             + "." + std::to_string(args.step_m) + "." + std::to_string(args.step_n)
             + "." + std::to_string(args.step_k), ""};
  case TcuType::WGMMA:
  case TcuType::WGMMA_SP: {
    uint32_t nrc = (args.cd_nregs == 0) ? 8 : (args.cd_nregs == 1) ? 16 : 32;
    std::string src_mode = std::string(args.is_a_smem ? "S" : "R") + "S";
    return {"WGMMA." + std::string(is_sparse ? "SP." : "") + std::string(vt::fmt_string(args.fmt_s)) + "." + std::string(vt::fmt_string(args.fmt_d))
             + "." + std::to_string(nrc) + "." + src_mode
             + "." + std::to_string(args.step_m) + "." + std::to_string(args.step_n), ""};
  }
  case TcuType::TCU_LD:
    return {"TCU_LD." + std::string((args.fmt_d & 0x10) ? "MX." : "SP.")
             + std::string(vt::fmt_string(args.fmt_s)) + ".slot" + std::to_string(args.fmt_d & 0xf), ""};
  default:
    std::abort();
  }
}

///////////////////////////////////////////////////////////////////////////////

uint32_t TcuUopGen::uop_count(const Instr& instr) {
  if (instr.get_fu_type() != FUType::TCU)
    return 1;

  auto tcu_type = std::get<TcuType>(instr.get_op_type());
  auto args = std::get<IntrTcuArgs>(instr.get_args());

  if (tcu_is_wmma(tcu_type)) {
    using wmma = vt::wmma_config_t<VX_CFG_NUM_THREADS>;
    bool is_sparse = tcu_is_sparse(tcu_type);
    // Metadata SRAM is filled by a preceding TCU_LD instruction.
    uint32_t k_count = is_sparse ? (wmma::k_steps / 2) : wmma::k_steps;
    uint32_t mma_steps = (wmma::sym_sparse && is_sparse)
                       ? (wmma::m_steps * wmma::n_steps * wmma::k_steps)
                       : (wmma::m_steps * wmma::n_steps * k_count);
    return mma_steps;
  }

  if (tcu_is_wgmma(tcu_type))
    return tcu_h100::uop_count(args);
  if (tcu_is_wgmma(tcu_type)) {
    bool is_sparse = tcu_is_sparse(tcu_type);
    bool needs_setup = kFedp2K && !args.is_a_smem && !is_sparse;
    uint32_t nrc = (args.cd_nregs == 0) ? 8 : (args.cd_nregs == 1) ? 16 : 32;
    uint32_t k_count = is_sparse ? std::max(1u, wg_cfg::k_steps / 2) : wg_cfg::k_steps;
    uint32_t mma_uops = k_count * nrc;
    return mma_uops + needs_setup;
  }

  return 1;
}

///////////////////////////////////////////////////////////////////////////////

Instr::Ptr TcuUopGen::get(const Instr& macro_instr, uint32_t uop_index) {
  auto tcu_type = std::get<TcuType>(macro_instr.get_op_type());
  auto args = std::get<IntrTcuArgs>(macro_instr.get_args());
  uint64_t parent_uuid = macro_instr.get_uuid();
  uint32_t total = uop_count(macro_instr);

  // Compute UUID for this micro-op
  uint32_t uuid_hi = (parent_uuid >> 32) & 0xffffffff;
  uint32_t uuid_lo = parent_uuid & 0xffffffff;
  uint32_t steps_shift = (total > 1) ? (32 - log2ceil(total)) : 0;
  uint64_t uop_uuid = (static_cast<uint64_t>(uuid_hi) << 32) | ((uop_index << steps_shift) | uuid_lo);

  auto uop_instr = std::allocate_shared<Instr>(pool_, uop_uuid, FUType::TCU);
  uop_instr->set_parent_uuid(parent_uuid);

  if (tcu_is_wgmma(tcu_type)) {
    tcu_h100::uop_fill(*uop_instr, args, uop_index, total);
    return uop_instr;
  }
  if (tcu_is_wmma(tcu_type)) {
    using wmma = vt::wmma_config_t<VX_CFG_NUM_THREADS>;
    constexpr uint32_t rc_base = 0, ra_base = 10;
    constexpr uint32_t rb_base = (wmma::NRB == 4) ? 28 : 24;
    bool is_sparse = tcu_is_sparse(tcu_type);
    uint32_t fmt_s = args.fmt_s;
    uint32_t fmt_d = args.fmt_d;

    {
      // MMA uops.
      uint32_t mma_idx = uop_index;
      uint32_t k_count = is_sparse ? (wmma::k_steps / 2) : wmma::k_steps;

      if (wmma::sym_sparse && is_sparse) {
        // Symmetric-sparse: flatten (m, n, k) into a single counter
        constexpr uint32_t lg_n = (wmma::n_steps > 1) ? log2ceil(wmma::n_steps) : 0;
        constexpr uint32_t lg_k = (wmma::k_steps > 1) ? log2ceil(wmma::k_steps) : 0;
        constexpr uint32_t step_bits = lg_n + lg_k;
        constexpr uint32_t step_mask = step_bits ? ((1u << step_bits) - 1) : 0;
        constexpr uint32_t sym_mask_lo = []() {
          uint32_t mask = 0;
          for (uint32_t lane = 0; lane < VX_CFG_NUM_THREADS; ++lane)
            if ((lane % wmma::tcN) < (wmma::tcN / 2)) mask |= (1u << lane);
          return mask;
        }();
        constexpr uint32_t all_lanes = (VX_CFG_NUM_THREADS == 32) ? 0xffffffffu : ((1u << VX_CFG_NUM_THREADS) - 1);

        uint32_t n_sp = step_bits ? (mma_idx & step_mask) : 0;
        uint32_t m_sp = mma_idx >> step_bits;
        // n_sp encodes both actual N step (high bits) and lo/hi half (low lg_k bits).
        // Extract just the N step for accum indexing; n_sp is still used for B register selection.
        uint32_t actual_n = lg_k ? (n_sp >> lg_k) : n_sp;
        uint32_t reg_rs3 = rc_base + (mma_idx >> 1);
        uop_instr->set_op_type(TcuType::WMMA_SP);
        uop_instr->set_args(IntrTcuArgs{0, 0, fmt_s, fmt_d, m_sp, actual_n, 0, 0, 0, 0});
        uop_instr->set_dest_reg(reg_rs3, RegType::Float);
        uop_instr->set_src_reg(0, ra_base + m_sp, RegType::Float);
        uop_instr->set_src_reg(1, rb_base + n_sp, RegType::Float);
        uop_instr->set_src_reg(2, reg_rs3, RegType::Float);
        // Symmetric sparse: no k-loop, always wb=1 and always reads C from RF
        uop_instr->set_tmask(ThreadMask(VX_CFG_NUM_THREADS, (mma_idx & 1) ? (all_lanes & ~sym_mask_lo) : sym_mask_lo));
      } else {
        // Standard k-major triple loop (dense or non-sym sparse)
        uint32_t b_sub = is_sparse ? wmma::b_sub_blocks_sp : wmma::b_sub_blocks;
        uint32_t mn = wmma::m_steps * wmma::n_steps;
        uint32_t k = mma_idx / mn;
        uint32_t rem = mma_idx % mn;
        uint32_t m = rem / wmma::n_steps;
        uint32_t n = rem % wmma::n_steps;
        // Bank-conflict-free register offset formulas (0 stalls).
        // Permutes A, B, C offsets so all three operands always land in
        // different GPR banks for every uop.
        uint32_t reg_rs1, reg_rs2, reg_rs3;
        if (is_sparse) {
          // Sparse non-sym: A=identity, B and C permuted for 0 stalls.
          // B={n[hi], ~(n[0]^k), ~k}, C={n[hi], m, ~(m^n[0])}
          uint32_t n_hi = n >> 1;
          uint32_t n_lo = n & 1;
          uint32_t a_off = (m / wmma::a_sub_blocks) * k_count + k;
          uint32_t b_off = (n_hi << 2) | ((1 - (n_lo ^ k)) << 1) | (1 - k);
          uint32_t c_off = (n_hi << 2) | (m << 1) | (1 - (m ^ n_lo));
          reg_rs1 = ra_base + a_off;
          reg_rs2 = rb_base + b_off;
          reg_rs3 = rc_base + c_off;
        } else if (b_sub == 1) {
          // Dense Pattern A (NT=4,16,64): m_steps=4, k_steps=2, n_steps=2
          // A={m[0], ~m[hi], k}, B={n^k, ~k}, C={m[0], ~m[hi], XNOR(m[hi],n)}
          uint32_t m_hi = m >> 1;
          uint32_t m_lo = m & 1;
          uint32_t a_off = (m_lo << 2) | ((1 - m_hi) << 1) | k;
          uint32_t b_off = ((n ^ k) << 1) | (1 - k);
          uint32_t c_off = (m_lo << 2) | ((1 - m_hi) << 1) | (1 - (m_hi ^ n));
          reg_rs1 = ra_base + a_off;
          reg_rs2 = rb_base + b_off;
          reg_rs3 = rc_base + c_off;
        } else {
          // Dense Pattern B (NT=8,32): m_steps=2, k_steps=4, n_steps=4, b_sub=2
          // A={k[0], ~m, m^k[hi]}, B={k[0], k[hi]^np, ~np}, C={n[0], ~m, n[hi]}
          uint32_t k_hi = k >> 1;
          uint32_t k_lo = k & 1;
          uint32_t n_pair = n >> 1;
          uint32_t n_lo = n & 1;
          uint32_t a_off = (k_lo << 2) | ((1 - m) << 1) | (m ^ k_hi);
          uint32_t b_off = (k_lo << 2) | ((k_hi ^ n_pair) << 1) | (1 - n_pair);
          uint32_t c_off = (n_lo << 2) | ((1 - m) << 1) | n_pair;
          reg_rs1 = ra_base + a_off;
          reg_rs2 = rb_base + b_off;
          reg_rs3 = rc_base + c_off;
        }
        uop_instr->set_op_type(is_sparse ? TcuType::WMMA_SP : TcuType::WMMA);
        uop_instr->set_args(IntrTcuArgs{0, 0, fmt_s, fmt_d, m, n, k, 0, 0, 0});
        uop_instr->set_dest_reg(reg_rs3, RegType::Float);
        uop_instr->set_src_reg(0, reg_rs1, RegType::Float);
        uop_instr->set_src_reg(1, reg_rs2, RegType::Float);
        uop_instr->set_src_reg(2, reg_rs3, RegType::Float);
      }
    }
  }
  else if (tcu_is_wgmma(tcu_type)) {
    constexpr uint32_t m_steps = wg_cfg::m_steps;
    constexpr uint32_t k_steps = wg_cfg::k_steps;
    constexpr uint32_t a_reg_k_steps = 2;
    uint32_t fmt_s = args.fmt_s;
    uint32_t fmt_d = args.fmt_d;
    bool is_sparse = tcu_is_sparse(tcu_type);
    bool is_a_smem = args.is_a_smem;
    bool needs_setup = kFedp2K && !is_a_smem && !is_sparse;
    uint32_t cd_nregs = args.cd_nregs;
    uint32_t k_count = is_sparse ? std::max(1u, k_steps / 2) : k_steps;
    constexpr uint32_t a0 = 10, a1 = 11;

    {
      uop_instr->set_op_type(is_sparse ? TcuType::WGMMA_SP : TcuType::WGMMA);

      if (needs_setup && uop_index == 0) {
        uop_instr->set_args(IntrTcuArgs{is_a_smem ? 1u : 0u, cd_nregs,
                                       fmt_s, fmt_d, 0, 0, 0, 1, 0, 1});
        uop_instr->set_src_reg(0, a0, RegType::Integer);
        uop_instr->set_src_reg(1, a1, RegType::Integer);
        uop_instr->set_fu_lock(true);
        uop_instr->set_fu_unlock(false);
        return uop_instr;
      }

      // MMA phase
      uint32_t mma_idx = uop_index - needs_setup;
      uint32_t ra_base = is_a_smem ? 10 : 24;

      // Loop order: m (inner) -> n (middle) -> k (outer). K-outer maximizes
      // per-block A-buffer reuse: each A_w[m,k] is consumed across the entire
      // (n,m) inner sweep, and each shared B[k,n] is consumed for m_steps
      // consecutive uops.
      uint32_t compute_total = total - needs_setup;
      uint32_t mn = compute_total / k_count;
      uint32_t k = mma_idx / mn;
      uint32_t rem = mma_idx % mn;
      uint32_t n = rem / m_steps;
      uint32_t m = rem % m_steps;
      uint32_t r = n * m_steps + m;

      bool first = (mma_idx == 0);
      bool last  = (uop_index == (total - 1));
      uop_instr->set_args(IntrTcuArgs{is_a_smem ? 1u : 0u, cd_nregs,
                                     fmt_s, fmt_d, m, n, k, first ? 1u : 0u, last ? 1u : 0u, 0});
      uop_instr->set_dest_reg(r, RegType::Float);
      if (!is_a_smem) {
        uint32_t rs1_off = is_sparse ? m : (m * a_reg_k_steps + k);
        uop_instr->set_src_reg(0, ra_base + rs1_off, RegType::Float);
        if (needs_setup)
          uop_instr->set_src_reg(1, ra_base + rs1_off + 1, RegType::Float);
      } else if (first) {
        uop_instr->set_src_reg(0, a0, RegType::Integer);
      }
      if (first && !needs_setup)
        uop_instr->set_src_reg(1, a1, RegType::Integer);
      uop_instr->set_src_reg(2, r, RegType::Float);
    }
    // fu_lock on first uop, fu_unlock on last uop
    uop_instr->set_fu_lock(uop_index == 0);
    uop_instr->set_fu_unlock(uop_index == (total - 1));
  }

  return uop_instr;
}

///////////////////////////////////////////////////////////////////////////////

TcuUnit::TcuUnit(const SimContext &ctx, const char* name, Core* core)
	: FuncUnit(ctx, name, core, 1u << log2ceil(VX_CFG_TCU_LATENCY + 1)) // landing-queue depth bounds results awaiting the consumer
	, SlotIn(this, 4 * VX_CFG_NUM_WARPS + 8)
	, UnlockOut(VX_CFG_NUM_TCU_BLOCKS, SimChannel<uint32_t>(this))
	, impl_(new Impl(this, core))
{
  char sname[128];
  snprintf(sname, sizeof(sname), "%s-tbuf", name);
  tbuf_ = TcuTbuf::Create(sname);
  // A result retires as the commit takes it, which the unit sees as its
  // output's pop; the queue order is the arrival order.
  for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
    Outputs.at(b).tx_callback([this, b](instr_trace_t* const& trace, uint64_t /*cycle*/) {
      impl_->wg_result_arrived(b, trace);
    });
    Outputs.at(b).pop_callback([this, b]() {
      impl_->wg_result_retired(b);
    });
  }
}

TcuUnit::~TcuUnit() {
  delete impl_;
}

TcuTbuf::Ptr& TcuUnit::tbuf() {
  return tbuf_;
}

void TcuUnit::on_reset() {
  impl_->reset();
}

void TcuUnit::on_tick() {
  impl_->tick();
}

const TcuUnit::PerfStats &TcuUnit::perf_stats() const {
	return impl_->perf_stats();
}
