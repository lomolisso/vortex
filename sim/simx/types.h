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

#include <stdint.h>
#include <array>
#include <bitset>
#include <memory>
#include <queue>
#include <vector>
#include <unordered_map>
#include <variant>
#include <functional>
#include <util.h>
#include <stringutil.h>
#include <VX_config.h>
#include <VX_types.h>

// Simulation-kernel selection for the SimX build. The component-facing API
// (SimObject, SimChannel, SimEventLink, SimPlatform) is identical in both
// kernels; -DSIMX_FUNCTIONAL (set via build CONFIGS, uniform across every
// object in a build) selects the functional kernel, which disables timing
// simulation (unit latency, no back-pressure) for full-speed architectural
// runs. Each kernel's symbols differ at link time, so mixing objects built
// against different kernels fails loudly instead of violating ODR.
#ifdef SIMX_FUNCTIONAL
#include <simobject_functional.h>
#else
#include <simobject.h>
#endif

#include <regslice.h>
#include <bitvector.h>
#include <fixed_vector.h>
#include <iostream>
#include "debug.h"
#ifdef VX_CFG_H100_SM_ENABLE
// Text only the H100 SM path has, written at the end of a line that exists
// without it, so knob-off line numbers (assert's __LINE__) are kept.
#define VX_SM_ONLY(...) __VA_ARGS__
#else
#define VX_SM_ONLY(...)
#line 46
#endif
// Synchronization quantum of the functional kernel, in cycles (e.g.
// CONFIGS="-DSIMX_FUNCTIONAL -DSIMX_MT=8 -DSIMX_QUANTUM=100"); 1 keeps
// per-cycle lockstep. The timed kernel accepts only 1.
#ifndef SIMX_QUANTUM
#define SIMX_QUANTUM 1
#endif
#include "fe_types.h"

#include "constants.h"
#ifdef VX_CFG_EXT_FPAMO_ENABLE
// PTX atomics beyond RISC-V A (name, MemOp value), in amo_ref op order from
// AMO_INC. Their enumerators, names and tests expand at the end of lines that
// exist without the knob, so knob-off line numbers (assert's __LINE__) are kept
// in every configuration.
#define VX_FPAMO_OPS(X) \
  X(INC, 19) X(DEC, 20) X(FADD, 21) X(FADD_BF, 22) X(FADD2, 23) X(FADD2_BF, 24) \
  X(FMIN2, 25) X(FMAX2, 26) X(FMIN2_BF, 27) X(FMAX2_BF, 28)
#define VX_FPAMO_ONLY(...) __VA_ARGS__
#define VX_FPAMO_MEMOP(n, v)        AMO_##n = v,
#define VX_FPAMO_MEMOP_NAME(n, v)   case MemOp::AMO_##n: os << "AMO_" #n; break;
#define VX_FPAMO_AMOTYPE(n, v)      , AMO##n
#define VX_FPAMO_AMOTYPE_NAME(n, v) case AmoType::AMO##n: os << "AMO" #n; break;
#define VX_FPAMO_AMO_TO_MEMOP(n, v) case AmoType::AMO##n: return MemOp::AMO_##n;
// The PTX atomics are read-modify-write atomics outside the AMO_LR..AMO_CAS
// range; the float ones hold their execution site VX_CFG_FPAMO_LATENCY cycles longer.
#define VX_FPAMO_MEMOP_TESTS \
  inline bool memop_is_ptx_amo(MemOp op) { return op >= MemOp::AMO_INC && op <= MemOp::AMO_FMAX2_BF; } \
  inline bool memop_is_fp_amo(MemOp op) { return op >= MemOp::AMO_FADD && op <= MemOp::AMO_FMAX2_BF; }
#else
#define VX_FPAMO_OPS(X)
#define VX_FPAMO_ONLY(...)
#line 55
#endif
#if defined(VX_CFG_EXT_DXA_ENABLE) && defined(VX_CFG_EXT_MBAR_ENABLE)
#include <dlmem_ref.h>
#else
#line 55
#endif

namespace vortex {

// Worker-thread count for the lockstep executor, handed to the kernel at
// platform setup; cycles do not depend on it. CONFIGS="-DSIMX_MT=4" sets it (0
// or 1 is serial). By default a GPU of 16 SMs or more runs one thread per GPC,
// at most 8; a DEBUG build stays serial, as its trace needs one writer.
#if defined(SIMX_MT)
constexpr uint32_t SIMX_NUM_WORKERS = (SIMX_MT > 1) ? SIMX_MT : 1;
#elif defined(NDEBUG)
constexpr uint32_t SIMX_NUM_WORKERS =
  (VX_CFG_NUM_SMS < 16) ? 1 : ((VX_CFG_NUM_CLUSTERS < 8) ? VX_CFG_NUM_CLUSTERS : 8);
#else
constexpr uint32_t SIMX_NUM_WORKERS = 1;
#endif
constexpr uint32_t SIMX_QUANTUM_CYCLES = (SIMX_QUANTUM > 1) ? SIMX_QUANTUM : 1;

// One memory block (a cache line / DRAM transfer unit). Carried by
// MemReq/MemRsp in TLM data-path mode. Use `shared_ptr<mem_block_t>` so
// MSHR-coalesced replays share a single fill buffer without copying.
using mem_block_t = std::array<uint8_t, VX_CFG_MEM_BLOCK_SIZE>;

typedef uint8_t Byte;

#if (VX_CFG_XLEN == 32)
typedef uint32_t Word;
typedef int32_t  WordI;
typedef uint64_t DWord;
typedef int64_t  DWordI;
#elif (VX_CFG_XLEN == 64)
typedef uint64_t Word;
typedef int64_t  WordI;
typedef __uint128_t DWord;
typedef __int128_t DWordI;
#else
#error unsupported VX_CFG_XLEN
#endif

typedef std::bitset<MAX_NUM_CORES>   CoreMask;
typedef std::bitset<MAX_NUM_REGS>    RegMask;
typedef BitVector<Word>              ThreadMask;
typedef std::bitset<MAX_NUM_WARPS>   WarpMask;

///////////////////////////////////////////////////////////////////////////////

// Decode a packed kernel bar_id (local_group_id | (bar_no << 8)) to a flat barrier index.
// Preserves the global barrier flag (bit 31).
inline uint32_t bar_decode_id(uint32_t bar_id_raw, uint32_t num_barriers) {
  uint32_t cta_no = bar_id_raw & 0xffu;
  uint32_t bar_no = (bar_id_raw >> 8) & 0x7fffffu;
  return (cta_no * num_barriers + bar_no) | (bar_id_raw & 0x80000000u);
}

///////////////////////////////////////////////////////////////////////////////

union reg_data_t {
  uint8_t  u8;
  uint16_t u16;
  Word     u;
  WordI    i;
  float    f32;
  double   f64;
  uint32_t u32;
  uint64_t u64;
  int32_t  i32;
  int64_t  i64;
};

// One register value per thread: inline storage sized by the build's thread
// count, so traces and operand reads never touch the heap.
using RegDataVec = FixedVector<reg_data_t, VX_CFG_NUM_THREADS>;

///////////////////////////////////////////////////////////////////////////////

struct warp_barrier_t {
  WarpMask wait_mask    = 0;  // warps actually suspended on this barrier
  WarpMask arrival_mask = 0;  // global-barrier per-core arrival tracker
  uint32_t count  = 0;
  uint32_t events = 0;
  uint32_t phase  = 0;

  void reset() {
    wait_mask.reset();
    arrival_mask.reset();
    count  = 0;
    events = 0;
    phase  = 0;
  }
};

struct core_barrier_t {
  CoreMask mask = 0;

  void reset() {
    mask = 0;
  }
};

///////////////////////////////////////////////////////////////////////////////

struct op_string_t {
  std::string op;
  std::string arg;
};

///////////////////////////////////////////////////////////////////////////////

enum class RegType {
  None,
  Integer,
  Float, VX_FE_ONLY(Uniform,)
  Count
};

inline std::ostream &operator<<(std::ostream &os, const RegType& type) {
  switch (type) {
  case RegType::None: break;
  case RegType::Integer: os << "x"; break;
  case RegType::Float:   os << "f"; break; VX_FE_ONLY(case RegType::Uniform: os << "u"; break;)
  default: assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

struct RegOpd {
  RegType type = RegType::None;
  uint32_t idx = 0;

  uint32_t id() const {
    if (type == RegType::None)
      return 0;
    // unique register id embedding the type
    return (((int)(type)-1) << LOG_NUM_REGS) | idx;
  }

  friend std::ostream &operator<<(std::ostream &os, const RegOpd& reg) {
    os << reg.type << reg.idx;
    return os;
  }

  constexpr static uint32_t ID_BITS = log2ceil((int)RegType::Count) + LOG_NUM_REGS;
};

///////////////////////////////////////////////////////////////////////////////

enum class FUType {
  ALU,
  LSU,
  FPU,
  SFU,
#ifdef VX_CFG_EXT_TCU_ENABLE
  TCU,
#endif
  Count
};

inline std::ostream &operator<<(std::ostream &os, const FUType& type) {
  switch (type) {
  case FUType::ALU: os << "ALU"; break;
  case FUType::LSU: os << "LSU"; break;
  case FUType::FPU: os << "FPU"; break;
  case FUType::SFU: os << "SFU"; break;
#ifdef VX_CFG_EXT_TCU_ENABLE
  case FUType::TCU: os << "TCU"; break;
#endif
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class AluType {
  LUI,
  AUIPC,
  ADD,
  SUB,
  SLL,
  SRL,
  SRA,
  SLT,
  SLTU,
  AND,
  OR,
  XOR,
  CZERO
};

struct IntrAluArgs {
  uint32_t is_imm : 1;
  uint32_t is_w : 1;
  uint32_t imm;
};

inline std::ostream &operator<<(std::ostream &os, const AluType& type) {
  switch (type) {
  case AluType::LUI:     os << "LUI"; break;
  case AluType::AUIPC:   os << "AUIPC"; break;
  case AluType::ADD:     os << "ADD"; break;
  case AluType::SUB:     os << "SUB"; break;
  case AluType::SLL:     os << "SLL"; break;
  case AluType::SRL:     os << "SRL"; break;
  case AluType::SRA:     os << "SRA"; break;
  case AluType::SLT:     os << "SLT"; break;
  case AluType::SLTU:    os << "SLTU"; break;
  case AluType::AND:     os << "AND"; break;
  case AluType::OR:      os << "OR"; break;
  case AluType::XOR:     os << "XOR"; break;
  case AluType::CZERO:   os << "CZERO"; break;
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class BrType {
  BR,
  JAL,
  JALR,
  SYS,
};

struct IntrBrArgs {
  uint32_t cmp : 3;
  uint32_t is_rvc : 1;
  uint32_t offset;
};

inline std::ostream &operator<<(std::ostream &os, const BrType& type) {
  switch (type) {
  case BrType::BR:   os << "BR"; break;
  case BrType::JAL:  os << "JAL"; break;
  case BrType::JALR: os << "JALR"; break;
  case BrType::SYS:  os << "SYS"; break;
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class VoteType {
  ALL,
  ANY,
  UNI,
  BAL
};

inline std::ostream &operator<<(std::ostream &os, const VoteType& vote) {
  switch (vote) {
  case VoteType::ALL: os << "ALL"; break;
  case VoteType::ANY: os << "ANY"; break;
  case VoteType::UNI: os << "UNI"; break;
  case VoteType::BAL: os << "BAL"; break;
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class ShflType {
  UP,
  DOWN,
  BFLY,
  IDX
};

inline std::ostream &operator<<(std::ostream &os, const ShflType& shfl) {
  switch (shfl) {
  case ShflType::UP:   os << "UP"; break;
  case ShflType::DOWN: os << "DOWN"; break;
  case ShflType::BFLY: os << "BFLY"; break;
  case ShflType::IDX:  os << "IDX"; break;
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class WgatherType {
  WGATHER
};

struct IntrWgatherArgs {
  uint32_t src_lane : 2;
};

inline std::ostream &operator<<(std::ostream &os, const WgatherType& /*type*/) {
  os << "WGATHER";
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class MdvType {
  MUL,
  MULHU,
  MULH,
  MULHSU,
  DIV,
  DIVU,
  REM,
  REMU
};

struct IntrMdvArgs {
  uint32_t is_w : 1;
};

inline std::ostream &operator<<(std::ostream &os, const MdvType& type) {
  switch (type) {
  case MdvType::MUL:    os << "MUL"; break;
  case MdvType::MULHU:  os << "MULHU"; break;
  case MdvType::MULH:   os << "MULH"; break;
  case MdvType::MULHSU: os << "MULHSU"; break;
  case MdvType::DIV:    os << "DIV"; break;
  case MdvType::DIVU:   os << "DIVU"; break;
  case MdvType::REM:    os << "REM"; break;
  case MdvType::REMU:   os << "REMU"; break;
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class LsuType {
  LOAD,
  STORE,
  FENCE
#ifdef VX_CFG_EXT_DLMEM_ENABLE
  , CFENCE  // conditional CTA fence: the first uop of a release
#ifdef VX_CFG_EXT_MBAR_ENABLE
  // st.async / red.async: a store or reduction into a cluster block that
  // completes on that block's mbarrier, which the instruction names in rd.
  , ST_ASYNC
  , RED_ASYNC
  // cp.async: a copy uop reads global memory and the block's CpaUnit writes
  // the local memory; commit_group, wait_group and the arrive retire at issue.
  , CP_ASYNC
  , CPA_COMMIT
  , CPA_WAIT
  , CPA_ARRIVE
#ifdef VX_CFG_EXT_DXA_ENABLE
  // fence.proxy.async: the warp's earlier local-memory stores are committed
  // and its remote ones acknowledged before a later DXA copy reads them.
  , PFENCE
#else
#line 387
#endif
#else
#line 382
#endif
#else
#line 380
#endif
};

struct IntrLsuArgs {
  uint32_t width : 3;
  uint32_t stride : 4;  // per-uop multiplier: 0 = regular LD/ST; 0..N-1 = packLD uop_idx
  int32_t  offset;      VX_SM_ONLY(bool l1_inval = false;)  // immediate addr offset (signed); 0 for packLD uops; l1_inval: a FENCE that is vx_l1_inval
#ifdef VX_CFG_EXT_MBAR_ENABLE
  uint32_t red_op = 0;  // red.async: the op's funct5, cp.async: its funct3, a proxy fence: its rs1 field (its form); a default keeps {w, s, off} initialisers complete
  uint32_t cpa_n  = 0;  // cp.async.wait_group: the groups that may stay pending
#elif defined(VX_CFG_EXT_DLMEM_ENABLE)
#line 389
#else
#line 386
#endif
};

inline std::ostream &operator<<(std::ostream &os, const LsuType& type) {
  switch (type) {
  case LsuType::LOAD:   os << "LOAD"; break;
  case LsuType::STORE:  os << "STORE"; break;
  case LsuType::FENCE:  os << "FENCE"; break;
#ifdef VX_CFG_EXT_DLMEM_ENABLE
  case LsuType::CFENCE: os << "CFENCE"; break;
#ifdef VX_CFG_EXT_MBAR_ENABLE
  case LsuType::ST_ASYNC:  os << "ST_ASYNC"; break;
  case LsuType::RED_ASYNC: os << "RED_ASYNC"; break;
  case LsuType::CP_ASYNC:   os << "CP_ASYNC"; break;
  case LsuType::CPA_COMMIT: os << "CPA_COMMIT"; break;
  case LsuType::CPA_WAIT:   os << "CPA_WAIT"; break;
  case LsuType::CPA_ARRIVE: os << "CPA_ARRIVE"; break;
#ifdef VX_CFG_EXT_DXA_ENABLE
  case LsuType::PFENCE:    os << "PFENCE"; break;
#else
#line 411
#endif
#else
#line 400
#endif
#else
#line 393
#endif
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

// Memory-op tag. Always-present ops (LD/ST/FLUSH) at the low values,
// VX_CFG_EXT_A_ENABLE atomic family contiguous at 3..12.
enum class MemOp : uint8_t {
  // Always-present (independent of VX_CFG_EXT_A_ENABLE)
  LD        = 0,
  ST        = 1,
  FLUSH     = 2,
  // Atomic family (only meaningful when VX_CFG_EXT_A_ENABLE)
  AMO_LR    = 3,
  AMO_SC    = 4,
  AMO_SWAP  = 5,
  AMO_ADD   = 6,
  AMO_AND   = 7,
  AMO_OR    = 8,
  AMO_XOR   = 9,
  // MIN/MAX collapse signed/unsigned variants; the LSU sets
  // `flags.amo_unsigned` for AMOMINU/AMOMAXU and the AMO ALU branches on it.
  AMO_MIN   = 10,
  AMO_MAX   = 11,
  // Compare-and-swap. Kept last so the range checks below stay contiguous;
  // it is the only atomic that reads a third operand (the comparand, which
  // the instruction takes from rd).
  AMO_CAS   = 12, VX_FPAMO_OPS(VX_FPAMO_MEMOP)
#ifdef VX_CFG_EXT_MBAR_ENABLE
  MBAR_ARRIVE      = 13,
  MBAR_ARRIVE_TX   = 14,
  MBAR_EXPECT_TX   = 15,
  MBAR_COMPLETE_TX = 16,
  MBAR_TEST_WAIT   = 17,
  MBAR_TRY_WAIT    = 18,
#else
#line 424
#endif
}; VX_FPAMO_ONLY(VX_FPAMO_MEMOP_TESTS)

inline bool memop_is_atomic(MemOp op) { VX_FPAMO_ONLY(if (memop_is_ptx_amo(op)) return true;)
  return op >= MemOp::AMO_LR && op <= MemOp::AMO_CAS;
}
inline bool memop_is_amo_rmw(MemOp op) { VX_FPAMO_ONLY(if (memop_is_ptx_amo(op)) return true;)
  return op >= MemOp::AMO_SWAP && op <= MemOp::AMO_CAS;
}
inline bool memop_is_write(MemOp op) {
  return op == MemOp::ST || op == MemOp::AMO_SC || memop_is_amo_rmw(op);
}
inline bool memop_is_amo(MemOp op) { return memop_is_atomic(op); }
#ifdef VX_CFG_EXT_MBAR_ENABLE
// mbarrier ops: atomics that only the local-memory banks execute, outside the
// AMO_LR..AMO_CAS range helpers.
inline bool memop_is_mbar(MemOp op) {
  return op >= MemOp::MBAR_ARRIVE && op <= MemOp::MBAR_TRY_WAIT;
}
#else
#line 436
#endif

// Memory-request flags.
struct MemFlags {
  union {
    uint32_t raw;
    struct {
      uint32_t strsp        : 1;  // bit 0: store-response enabled (opt-in)
      uint32_t io           : 1;  // bit 1: uncacheable I/O
      uint32_t local        : 1;  // bit 2: LMEM port
      uint32_t amo_unsigned : 1;  // bit 3: MIN/MAX signedness (1=unsigned)
      uint32_t dma          : 1;  // bit 4: written by a DMA engine, not a hart
    #ifdef VX_CFG_EXT_DXA_ENABLE
      // DXA completion sideband — populated only on DXA's LMEM-DMA writes.
      // notify_bar_id carries the RAW (kernel-encoded) bar handle:
      //   bits[7:0]   = cta_local_id (= get_local_group_id())
      //   bits[N+7:8] = user bar_no (N = CLOG2(NUM_BARRIERS))
      // Multicast adds cta_warp_idx into the low byte, so the field must
      // be wide enough to hold (bar_no << 8) | (MAX_CTAS_per_core - 1).
      // For NUM_BARRIERS = 8 and NUM_WARPS ≤ 16, that's at most 11 bits;
      // 16 bits leaves headroom for larger configs.
      uint32_t dxa_notify_done   : 1;   // bit 5
      uint32_t dxa_notify_bar_id : 16;  // bits 6..21
    #else
      uint32_t                   : 17;  // bits 5..21
    #endif
      // LSU fence token: the caches above the device's shared level walk on
      // it and the shared level drains; the host cache flush never sets it.
      uint32_t fence             : 1;   VX_SM_ONLY(uint32_t inval : 1;)  // bit 22; inval (H100 SM path, bit 23, shifts the rest): with fence, vx_l1_inval
#ifdef VX_CFG_EXT_DLMEM_ENABLE
      // lacc: a local access the DLMEM translation counted, whose bank reports the commit.
      // fence_cta: with fence, a CTA fence; the first cache level drains it, nothing below sees it.
      uint32_t lacc              : 1;   // bit 23
      uint32_t fence_cta         : 1;   // bit 24
#ifdef VX_CFG_EXT_MBAR_ENABLE
      // async: an st.async / red.async, whose amo_cmp lane is its mbarrier.
      uint32_t async             : 1;   // bit 25
#ifdef VX_CFG_EXT_DXA_ENABLE
      // fence_proxy: with fence, a proxy fence, which the translation answers.
      uint32_t fence_proxy       : 1;   // bit 26
#else
#line 515
#endif
#else
#line 469
#endif
#else
#line 464
#endif
    };
  };

  MemFlags() : raw(0) {}
  MemFlags(uint32_t r) : raw(r) {}

  bool any()  const { return raw != 0; }
  bool none() const { return raw == 0; }

  bool operator==(const MemFlags& o) const { return raw == o.raw; }
  bool operator!=(const MemFlags& o) const { return raw != o.raw; }

  friend std::ostream& operator<<(std::ostream& os, const MemFlags& f) {
    os << "0x" << std::hex << f.raw << std::dec;
    return os;
  }
};
static_assert(sizeof(MemFlags) == sizeof(uint32_t), "MemFlags must be 32-bit");

inline std::ostream &operator<<(std::ostream &os, const MemOp& op) {
  switch (op) {
  case MemOp::LD:        os << "LD"; break;
  case MemOp::ST:        os << "ST"; break;
  case MemOp::FLUSH:     os << "FLUSH"; break;
  case MemOp::AMO_LR:    os << "AMO_LR"; break;
  case MemOp::AMO_SC:    os << "AMO_SC"; break;
  case MemOp::AMO_SWAP:  os << "AMO_SWAP"; break;
  case MemOp::AMO_ADD:   os << "AMO_ADD"; break;
  case MemOp::AMO_AND:   os << "AMO_AND"; break;
  case MemOp::AMO_OR:    os << "AMO_OR"; break;
  case MemOp::AMO_XOR:   os << "AMO_XOR"; break;
  case MemOp::AMO_MIN:   os << "AMO_MIN"; break;
  case MemOp::AMO_MAX:   os << "AMO_MAX"; break;
  case MemOp::AMO_CAS:   os << "AMO_CAS"; break; VX_FPAMO_OPS(VX_FPAMO_MEMOP_NAME)
#ifdef VX_CFG_EXT_MBAR_ENABLE
  case MemOp::MBAR_ARRIVE:      os << "MBAR_ARRIVE"; break;
  case MemOp::MBAR_ARRIVE_TX:   os << "MBAR_ARRIVE_TX"; break;
  case MemOp::MBAR_EXPECT_TX:   os << "MBAR_EXPECT_TX"; break;
  case MemOp::MBAR_COMPLETE_TX: os << "MBAR_COMPLETE_TX"; break;
  case MemOp::MBAR_TEST_WAIT:   os << "MBAR_TEST_WAIT"; break;
  case MemOp::MBAR_TRY_WAIT:    os << "MBAR_TRY_WAIT"; break;
#else
#line 498
#endif
  default:               os << "?MemOp" << (int)op; break;
  }
  return os;
}

enum class AmoType {
  LR,
  SC,
  AMOADD,
  AMOSWAP,
  AMOAND,
  AMOOR,
  AMOXOR,
  AMOMIN,
  AMOMAX,
  AMOMINU,
  AMOMAXU,
  AMOCAS VX_FPAMO_OPS(VX_FPAMO_AMOTYPE)
#ifdef VX_CFG_EXT_MBAR_ENABLE
  , MBAR_ARRIVE, MBAR_ARRIVE_TX, MBAR_EXPECT_TX, MBAR_COMPLETE_TX, MBAR_TEST_WAIT, MBAR_TRY_WAIT
#else
#line 516
#endif
};

struct IntrAmoArgs {
  uint32_t width : 3;
  uint32_t aq : 1;
  uint32_t rl : 1;
};

inline std::ostream &operator<<(std::ostream &os, const AmoType& type) {
  switch (type) {
  case AmoType::LR:      os << "LR"; break;
  case AmoType::SC:      os << "SC"; break;
  case AmoType::AMOADD:  os << "AMOADD"; break;
  case AmoType::AMOSWAP: os << "AMOSWAP"; break;
  case AmoType::AMOAND:  os << "AMOAND"; break;
  case AmoType::AMOOR:   os << "AMOOR"; break;
  case AmoType::AMOXOR:  os << "AMOXOR"; break;
  case AmoType::AMOMIN:  os << "AMOMIN"; break;
  case AmoType::AMOMAX:  os << "AMOMAX"; break;
  case AmoType::AMOMINU: os << "AMOMINU"; break;
  case AmoType::AMOMAXU: os << "AMOMAXU"; break; VX_FPAMO_OPS(VX_FPAMO_AMOTYPE_NAME)
#ifdef VX_CFG_EXT_MBAR_ENABLE
  case AmoType::MBAR_ARRIVE:      os << "MBAR_ARRIVE"; break;
  case AmoType::MBAR_ARRIVE_TX:   os << "MBAR_ARRIVE_TX"; break;
  case AmoType::MBAR_EXPECT_TX:   os << "MBAR_EXPECT_TX"; break;
  case AmoType::MBAR_COMPLETE_TX: os << "MBAR_COMPLETE_TX"; break;
  case AmoType::MBAR_TEST_WAIT:   os << "MBAR_TEST_WAIT"; break;
  case AmoType::MBAR_TRY_WAIT:    os << "MBAR_TRY_WAIT"; break;
#else
#line 537
#endif
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class FpuType {
  FADD,
  FSUB,
  FMUL,
  FDIV,
  FSQRT,
  FMADD,
  FMSUB,
  FNMADD,
  FNMSUB,
  F2I,
  I2F,
  F2F,
  FCMP,
  FSGNJ,
  FCLASS,
  FMVXW,
  FMVWX,
  FMINMAX,
};

struct IntrFpuArgs {
  uint32_t frm : 3;
  uint32_t cvt : 2;
  uint32_t is_f64 : 1;
};

inline std::ostream &operator<<(std::ostream &os, const FpuType& type) {
  switch (type) {
  case FpuType::FADD:   os << "FADD"; break;
  case FpuType::FSUB:   os << "FSUB"; break;
  case FpuType::FMUL:   os << "FMUL"; break;
  case FpuType::FDIV:   os << "FDIV"; break;
  case FpuType::FSQRT:  os << "FSQRT"; break;
  case FpuType::FMADD:  os << "FMADD"; break;
  case FpuType::FMSUB:  os << "FMSUB"; break;
  case FpuType::FNMADD: os << "FNMADD"; break;
  case FpuType::FNMSUB: os << "FNMSUB"; break;
  case FpuType::F2I:    os << "F2I"; break;
  case FpuType::I2F:    os << "I2F"; break;
  case FpuType::F2F:    os << "F2F"; break;
  case FpuType::FCMP:   os << "FCMP"; break;
  case FpuType::FSGNJ:  os << "FSGNJ"; break;
  case FpuType::FCLASS: os << "FCLASS"; break;
  case FpuType::FMVXW:  os << "FMVXW"; break;
  case FpuType::FMVWX:  os << "FMVWX"; break;
  case FpuType::FMINMAX: os << "FMIN_MAX"; break;
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class WctlType {
  TMC,
  WSPAWN,
  SPLIT,
  JOIN,
  BAR,
  PRED,
  WSYNC
};

struct IntrWctlArgs {
  uint32_t is_cond_neg : 1;
  uint32_t is_sync_bar : 1;
  uint32_t is_bar_arrive : 1;
};

inline std::ostream &operator<<(std::ostream &os, const WctlType& type) {
  switch (type) {
  case WctlType::TMC:    os << "TMC"; break;
  case WctlType::WSPAWN: os << "WSPAWN"; break;
  case WctlType::SPLIT:  os << "SPLIT"; break;
  case WctlType::JOIN:   os << "JOIN"; break;
  case WctlType::BAR:    os << "BAR"; break;
  case WctlType::PRED:   os << "PRED"; break;
  case WctlType::WSYNC:  os << "WSYNC"; break;
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

#ifdef VX_CFG_EXT_DXA_ENABLE

enum class DxaType {
  ISSUE
#ifdef VX_CFG_EXT_MBAR_ENABLE
  , BULK  // cp.async.bulk from the block's local memory into a cluster block
  , TLOAD      // the PTX tensor load or tensor prefetch
  , BLOAD      // cp.async.bulk from global memory into a cluster block
  , BPREFETCH  // cp.async.bulk.prefetch.L2.global
  , STORE      // a bulk or tensor store or reduction out of the block's local memory
  , BGOP       // cp.async.bulk commit_group, wait_group and wait_group.read
  , TMAP       // prefetch.tensormap and fence.proxy.tensormap acquire (funct3 7)
#else
#line 637
#endif
};

#ifdef VX_CFG_EXT_MBAR_ENABLE
// BGOP: the instruction's rs1 field (0 commit, 1 wait, 2 wait.read) and its
// rs2 field (the wait's N); no register is read. TMAP: the op in bg_n (the
// rs2 field), only rs1 read.
struct IntrDxaArgs {
  uint32_t bg_op = 0;
  uint32_t bg_n  = 0; VX_FE_ONLY(uint32_t ur_form = 0;)
};
#else
#line 640
struct IntrDxaArgs {};
#line 640
#endif

inline std::ostream &operator<<(std::ostream &os, const DxaType& type) {
  switch (type) {
  case DxaType::ISSUE: os << "DXA.ISSUE"; break;
#ifdef VX_CFG_EXT_MBAR_ENABLE
  case DxaType::BULK:  os << "DXA.BULK"; break;
  case DxaType::TLOAD: os << "DXA.TLOAD"; break;
  case DxaType::BLOAD: os << "DXA.BLOAD"; break;
  case DxaType::BPREFETCH: os << "DXA.BPREFETCH"; break;
  case DxaType::STORE: os << "DXA.STORE"; break;
  case DxaType::BGOP:  os << "DXA.BGOP"; break;
  case DxaType::TMAP:  os << "DXA.TMAP"; break;
#else
#line 644
#endif
  default: os << "?"; break;
  }
  return os;
}

#endif
#if defined(VX_CFG_EXT_DXA_ENABLE) && defined(VX_CFG_EXT_MBAR_ENABLE)
#elif defined(VX_CFG_EXT_MBAR_ENABLE)
#line 730
#else
#line 650
#endif

///////////////////////////////////////////////////////////////////////////////

#ifdef VX_CFG_EXT_TEX_ENABLE

enum class TexType { SAMPLE };

struct IntrTexArgs {
  uint32_t stage : 2;     // texture stage (funct2)
};

inline std::ostream &operator<<(std::ostream &os, const TexType& type) {
  switch (type) {
  case TexType::SAMPLE: os << "TEX"; break;
  default: os << "?"; break;
  }
  return os;
}

#endif

#ifdef VX_CFG_EXT_OM_ENABLE

enum class OmType { EXPORT };

struct IntrOmArgs {
  // vx_om_export only: bit 0 = colour, bit 1 = depth. A shader emits colour only
  // (early-Z owns depth), depth only (z-prepass), or both (gl_FragDepth).
  uint32_t export_mask = 0;
};

inline std::ostream &operator<<(std::ostream &os, const OmType& type) {
  switch (type) {
  case OmType::EXPORT: os << "OM_EXPORT"; break;
  default: os << "?"; break;
  }
  return os;
}

#endif


#ifdef VX_CFG_EXT_RTU_ENABLE

// RTU (Ray-Tracing Unit) — PRISM ops.
// All share CUSTOM1 / funct3=5; sub-op (funct2) selects.
//   sub-op=0 SET    write one RTU reg (R-type, slot in funct7[6:2])
//   sub-op=1 GET    read one RTU reg
//   sub-op=2 TRACE  async ray issue; returns handle
//   sub-op=3 WAIT   block on handle; returns terminal status
//   sub-op=4 CB_RET release a yielded ray with an action code
//                   (ACCEPT / IGNORE / TERMINATE). rs1 = action.
enum class GfxwType {
  CB_RET,     // funct3=6 sub0: release a parked callback context
  TRACE,    // single-issue trace macro-op (expands to CFG/ORIGIN/DIR/ARM uops)
  WAIT,     // single-op block — parks until terminal, returns status
            // (parks/revives so it survives an async callback trap)
  GETWF,    // FP windowed regfile read (collapses N contiguous
            // float-slot vx_rt_get into one macro-op; callback read path)
  GETW,     // GP twin of GETWF (integer slots, no NaN-box). vx_rt_wait
            // reads t/u/v via GETWF and the IDs via GETW after the WAIT block.
};

struct IntrGfxwArgs {
  uint32_t slot  : 6;  // hit-window slot ID; GETWF: window start slot
  uint32_t uop   : 4;  // macro-op micro-op index (TRACE/WAIT/GETWF)
  uint32_t count : 4;  // GETWF: number of contiguous slots in the window (1..8)
};

inline std::ostream &operator<<(std::ostream &os, const GfxwType& type) {
  switch (type) {
  case GfxwType::CB_RET: os << "GFXW.CB_RET"; break;
  case GfxwType::TRACE: os << "GFXW.TRACE"; break;
  case GfxwType::WAIT:  os << "GFXW.WAIT";  break;
  case GfxwType::GETWF:  os << "GFXW.GETWF";  break;
  case GfxwType::GETW:   os << "GFXW.GETW";   break;
  default: os << "?"; break;
  }
  return os;
}

#endif

///////////////////////////////////////////////////////////////////////////////

enum class CsrType {
  CSRRW,
  CSRRS,
  CSRRC
};

struct IntrCsrArgs {
  uint32_t is_imm: 1;
  uint32_t imm : 5;
  uint32_t csr : 12;
};

inline std::ostream &operator<<(std::ostream &os, const CsrType& type) {
  switch (type) {
  case CsrType::CSRRW: os << "CSRRW"; break;
  case CsrType::CSRRS: os << "CSRRS"; break;
  case CsrType::CSRRC: os << "CSRRC"; break;
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class TcuType {
  WMMA,
  WGMMA,
  WMMA_SP,    // Sparse variants live in distinct op_types so IntrTcuArgs
  WGMMA_SP,   // doesn't carry a per-uop is_sparse bit.
  TCU_LD,     // Warp-level metadata load. rd[4] selects sparse/MX namespace.
#if defined(VX_CFG_EXT_MBAR_ENABLE) && defined(VX_CFG_TCU_WGMMA_ENABLE)
  COMMIT,     // wgmma.commit_group
  WAIT,       // wgmma.wait_group N (N in step_m)
#else
#line 766
#endif
};

struct IntrTcuArgs {
  uint32_t is_a_smem    : 1; // 0=register, 1=shared memory (B is always smem)
  uint32_t cd_nregs     : 2; // 0=8, 1=16, 2=32 C/D registers
  uint32_t fmt_s        : 5;
  uint32_t fmt_d        : 5;
  uint32_t step_m       : 4;
#if defined(VX_CFG_TCU_H100_ENABLE)
  uint32_t step_n       : 5; // packed f16 n128 has 32 column groups
#elif !defined(VX_CFG_EXT_MBAR_ENABLE) || !defined(VX_CFG_TCU_WGMMA_ENABLE)
#line 775
  uint32_t step_n       : 4;
#line 759
#elif !defined(VX_CFG_EXT_DXA_ENABLE)
#line 863
  uint32_t step_n       : 4;
#line 851
#elif !defined(VX_CFG_EXT_DLMEM_ENABLE)
#line 846
  uint32_t step_n       : 4;
#line 838
#elif !defined(VX_CFG_EXT_FPAMO_ENABLE)
#line 944
  uint32_t step_n       : 4;
#line 940
#else
#line 968
  uint32_t step_n       : 4;
#line 968
#endif
  uint32_t step_k       : 4;
  uint32_t is_first_uop : 1; // set per-uop by tcu_uops expansion (C4)
  uint32_t is_last_uop  : 1;
  uint32_t is_setup_uop : 1; // WGMMA descriptor setup uop, no FEDP compute
};

// Helper: is_sparse derived from op_type (no per-uop bit).
inline bool tcu_is_sparse(TcuType t) {
  return t == TcuType::WMMA_SP || t == TcuType::WGMMA_SP;
}

// Helper: WGMMA family (covers dense + sparse).
inline bool tcu_is_wgmma(TcuType t) {
  return t == TcuType::WGMMA || t == TcuType::WGMMA_SP;
}

// Helper: WMMA family (covers dense + sparse).
inline bool tcu_is_wmma(TcuType t) {
  return t == TcuType::WMMA || t == TcuType::WMMA_SP;
}

inline std::ostream &operator<<(std::ostream &os, const TcuType& type) {
  switch (type) {
  case TcuType::WMMA:       os << "WMMA"; break;
  case TcuType::WGMMA:      os << "WGMMA"; break;
  case TcuType::WMMA_SP:    os << "WMMA.SP"; break;
  case TcuType::WGMMA_SP:   os << "WGMMA.SP"; break;
  case TcuType::TCU_LD:     os << "TCU_LD"; break;
#if defined(VX_CFG_EXT_MBAR_ENABLE) && defined(VX_CFG_TCU_WGMMA_ENABLE)
  case TcuType::COMMIT:     os << "WGMMA_COMMIT"; break;
  case TcuType::WAIT:       os << "WGMMA_WAIT"; break;
#else
#line 803
#endif
  default:
    assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

using OpType = std::variant<
  AluType
, BrType
, MdvType
, LsuType
, AmoType
, FpuType
, CsrType
, VoteType
, ShflType
, WgatherType
, WctlType
#ifdef VX_CFG_EXT_DXA_ENABLE
, DxaType
#endif
#ifdef VX_CFG_EXT_TCU_ENABLE
, TcuType
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
, TexType
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
, OmType
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
, GfxwType
#endif
VX_FE_ONLY(, UniformType, WarpOpType)>;

using IntrArgs = std::variant<
  IntrAluArgs
, IntrBrArgs
, IntrMdvArgs
, IntrLsuArgs
, IntrAmoArgs
, IntrFpuArgs
, IntrCsrArgs
, IntrWgatherArgs
, IntrWctlArgs
#ifdef VX_CFG_EXT_DXA_ENABLE
, IntrDxaArgs
#endif
#ifdef VX_CFG_EXT_TCU_ENABLE
, IntrTcuArgs
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
, IntrTexArgs
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
, IntrOmArgs
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
, IntrGfxwArgs
#endif
>;

///////////////////////////////////////////////////////////////////////////////

enum class AddrType {
  Global,
  Shared,
  IO
};

inline AddrType get_addr_type(uint64_t addr) {
  if (addr >= VX_MEM_IO_BASE_ADDR && addr < VX_MEM_IO_END_ADDR) {
     return AddrType::IO;
  }
  if (VX_CFG_LMEM_ENABLED) {
    if (addr >= VX_MEM_LMEM_BASE_ADDR && (addr-VX_MEM_LMEM_BASE_ADDR) < (1 << VX_CFG_LMEM_LOG_SIZE)) {
        return AddrType::Shared;
    }
  }
  return AddrType::Global;
}

inline std::ostream &operator<<(std::ostream &os, const AddrType& type) {
  switch (type) {
  case AddrType::Global: os << "Global"; break;
  case AddrType::Shared: os << "Shared"; break;
  case AddrType::IO:     os << "IO"; break;
  default: assert(false);
  }
  return os;
}

///////////////////////////////////////////////////////////////////////////////

enum class ArbiterType {
  Priority,
  RoundRobin,
  Matrix,
  GTO
};

inline std::ostream &operator<<(std::ostream &os, const ArbiterType& type) {
  switch (type) {
  case ArbiterType::Priority:   os << "Priority"; break;
  case ArbiterType::RoundRobin: os << "RoundRobin"; break;
  case ArbiterType::Matrix:     os << "Matrix"; break;
  case ArbiterType::GTO:        os << "GTO"; break;
  default: assert(false);
  }
  return os;
}

class IArbiterImpl {
public:
  IArbiterImpl() {}
  virtual ~IArbiterImpl() {}
  virtual uint32_t grant(const BitVector<>& requests) = 0;
  virtual uint32_t grant(const BitVector<>& requests, const BitVector<>& suppress) {
    // Default: ignore suppress mask, subclasses may override.
    __unused (suppress);
    return this->grant(requests);
  }
  virtual void reset() = 0;
};

class PriorityArbiter : public IArbiterImpl {
public:
  PriorityArbiter(uint32_t size) : size_(size) {
    this->reset();
  }

  uint32_t grant(const BitVector<>& requests) override {
    assert(requests.size() == size_);
    for (uint32_t i = 0; i < size_; ++i) {
      if (requests.test(i)) {
        return i;
      }
    }
    return -1;
  }

  void reset() override {
    //--
  }
private:
  uint32_t size_;
};

class RoundRobinArbiter : public IArbiterImpl {
public:
  RoundRobinArbiter(uint32_t size) : size_(size) {
    this->reset();
  }

  uint32_t grant(const BitVector<>& requests) override {
    assert(requests.size() == size_);
    uint32_t start = (last_grant_ + 1) % size_;
    for (uint32_t i = 0; i < size_; ++i) {
      uint32_t idx = (start + i) % size_;
      if (requests.test(idx)) {
        last_grant_ = idx;
        return idx;
      }
    }
    return -1;
  }

  void reset() override {
    last_grant_ = 0;
  }

private:
  uint32_t size_;
  uint32_t last_grant_;
};

class MatrixArbiter : public IArbiterImpl {
public:
  MatrixArbiter(uint32_t size)
    : size_(size)
    , priority_matrix_(size, std::vector<bool>(size)) {
    this->reset();
  }

  uint32_t grant(const BitVector<>& requests) override {
    assert(requests.size() == size_);
    for (uint32_t i = 0; i < size_; ++i) {
      if (requests[i]) {
        // Check if this request has the highest priority by comparing it
        bool highest_priority = true;
        for (uint32_t j = 0; j < size_; ++j) {
          if (requests[j] && priority_matrix_[i][j]) {
            highest_priority = false;
            break;
          }
        }

        if (highest_priority) {
          for (uint32_t j = 0; j < size_; ++j) {
            if (i != j) {
              priority_matrix_[i][j] = false;
              priority_matrix_[j][i] = true;
            }
          }
          return i;
        }
      }
    }
    return -1;
  }

  void reset() override {
    for (uint32_t i = 0; i < size_; ++i) {
      priority_matrix_[i].resize(size_);
      for (uint32_t j = i + 1; j < size_; ++j) {
        priority_matrix_[i][j] = true;
      }
    }
  }

private:
  uint32_t size_;
  std::vector<std::vector<bool>> priority_matrix_;
};

class GTOArbiter : public IArbiterImpl {
public:
  GTOArbiter(uint32_t size)
    : size_(size)
    , age_(size, 0)
    , last_grant_(-1u) {
    this->reset();
  }

  uint32_t grant(const BitVector<>& requests) override {
    BitVector<> no_suppress(size_);
    return this->grant(requests, no_suppress);
  }

  uint32_t grant(const BitVector<>& requests, const BitVector<>& suppress) override {
    assert(requests.size() == size_);
    assert(suppress.size() == size_);
    // greedy: keep granting same requester if still active and unsuppressed
    if (last_grant_ < size_ && requests.test(last_grant_) && !suppress.test(last_grant_)) {
      this->update_ages(requests, last_grant_);
      return last_grant_;
    }
    // Then-Oldest: find the unsuppressed requester with the highest age
    uint32_t best = -1u;
    uint32_t best_age = 0;
    for (uint32_t i = 0; i < size_; ++i) {
      if (requests.test(i) && !suppress.test(i) && (best == -1u || age_[i] > best_age)) {
        best = i;
        best_age = age_[i];
      }
    }
    if (best != -1u) {
      last_grant_ = best;
      this->update_ages(requests, best);
    }
    return best;
  }

  void reset() override {
    std::fill(age_.begin(), age_.end(), 0);
    last_grant_ = -1u;
  }

private:
  void update_ages(const BitVector<>& requests, uint32_t granted) {
    for (uint32_t i = 0; i < size_; ++i) {
      if (i == granted || !requests.test(i)) {
        age_[i] = 0;
      } else {
        ++age_[i];
      }
    }
  }

  uint32_t size_;
  std::vector<uint32_t> age_;
  uint32_t last_grant_;
};

class Arbiter {
public:
  Arbiter(ArbiterType type = ArbiterType::Priority, uint32_t size = 0) {
    switch (type) {
    case ArbiterType::Priority:
      impl_ = std::make_shared<PriorityArbiter>(size);
      break;
    case ArbiterType::RoundRobin:
      impl_ = std::make_shared<RoundRobinArbiter>(size);
      break;
    case ArbiterType::Matrix:
      impl_ = std::make_shared<MatrixArbiter>(size);
      break;
    case ArbiterType::GTO:
      impl_ = std::make_shared<GTOArbiter>(size);
      break;
    default:
      assert(false);
    }
  }

  virtual ~Arbiter() {}

  uint32_t grant(const BitVector<>& requests) {
    return impl_->grant(requests);
  }

  uint32_t grant(const BitVector<>& requests, const BitVector<>& suppress) {
    return impl_->grant(requests, suppress);
  }

  void reset() {
    impl_->reset();
  }

private:
  std::shared_ptr<IArbiterImpl> impl_;
};

///////////////////////////////////////////////////////////////////////////////

// Lanes of an LSU request or response: the core's LSU lanes or the D-cache
// channels behind them, whichever is wider.
inline constexpr uint32_t LSU_MAX_LANES = (LSU_CHANNELS > DCACHE_CHANNELS) ? LSU_CHANNELS : DCACHE_CHANNELS;

struct LsuReq {
  MemOp op;
  MemFlags flags;
  FixedVector<uint64_t, LSU_MAX_LANES> addrs;
  FixedVector<std::shared_ptr<mem_block_t>, LSU_MAX_LANES> data;
  FixedVector<uint64_t, LSU_MAX_LANES> byteen;
  // The third operand per lane: compare-and-swap's comparand (the data
  // carries the swap value), or the mbarrier of an st.async / red.async.
  FixedVector<uint64_t, LSU_MAX_LANES> amo_cmp;
  BitVector<> mask;
  FixedVector<uint32_t, LSU_MAX_LANES> tids;
  uint32_t tag;
  uint32_t cid;
  uint32_t wid;
  uint64_t uuid;
#ifdef VX_CFG_EXT_DLMEM_ENABLE
  uint32_t cta_id;                   // selects the issuing CTA's peer row
  BitVector<> dlmem_remote, dlmem_oob; // per lane, set by the aperture translation
  std::vector<uint32_t> dlmem_core;  // target core of a remote lane
  bool amo_rl;                       // release AMO: held at the translation like a fence
#endif

  LsuReq(uint32_t size)
    : op(MemOp::LD)
    , flags()
    , addrs(size, 0)
    , data(size)
    , byteen(size, 0)
    , amo_cmp(size, 0)
    , mask(size)
    , tids(size, 0)
    , tag(0)
    , cid(0)
    , wid(0)
    , uuid(0)
#ifdef VX_CFG_EXT_DLMEM_ENABLE
    , cta_id(0)
    , dlmem_remote(size), dlmem_oob(size)
    , dlmem_core(size, 0)
    , amo_rl(false)
#endif
  {}

  bool is_write() const { return memop_is_write(op); }
  bool is_amo() const { return memop_is_atomic(op); }

  friend std::ostream &operator<<(std::ostream &os, const LsuReq& req) {
    os << "op=" << req.op << ", mask=" << req.mask << ", addr={";
    bool first_addr = true;
    for (size_t i = 0; i < req.mask.size(); ++i) {
      if (!first_addr) os << ", ";
      first_addr = false;
      if (req.mask.test(i)) {
        os << "0x" << std::hex << req.addrs.at(i) << std::dec;
      } else {
        os << "-";
      }
    }
    os << "}, tag=0x" << std::hex << req.tag << std::dec << ", cid=" << req.cid;
    os << " (#" << req.uuid << ")";
    return os;
  }
};

#ifdef VX_CFG_EXT_DLMEM_ENABLE
// Remote lanes a request issued for one warp, counted until each is performed.
struct WtInc {
  uint32_t wid;
  uint32_t cnt;
};
#endif

///////////////////////////////////////////////////////////////////////////////

struct LsuRsp {
  BitVector<> mask;
  uint64_t tag;
  uint32_t cid;
  uint64_t uuid;

  // TLM data: per-lane block populated for loads/AMO returns.
  FixedVector<std::shared_ptr<mem_block_t>, LSU_MAX_LANES> data;

 LsuRsp(uint32_t size)
    : mask(size)
    , tag (0)
    , cid(0)
    , uuid(0)
    , data(size)
  {}

  friend std::ostream &operator<<(std::ostream &os, const LsuRsp& rsp) {
    os << "mask=" << rsp.mask << ", tag=0x" << std::hex << rsp.tag << std::dec << ", cid=" << rsp.cid;
    os << " (#" << rsp.uuid << ")";
    return os;
  }
};

///////////////////////////////////////////////////////////////////////////////

// Maps RVA AmoType → MemOp. Signed/unsigned MIN/MAX variants collapse onto
// MemOp::AMO_MIN/MAX; the unsigned distinction rides on flags.amo_unsigned
// (set per-AMO by the LSU via amo_is_unsigned() below).
inline MemOp amo_to_memop(AmoType t) {
  switch (t) {
  case AmoType::LR:      return MemOp::AMO_LR;
  case AmoType::SC:      return MemOp::AMO_SC;
  case AmoType::AMOADD:  return MemOp::AMO_ADD;
  case AmoType::AMOSWAP: return MemOp::AMO_SWAP;
  case AmoType::AMOXOR:  return MemOp::AMO_XOR;
  case AmoType::AMOOR:   return MemOp::AMO_OR;
  case AmoType::AMOAND:  return MemOp::AMO_AND;
  case AmoType::AMOMIN:
  case AmoType::AMOMINU: return MemOp::AMO_MIN;
  case AmoType::AMOMAX:
  case AmoType::AMOMAXU: return MemOp::AMO_MAX;
  case AmoType::AMOCAS:  return MemOp::AMO_CAS; VX_FPAMO_OPS(VX_FPAMO_AMO_TO_MEMOP)
#ifdef VX_CFG_EXT_MBAR_ENABLE
  case AmoType::MBAR_ARRIVE:      return MemOp::MBAR_ARRIVE;
  case AmoType::MBAR_ARRIVE_TX:   return MemOp::MBAR_ARRIVE_TX;
  case AmoType::MBAR_EXPECT_TX:   return MemOp::MBAR_EXPECT_TX;
  case AmoType::MBAR_COMPLETE_TX: return MemOp::MBAR_COMPLETE_TX;
  case AmoType::MBAR_TEST_WAIT:   return MemOp::MBAR_TEST_WAIT;
  case AmoType::MBAR_TRY_WAIT:    return MemOp::MBAR_TRY_WAIT;
#else
#line 1247
#endif
  }
  std::abort();
}

// True for RVA MIN/MAX unsigned variants; carried as flags.amo_unsigned.
inline bool amo_is_unsigned(AmoType t) {
  return t == AmoType::AMOMINU || t == AmoType::AMOMAXU;
}

// Globally-unique per-hart id. Lower bits carry the most entropy
// (thread, then warp, then core) so the small per-bank reservation
// table sees fewer hash collisions.
inline uint32_t make_hart_id(uint32_t cid, uint32_t wid, uint32_t tid) {
  constexpr uint32_t LOG_WARPS   = log2ceil(VX_CFG_NUM_WARPS);
  constexpr uint32_t LOG_THREADS = log2ceil(VX_CFG_NUM_THREADS);
  return (cid << (LOG_WARPS + LOG_THREADS))
       | (wid << LOG_THREADS)
       | tid;
}

#ifdef VX_CFG_EXT_DXA_ENABLE
#ifdef VX_CFG_EXT_MBAR_ENABLE
// DXA copies that can complete on an mbarrier transaction count.
#define DXA_MBAR_ENABLE
#endif

// What a DXA write into a local memory carries for the copy's completion.
struct DxaWrTag {
  uint32_t xfer   = 0;  // the copy into one block it belongs to, unique per engine
  uint32_t writes = 0;  // on the copy's final write: all the writes of the copy
  uint32_t beat   = 0;      // the engine's row beat into this core, in emission order
  bool     last   = false;  // on every write of a copy's final beat
#ifdef DXA_MBAR_ENABLE
  bool     mode     = false;  // complete_tx on an mbarrier instead of a barrier event
  uint32_t mbar_off = 0;      // the mbarrier's doubleword offset in the local memory
  uint32_t tx_bytes = 0;
  uint32_t slot     = 0;      // the issuing block's CTA slot and its generation
  uint32_t gen      = 0;
  // A word a peer core's engine sent over the DLMEM network, which completes
  // through the ingress and not through this core's completion unit.
  bool     remote   = false;
  uint32_t src_core = 0;      // a copy into a peer core's block: the cluster-relative cores
  uint32_t dst_core = 0;
  // A bulk copy's access, which holds every bank it touches at once.
  bool     bulk     = false;
#else
#line 1286
#endif
};

// A DXA write the local memory has committed at its bank.
struct DxaWrCommit {
  DxaWrTag tag;
  bool     notify = false;  // the copy's final write; bar_id is then its raw barrier
  uint32_t bar_id = 0;
  uint64_t uuid   = 0;
};

#ifdef DXA_MBAR_ENABLE
constexpr uint32_t DXA_CTA_GEN_BITS = 4;

// A CTA slot change, from the dispatcher to the DXA's mirrors of the slots.
struct CtaSlotEvt {
  enum Kind : uint8_t { ADMIT, FREE, WARP };
  Kind     kind   = ADMIT;
  uint32_t slot   = 0;
  uint32_t gen    = 0;  // ADMIT: the slot's new generation
  uint32_t stride = 0;  // ADMIT: the slot pitch, in bytes
  uint32_t wid    = 0;  // WARP: a warp the block runs on
  dlmem_ref::Row row;   // ADMIT: the block's peer row
};
#else
#line 1309
#endif

#elif defined(VX_CFG_EXT_MBAR_ENABLE)
#line 1275
#else
#line 1267
#endif
struct MemReq {
  MemOp    op;
  uint64_t addr;
  std::shared_ptr<mem_block_t> data;
  uint64_t byteen = 0;
  // Comparand, read only by compare-and-swap. The data block carries the
  // swap value, so the comparand needs a field of its own.
  uint64_t amo_cmp = 0;
  uint32_t tag;
  uint32_t hart_id;
  uint64_t uuid;
  MemFlags flags;
#ifdef VX_CFG_EXT_DXA_ENABLE
  DxaWrTag dxa;
#elif defined(VX_CFG_EXT_MBAR_ENABLE)
#line 1287
#else
#line 1279
#endif

  MemReq(MemOp _op = MemOp::LD,
         uint64_t _addr = 0,
         const std::shared_ptr<mem_block_t>& _data = nullptr,
         uint64_t _byteen = 0,
         uint64_t _tag = 0,
         uint32_t _hart_id = 0,
         uint64_t _uuid = 0
  ) : op(_op)
    , addr(_addr)
    , data(_data)
    , byteen(_byteen)
    , tag(_tag)
    , hart_id(_hart_id)
    , uuid(_uuid)
  {}

  bool is_write() const { return memop_is_write(op); }
  AddrType addr_type() const { return get_addr_type(addr); }

  friend std::ostream &operator<<(std::ostream &os, const MemReq& req) {
    os << "op=" << req.op
       << ", addr=0x" << std::hex << req.addr << std::dec
       << ", type=" << req.addr_type()
       << ", tag=0x" << std::hex << req.tag << std::dec
       << ", hart_id=" << req.hart_id
       << ", flags=" << req.flags
       << " (#" << req.uuid << ")";
    return os;
  }
};

///////////////////////////////////////////////////////////////////////////////

struct MemRsp {
  uint64_t tag;
  uint32_t hart_id;
  uint64_t uuid;
  std::shared_ptr<mem_block_t> data;

  MemRsp(uint64_t _tag = 0,
         uint32_t _hart_id = 0,
         uint64_t _uuid = 0,
         const std::shared_ptr<mem_block_t>& _data = nullptr
  ) : tag(_tag)
    , hart_id(_hart_id)
    , uuid(_uuid)
    , data(_data)
  {}

  friend std::ostream &operator<<(std::ostream &os, const MemRsp& rsp) {
    os << "tag=0x" << std::hex << rsp.tag << std::dec << ", hart_id=" << rsp.hart_id;
    os << " (#" << rsp.uuid << ")";
    return os;
  }
};

///////////////////////////////////////////////////////////////////////////////

template <typename T>
class HashTable {
public:
  typedef T DataType;

  HashTable(uint32_t capacity)
    : entries_(capacity)
    , size_(0)
  {}

  bool empty() const {
    return (0 == size_);
  }

  bool full() const {
    return (size_ == entries_.size());
  }

  uint32_t size() const {
    return size_;
  }

  bool contains(uint32_t index) const {
    return entries_.at(index).first;
  }

  const T& at(uint32_t index) const {
    auto& entry = entries_.at(index);
    assert(entry.first);
    return entry.second;
  }

  T& at(uint32_t index) {
    auto& entry = entries_.at(index);
    assert(entry.first);
    return entry.second;
  }

  uint32_t allocate(const T& value) {
    for (uint32_t i = 0, n = entries_.size(); i < n; ++i) {
      auto& entry = entries_.at(i);
      if (!entry.first) {
        entry.first = true;
        entry.second = value;
        ++size_;
        return i;
      }
    }
    assert(false);
    return -1;
  }

  void release(uint32_t index) {
    auto& entry = entries_.at(index);
    assert(entry.first);
    entry.first = false;
    --size_;
  }

  void clear() {
    for (uint32_t i = 0, n = entries_.size(); i < n; ++i) {
      auto& entry = entries_.at(i);
      entry.first = false;
    }
    size_ = 0;
  }

private:
  std::vector<std::pair<bool, T>> entries_;
  uint32_t size_;
};

///////////////////////////////////////////////////////////////////////////////

template <typename T>
class TFifo : public SimObject<TFifo<T>> {
public:
  using Ptr = std::shared_ptr<TFifo<T>>;
  using Type = T;

  TFifo(const SimContext& ctx, const char* name, uint32_t delay, uint32_t capacity = 2)
    : SimObject<TFifo<T>>(ctx, name)
    , channel_(this, capacity)
    , delay_(delay) {
  }

  bool empty() const {
    return channel_.empty();
  }

  bool full() const {
    return channel_.full();
  }

  uint32_t size() const {
    return channel_.size();
  }

  bool try_push(const Type& value) {
    return channel_.try_send(value, delay_);
  }

  void push(const Type& value) {
    channel_.send(value, delay_);
  }

  const Type& peek() const {
    if (channel_.empty()) {
      throw std::runtime_error("FIFO is empty");
    }
    return channel_.peek();
  }

  void pop() {
    if (channel_.empty()) {
      throw std::runtime_error("FIFO is empty");
    }
    channel_.pop();
  }

private:
  SimChannel<Type> channel_;
  uint32_t delay_;

  friend class SimObject<TFifo<T>>;
};

///////////////////////////////////////////////////////////////////////////////

template <typename Type>
class TxArbiter : public SimObject<TxArbiter<Type>> {
public:
  using Ptr = std::shared_ptr<TxArbiter<Type>>;
  typedef Type ReqType;

  struct RspType {
    Type     data;
    uint32_t input;

    RspType(const Type& _data, uint32_t _input = 0)
      : data(_data)
      , input(_input)
    {}

    operator Type() const {
      return data;
    }
  };

  std::vector<SimChannel<ReqType>> Inputs;
  std::vector<SimChannel<RspType>> Outputs;

  TxArbiter(
    const SimContext& ctx,
    const char* name,
    ArbiterType type,
    uint32_t num_inputs,
    uint32_t num_outputs,
    uint32_t delay
  ) : SimObject<TxArbiter<Type>>(ctx, name)
    , Inputs(num_inputs, this)
    , Outputs(num_outputs, this)
    , delay_(delay)
    , lg2_num_reqs_(log2ceil((num_inputs + num_outputs - 1) / num_outputs))
    , arbiters_(num_outputs, {type, 1u << lg2_num_reqs_})
  {
    assert(num_inputs <= 64);
    assert(num_outputs <= 64);
    assert(num_inputs >= num_outputs);

    // bypass mode
    if (num_inputs == num_outputs) {
      for (uint32_t i = 0; i < num_inputs; ++i) {
        Inputs.at(i).bind(&Outputs.at(i));
      }
    }
  }

  TxArbiter(
    const SimContext& ctx,
    const char* name,
    ArbiterType type,
    uint32_t num_inputs,
    uint32_t num_outputs
  ) : TxArbiter<Type>(ctx, name, type, num_inputs, num_outputs,
      ((num_inputs > 2) || (num_outputs > 2)) ? 1 : 0)
  {}

protected:
  void on_reset();
  void on_tick();

  uint32_t delay_;
  uint32_t lg2_num_reqs_;
  std::vector<Arbiter> arbiters_;

  friend class SimObject<TxArbiter<Type>>;
};

template <typename Type>
void TxArbiter<Type>::on_reset() {
  for (auto& arb : arbiters_) {
    arb.reset();
  }
}

template <typename Type>
void TxArbiter<Type>::on_tick() {
  uint32_t I = Inputs.size();
  uint32_t O = Outputs.size();
  uint32_t R = 1 << lg2_num_reqs_;

  // bypass mode: inputs are forwarded to outputs at bind time; this object
  // never has per-cycle work.
  if (I == O) {
    this->tick_sleep();
    return;
  }

  // process inputs
  for (uint32_t o = 0; o < O; ++o) {
    BitVector<> requests(R);
    for (uint32_t r = 0; r < R; ++r) {
      uint32_t i = o * R + r;
      if (i >= I)
        continue;
      requests.set(r, !Inputs.at(i).empty());
    }
    if (requests.any()) {
      uint32_t g = arbiters_.at(o).grant(requests);
      uint32_t i = o * R + g;
      auto& req_in = Inputs.at(i);
      auto& req = req_in.peek();
      if (Outputs.at(o).try_send(RspType(req, i), delay_)) {
        DT(4, this->name() << " req" << i << "_" << o << ": " << req);
        req_in.pop();
      }
    }
  }

  // sleep when no input holds a queued or in-flight request; any reserve()
  // toward an input channel re-arms the tick.
  bool idle = true;
  for (uint32_t i = 0; i < I; ++i) {
    idle &= (Inputs.at(i).size() == 0);
  }
  if (idle) {
    this->tick_sleep();
  }
}

///////////////////////////////////////////////////////////////////////////////

template <typename Type>
class TxCrossBar : public SimObject<TxCrossBar<Type>> {
public:
  using Ptr = std::shared_ptr<TxCrossBar<Type>>;
  typedef Type ReqType;

  struct RspType {
    Type     data;
    uint32_t input;

    RspType(const Type& _data, uint32_t _input= 0)
      : data(_data)
      , input(_input)
    {}

    operator Type() const {
      return data;
    }
  };

  std::vector<SimChannel<ReqType>> Inputs;
  std::vector<SimChannel<RspType>> Outputs;

  TxCrossBar(
    const SimContext& ctx,
    const char* name,
    ArbiterType type,
    uint32_t num_inputs,
    uint32_t num_outputs,
    std::function<uint32_t(const Type& req)> output_sel,
    uint32_t delay
  )
    : SimObject<TxCrossBar<Type>>(ctx, name)
    , Inputs(num_inputs, this)
    , Outputs(num_outputs, this)
    , type_(type)
    , delay_(delay)
    , lg2_outputs_(log2ceil(num_outputs))
    , output_sel_(output_sel)
    , prio_begin_(num_inputs)
    , rr_next_(num_outputs, 0)
    , collisions_(0) {
    __assert(type == ArbiterType::Priority || type == ArbiterType::RoundRobin,
             "TxCrossBar supports Priority and RoundRobin arbitration only");
    assert(ispow2(num_outputs));
    assert(output_sel != nullptr);

    // bypass mode
    if (num_inputs == 1 && num_outputs == 1) {
      Inputs.at(0).bind(&Outputs.at(0));
    }
  }

  TxCrossBar(
    const SimContext& ctx,
    const char* name,
    ArbiterType type,
    uint32_t num_inputs,
    uint32_t num_outputs,
    std::function<uint32_t(const Type& req)> output_sel
  ) : TxCrossBar<Type>(ctx, name, type, num_inputs, num_outputs,
      output_sel, ((num_inputs > 2) || (num_outputs > 2)) ? 1 : 0)
  {}

  // Inputs [first, num_inputs) win their output outright, lowest index first,
  // ahead of the inputs the crossbar's policy arbitrates.
  void set_priority_inputs(uint32_t first) {
    __assert(first <= Inputs.size(), "priority inputs out of range");
    prio_begin_ = first;
    std::fill(rr_next_.begin(), rr_next_.end(), 0);
  }

  uint64_t collisions() const {
    return collisions_;
  }
#ifdef VX_CFG_EXT_DXA_ENABLE

  // A gate holding inputs back: `begin` sees the inputs before each cycle's
  // arbitration, and an input `admit` refuses sits that cycle out.
  void set_input_gate(std::function<void(const std::vector<SimChannel<ReqType>>&)> begin,
                      std::function<bool(uint32_t, const ReqType&)> admit) {
    gate_begin_ = std::move(begin);
    gate_admit_ = std::move(admit);
  }

  // Whether `input` would win its output this cycle, with the inputs `absent`
  // names left out of the arbitration.
  bool would_win(uint32_t input, const std::function<bool(uint32_t)>& absent) const {
    const auto& rin = Inputs.at(input);
    if (rin.empty() || absent(input)) {
      return false;
    }
    const uint32_t I = Inputs.size();
    const uint32_t o = (lg2_outputs_ != 0) ? output_sel_(rin.peek()) : 0;
    if (Outputs.at(o).full()) {
      return false;
    }
    const uint32_t P = prio_begin_;
    const uint32_t num_prio = I - P;
    for (uint32_t k = 0; k < I; ++k) {
      uint32_t i = (k < num_prio) ? (P + k) : (rr_next_[o] + (k - num_prio));
      if (k >= num_prio && i >= P) {
        i -= P;
      }
      const auto& req_in = Inputs.at(i);
      if (req_in.empty() || absent(i)) {
        continue;
      }
      if (lg2_outputs_ != 0 && output_sel_(req_in.peek()) != o) {
        continue;
      }
      return i == input;
    }
    return false;
  }
#elif defined(VX_CFG_EXT_MBAR_ENABLE)
#line 1674
#else
#line 1666
#endif

protected:
  void on_reset() {
    // The first round-robin grant goes to input 0, as the RTL arbiter's does.
    std::fill(rr_next_.begin(), rr_next_.end(), 0);
  }
  void on_tick();

  ArbiterType type_;
  uint32_t delay_;
  uint32_t lg2_outputs_;
  std::function<uint32_t(const Type& req)> output_sel_;
  uint32_t prio_begin_;
  std::vector<uint32_t> rr_next_; // per output: first arbitrated input to scan
  uint64_t collisions_;
#ifdef VX_CFG_EXT_DXA_ENABLE
  std::function<void(const std::vector<SimChannel<ReqType>>&)> gate_begin_;
  std::function<bool(uint32_t, const ReqType&)> gate_admit_;
#elif defined(VX_CFG_EXT_MBAR_ENABLE)
#line 1689
#else
#line 1681
#endif

  friend class SimObject<TxCrossBar<Type>>;
};

template <typename Type>
void TxCrossBar<Type>::on_tick() {
  uint32_t I = Inputs.size();
  uint32_t O = Outputs.size();
  if (I == 1 && O == 1) {
    this->tick_sleep();
    return;
  }

  uint32_t P = prio_begin_;
  uint32_t num_prio = I - P;
#ifdef VX_CFG_EXT_DXA_ENABLE
  if (gate_begin_) {
    gate_begin_(Inputs);
  }
#elif defined(VX_CFG_EXT_MBAR_ENABLE)
#line 1704
#else
#line 1696
#endif

  // process incoming requests
  for (uint32_t o = 0; o < O; ++o) {
    // Scan the priority inputs lowest first, then the arbitrated inputs from
    // this output's round-robin pointer (always 0 under Priority).
    int32_t input_idx = -1;
    bool has_collision = false;
    for (uint32_t k = 0; k < I; ++k) {
      uint32_t i;
      if (k < num_prio) {
        i = P + k;
      } else {
        i = rr_next_[o] + (k - num_prio);
        if (i >= P) {
          i -= P;
        }
      }
      auto& req_in = Inputs.at(i);
      if (req_in.empty()) {
        continue;
      }
      // skip if input is not going to current output
      if (lg2_outputs_ != 0 && output_sel_(req_in.peek()) != o) {
        continue;
      }
#ifdef VX_CFG_EXT_DXA_ENABLE
      if (gate_admit_ && !gate_admit_(i, req_in.peek())) {
        continue;
      }
#elif defined(VX_CFG_EXT_MBAR_ENABLE)
#line 1729
#else
#line 1721
#endif
      if (input_idx != -1) {
        has_collision = true;
        break;
      }
      input_idx = i;
    }
    if (input_idx != -1) {
      auto& req_in = Inputs.at(input_idx);
      auto& req = req_in.peek();
      if (Outputs.at(o).try_send(RspType(req, input_idx), delay_)) {
        DT(4, this->name() << " req" << input_idx << "_" << o << ": " << req);
        req_in.pop();
        // The pointer moves only on acceptance, as the RTL arbiter's state
        // updates only on grant_ready: a blocked output keeps its turn order.
        if (type_ == ArbiterType::RoundRobin && uint32_t(input_idx) < P) {
          rr_next_[o] = (uint32_t(input_idx) + 1 == P) ? 0 : (input_idx + 1);
        }
      }
      collisions_ += has_collision;
    }
  }

  bool idle = true;
  for (uint32_t i = 0; i < I; ++i) {
    idle &= (Inputs.at(i).size() == 0);
  }
  if (idle) {
    this->tick_sleep();
  }
}

///////////////////////////////////////////////////////////////////////////////

template <typename Req, typename Rsp>
class TxRxArbiter : public SimObject<TxRxArbiter<Req, Rsp>> {
public:
  using Ptr = std::shared_ptr<TxRxArbiter<Req, Rsp>>;
  typedef Req ReqType;
  typedef Rsp RspType;

  std::vector<SimChannel<Req>>  ReqIn;
  std::vector<SimChannel<Rsp>>  RspOut;

  std::vector<SimChannel<Req>>  ReqOut;
  std::vector<SimChannel<Rsp>>  RspIn;

  TxRxArbiter(
    const SimContext& ctx,
    const char* name,
    ArbiterType type,
    uint32_t num_inputs,
    uint32_t num_outputs,
    uint32_t req_delay,
    uint32_t rsp_delay
  )
    : SimObject<TxRxArbiter<Req, Rsp>>(ctx, name)
    , ReqIn(num_inputs, this)
    , RspOut(num_inputs, this)
    , ReqOut(num_outputs, this)
    , RspIn(num_outputs, this)
    , arbiter_(nullptr)
    , rsp_delay_(rsp_delay)
    , lg2_num_reqs_(log2ceil((num_inputs + num_outputs - 1) / num_outputs))
  {
    if (num_inputs != num_outputs) {
      arbiter_ = ReqArb::Create(name, type, num_inputs, num_outputs, req_delay);
      for (uint32_t i = 0; i < num_inputs; ++i) {
        ReqIn.at(i).bind(&arbiter_->Inputs.at(i));
      }
      for (uint32_t o = 0; o < num_outputs; ++o) {
        arbiter_->Outputs.at(o).bind(&ReqOut.at(o),
          [lg2_num_reqs = lg2_num_reqs_](const typename ReqArb::RspType& arb_rsp) {
            Req req(arb_rsp.data);
            if (lg2_num_reqs != 0) {
              uint32_t r = arb_rsp.input & ((1 << lg2_num_reqs) - 1);
              req.tag = (req.tag << lg2_num_reqs) | r;
            }
            return req;
          });
      }
    } else {
      // bypass mode
      for (uint32_t i = 0; i < num_inputs; ++i) {
        ReqIn.at(i).bind(&ReqOut.at(i));
        RspIn.at(i).bind(&RspOut.at(i));
      }
    }
  }

  TxRxArbiter(
    const SimContext& ctx,
    const char* name,
    ArbiterType type,
    uint32_t num_inputs,
    uint32_t num_outputs
  ) : TxRxArbiter<Req, Rsp>(ctx, name, type, num_inputs, num_outputs,
      ((num_inputs > 2) || (num_outputs > 2)) ? 1 : 0,
      ((num_inputs > 2) || (num_outputs > 2)) ? 1 : 0)
  {}

protected:
  void on_reset() {
    //--
  }
  void on_tick();

  typedef TxArbiter<Req> ReqArb;

  typename ReqArb::Ptr arbiter_;
  uint32_t rsp_delay_;
  uint32_t lg2_num_reqs_;

  friend class SimObject<TxRxArbiter<Req, Rsp>>;
};

template <typename Req, typename Rsp>
void TxRxArbiter<Req, Rsp>::on_tick() {
  // bypass mode: all channels are forwarded at bind time.
  if (!arbiter_) {
    this->tick_sleep();
    return;
  }

  uint32_t O = ReqOut.size();
  uint32_t R = 1 << lg2_num_reqs_;

  // process outgoing responses
  bool idle = true;
  for (uint32_t o = 0; o < O; ++o) {
    auto& rsp_in = RspIn.at(o);
    if (!rsp_in.empty()) {
      auto& rsp = rsp_in.peek();
      uint32_t r = 0;
      Rsp out_rsp(rsp);
      if (lg2_num_reqs_ != 0) {
        r = rsp.tag & (R-1);
        out_rsp.tag = rsp.tag >> lg2_num_reqs_;
      }
      uint32_t i = o * R + r;
      if (RspOut.at(i).try_send(out_rsp, rsp_delay_)) {
        DT(4, this->name() << " rsp" << o << "_" << i << ": " << out_rsp);
        rsp_in.pop();
      }
    }
    idle &= (rsp_in.size() == 0);
  }
  if (idle) {
    this->tick_sleep();
  }
}

///////////////////////////////////////////////////////////////////////////////

template <typename Req, typename Rsp>
class TxRxCrossBar : public SimObject<TxRxCrossBar<Req, Rsp>> {
public:
  using Ptr = std::shared_ptr<TxRxCrossBar<Req, Rsp>>;
  typedef Req ReqType;
  typedef Rsp RspType;

  std::vector<SimChannel<Req>> ReqIn;
  std::vector<SimChannel<Rsp>> RspOut;

  std::vector<SimChannel<Req>> ReqOut;
  std::vector<SimChannel<Rsp>> RspIn;

  TxRxCrossBar(
    const SimContext& ctx,
    const char* name,
    ArbiterType req_type,
    ArbiterType rsp_type,
    uint32_t num_inputs,
    uint32_t num_outputs,
    std::function<uint32_t(const Req& req)> output_sel,
    uint32_t req_delay,
    uint32_t rsp_delay
  )
    : SimObject<TxRxCrossBar<Req, Rsp>>(ctx, name)
    , ReqIn(num_inputs, this)
    , RspOut(num_inputs, this)
    , ReqOut(num_outputs, this)
    , RspIn(num_outputs, this)
    , crossbar_(nullptr)
    , rsp_type_(rsp_type)
    , rsp_last_(num_inputs, num_outputs - 1)
    , rsp_delay_(rsp_delay)
    , lg2_inputs_(log2ceil(num_inputs)) {
    __assert(rsp_type == ArbiterType::Priority || rsp_type == ArbiterType::RoundRobin,
             "TxRxCrossBar supports Priority and RoundRobin response arbitration only");

    if (num_inputs != 1 || num_outputs != 1) {
      crossbar_ = ReqXbar::Create(name, req_type, num_inputs, num_outputs, output_sel, req_delay);
      for (uint32_t i = 0; i < num_inputs; ++i) {
        ReqIn.at(i).bind(&crossbar_->Inputs.at(i));
      }
      for (uint32_t o = 0; o < num_outputs; ++o) {
        crossbar_->Outputs.at(o).bind(&ReqOut.at(o),
          [lg2_inputs = lg2_inputs_](const typename ReqXbar::RspType& xbar_rsp) {
            Req req(xbar_rsp.data);
            if (lg2_inputs != 0) {
              req.tag = (req.tag << lg2_inputs) | xbar_rsp.input;
            }
            return req;
          });
      }
    } else {
      // bypass mode
      ReqIn.at(0).bind(&ReqOut.at(0));
      RspIn.at(0).bind(&RspOut.at(0));
    }
  }

  TxRxCrossBar(
    const SimContext& ctx,
    const char* name,
    ArbiterType req_type,
    ArbiterType rsp_type,
    uint32_t num_inputs,
    uint32_t num_outputs,
    std::function<uint32_t(const Req& req)> output_sel
  ) : TxRxCrossBar<Req, Rsp>(ctx, name, req_type, rsp_type, num_inputs, num_outputs, output_sel,
      ((num_inputs > 2) || (num_outputs > 2)) ? 1 : 0,
      ((num_inputs > 2) || (num_outputs > 2)) ? 1 : 0)
  {}

  void set_priority_inputs(uint32_t first) {
    if (crossbar_) {
      crossbar_->set_priority_inputs(first);
    }
  }

  uint64_t collisions() const {
    if (crossbar_) {
      return crossbar_->collisions();
    }
    return 0;
  }
#ifdef VX_CFG_EXT_DXA_ENABLE

  void set_input_gate(std::function<void(const std::vector<SimChannel<Req>>&)> begin,
                      std::function<bool(uint32_t, const Req&)> admit) {
    if (crossbar_) {
      crossbar_->set_input_gate(std::move(begin), std::move(admit));
    }
  }

  bool would_win(uint32_t input, const std::function<bool(uint32_t)>& absent) const {
    return crossbar_ && crossbar_->would_win(input, absent);
  }
#elif defined(VX_CFG_EXT_MBAR_ENABLE)
#line 1966
#else
#line 1958
#endif

protected:
  void on_reset() {
    // The first round-robin grant goes to output 0, as the RTL arbiter's does.
    std::fill(rsp_last_.begin(), rsp_last_.end(), uint32_t(RspIn.size() - 1));
  }
  void on_tick();

  typedef TxCrossBar<Req> ReqXbar;

  typename ReqXbar::Ptr crossbar_;
  ArbiterType rsp_type_;
  std::vector<uint32_t> rsp_last_; // per input: last output granted
  uint32_t rsp_delay_;
  uint32_t lg2_inputs_;

  friend class SimObject<TxRxCrossBar<Req, Rsp>>;
};

template <typename Req, typename Rsp>
void TxRxCrossBar<Req, Rsp>::on_tick() {
  // bypass mode: all channels are forwarded at bind time.
  if (!crossbar_) {
    this->tick_sleep();
    return;
  }

  uint32_t I = ReqIn.size();
  uint32_t O = ReqOut.size();
  uint32_t R = 1 << lg2_inputs_;

  // process outgoing responses: each input arbitrates its own outputs, and its
  // round-robin pointer moves only on acceptance, as the RTL's per-output
  // VX_stream_arb updates only on grant_ready.
  for (uint32_t i = 0; i < I; ++i) {
    int32_t g = -1;
    for (uint32_t k = 1; k <= O; ++k) {
      uint32_t o = (rsp_type_ == ArbiterType::RoundRobin) ? ((rsp_last_[i] + k) % O) : (k - 1);
      auto& rsp_in = RspIn.at(o);
      if (rsp_in.empty()) {
        continue;
      }
      // skip if response is not going to current input
      if (lg2_inputs_ != 0 && (rsp_in.peek().tag & (R-1)) != i) {
        continue;
      }
      g = o;
      break;
    }
    if (g == -1) {
      continue;
    }
    auto& rsp_in = RspIn.at(g);
    auto& rsp = rsp_in.peek();
    Rsp out_rsp(rsp);
    if (lg2_inputs_ != 0) {
      out_rsp.tag = rsp.tag >> lg2_inputs_;
    }
    if (RspOut.at(i).try_send(out_rsp, rsp_delay_)) {
      DT(4, this->name() << " rsp" << g << "_" << i << ": " << out_rsp);
      rsp_in.pop();
      rsp_last_[i] = g;
    }
  }

  bool idle = true;
  for (uint32_t o = 0; o < O; ++o) {
    idle &= (RspIn.at(o).size() == 0);
  }
  if (idle) {
    this->tick_sleep();
  }
}

///////////////////////////////////////////////////////////////////////////////

// Global-barrier control messages, carried on core <-> cluster event links.
struct GbarArrive {
  uint32_t bar_id;
  uint32_t count;
  uint32_t core_id;
#ifdef VX_CFG_EXT_DLMEM_ENABLE
  uint32_t kind = 0;     // GBAR_KIND_* of VX_gpu_pkg; 0 is a barrier arrival
  uint32_t gang_id = 0, epoch = 0;  // valid only for a SPREAD gang of K > 1
  uint32_t slot = 0;     // CTA_DONE: the freed CTA slot
  bool     arrived = false;  // CTA_DONE: the block's arrival counts in its gang's open phase
#endif
};

struct GbarResume {
  uint32_t bar_id;
#ifdef VX_CFG_EXT_DLMEM_ENABLE
  uint32_t kind = 0;     // GBAR_KIND_BAR or GBAR_KIND_CBAR
  uint32_t gang_id = 0;  // CBAR: the released gang and its epoch
  uint32_t epoch = 0;
#endif
};

// Fragment-work-distributor control messages, carried on raster-core <-> core
// event links.
struct FwdArm {
  Word frag_entry;
  Word frag_param;
};

struct FwdDone {
  uint32_t core_id;
};

///////////////////////////////////////////////////////////////////////////////

using LsuArbiter  = TxRxArbiter<LsuReq, LsuRsp>;
using MemArbiter  = TxRxArbiter<MemReq, MemRsp>;
using MemCrossBar = TxRxCrossBar<MemReq, MemRsp>;
using MemReqSlice = RegSlice<MemReq>;
using MemRspSlice = RegSlice<MemRsp>;

}
