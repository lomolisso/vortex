// Copyright © 2019-2026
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

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include "types.h"
#include "mem/sm2sm.h"
#include "packet_ref.h"

namespace vortex {

// VX_dlmem_pkg's endpoint sizes.
constexpr uint32_t DLMEM_INGRESS_SLOTS = VX_CFG_DLMEM_INGRESS_SLOTS;
constexpr uint32_t DLMEM_WT_MAX = VX_CFG_DLMEM_PENDING_SIZE + (VX_CFG_LSU_QUEUE_IN_SIZE + 3) * VX_CFG_NUM_LSU_LANES;

constexpr uint32_t dlmem_clog2(uint64_t x) {
  uint32_t n = 0;
  while ((uint64_t(1) << n) < x) {
    ++n;
  }
  return n;
}

// The access tracker's largest count, 2^DLMEM_WT_W - 1.
constexpr uint32_t DLMEM_WT_LIMIT = (1u << dlmem_clog2(uint64_t(DLMEM_WT_MAX) + 1)) - 1;

// VX_dlmem_pkg's bound on one warp's local-access lanes between the
// translation and their bank commit, with the RTL crossbar's arbiter groups
// (VX_stream_arb's MAX_FANOUT is 8); per bank, an atomic in its read and
// write-back stages on top of the store path.
constexpr uint32_t DLMEM_LACC_XB_IN = VX_CFG_NUM_LSU_BLOCKS * VX_CFG_NUM_LSU_LANES + 1;
constexpr uint32_t DLMEM_LACC_XB_G1 = (DLMEM_LACC_XB_IN > 12) ? (DLMEM_LACC_XB_IN + 7) / 8 : 0;
constexpr uint32_t DLMEM_LACC_XB_G2 = (DLMEM_LACC_XB_G1 > 12) ? (DLMEM_LACC_XB_G1 + 7) / 8 : 0;
static_assert(DLMEM_LACC_XB_G2 <= 12, "the local-access bound covers at most three crossbar arbiter levels");
constexpr uint32_t DLMEM_LACC_MAX = (VX_CFG_LSU_QUEUE_IN_SIZE + 3) * VX_CFG_NUM_LSU_LANES
                                  + (5 + 2 * (DLMEM_LACC_XB_G1 + DLMEM_LACC_XB_G2)) * VX_CFG_LMEM_NUM_BANKS;

// The local-access tracker's largest count, 2^DLMEM_LACC_W - 1.
constexpr uint32_t DLMEM_LACC_LIMIT = (1u << dlmem_clog2(uint64_t(DLMEM_LACC_MAX) + 1)) - 1;

// Bytes of one 128-B line of shared memory.
struct DlmemLine {
  packet_ref::Line     data{};
  packet_ref::ByteMask mask;
};

// A request to another SM; the network takes it to `dst`, the target SM.
struct DlmemReqPkt : public Sm2SmPkt {
  uint32_t src = 0;                    // requesting core, the response's dst
  MemOp    op = MemOp::LD;             // LD, ST or a read-modify-write atomic
  uint64_t lmem_addr = 0;              // byte address in the target's local memory
  std::shared_ptr<mem_block_t> data;   // store data or AMO rhs, block-positioned
  uint64_t byteen = 0;
  uint64_t amo_cmp = 0;
  uint32_t hart_id = 0;
  MemFlags flags;
  uint32_t tag = 0;                    // LD/AMO: source pending index; ST: phase of its release
  uint64_t uuid = 0;                   // trace only; the RTL packet carries none
#ifdef VX_CFG_EXT_DXA_ENABLE
  // From a peer's TMA engine. The tag
  // is the destination slot. A copy's writes of one line come as one packet
  // (op ST, `line` instead of `data`), a reduction's elements one by one.
  bool     dxa = false;
  std::shared_ptr<const DlmemLine> line;
#endif
  // An st.async (op ST), a red.async (op AMO_ADD) or a packet of the engine:
  // once its access has committed, the ingress applies complete_tx of its bytes
  // to the mbarrier at mbar_addr, a byte address in the target's local memory.
  // Nothing else tells of it: no reply and no acknowledgement.
  bool     mbar_valid = false;
  uint64_t mbar_addr = 0;

  // On the links between the SMs. A lane's bytes and what an atomic brings
  // along share the sector of its address.
  uint32_t flits() const {
  #ifdef VX_CFG_EXT_DXA_ENABLE
    if (line) {
      auto code = packet_ref::code_bytes(line->mask);
      return packet_ref::req_len(packet_ref::SM_WR, code.smask, code.bytes, VX_CFG_SM2SM_FLIT_BYTES);
    }
  #endif
    return 1;
  }

  uint32_t path_key() const { return uint32_t(lmem_addr / packet_ref::LINE_SIZE); }

  friend std::ostream& operator<<(std::ostream& os, const DlmemReqPkt& p) {
#ifdef VX_CFG_EXT_DXA_ENABLE
    if (p.dxa) {
      os << "dxa-" << (p.line ? "line" : "elem") << ", ";
    }
#endif
    os << "src=" << p.src << ", dst=" << p.dst << ", op=" << p.op
       << ", addr=0x" << std::hex << p.lmem_addr << std::dec
       << ", tag=" << p.tag << " (#" << p.uuid << ")";
    if (p.mbar_valid) {
      os << ", mbar=0x" << std::hex << p.mbar_addr << std::dec;
    }
    return os;
  }
};

// A reply to another SM; `dst` is the requesting SM.
struct DlmemRspPkt : public Sm2SmPkt {
  bool     ack = false;                // `count` stores of phase `tag` committed; no data
  uint32_t tag = 0;
  uint32_t count = 0;
  std::shared_ptr<mem_block_t> data;   // the bank's response block for LD/AMO
  uint64_t uuid = 0;

  uint32_t flits() const { return 1; }
  uint32_t path_key() const { return ack ? (count << 1 | tag) : tag; }   // the header's tag

  friend std::ostream& operator<<(std::ostream& os, const DlmemRspPkt& p) {
    os << "dst=" << p.dst << ", " << (p.ack ? "ack" : "data")
       << ", tag=" << p.tag;
    if (p.ack)
      os << ", count=" << p.count;
    os << " (#" << p.uuid << ")";
    return os;
  }
};

} // namespace vortex
