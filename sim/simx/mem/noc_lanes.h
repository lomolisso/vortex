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

#include "noc_adapter.h"
#include "noc_xbar.h"
#include "vx_hier.h"

namespace vortex {

// The shape of a partition's network (hw/rtl/noc/VX_noc_lane_pkg.sv): one switch per
// direction in every CPC and in every memory partition (MP), and the lanes between them.

inline hier::Shape noc_hier() {
  return hier::shape_of(VX_CFG_NUM_PARTITIONS, VX_CFG_NUM_CLUSTERS, VX_CFG_CPCS_PER_GPC,
                        NUM_SOCKETS * VX_CFG_SOCKET_SIZE, VX_CFG_SOCKET_SIZE);
}

// The first row are the switches at the sources: CPCs for requests, MPs for replies.
inline xbar_ref::NetCfg noc_net(bool request) {
  const uint32_t cpcs = VX_CFG_NUM_CLUSTERS / VX_CFG_NUM_PARTITIONS * VX_CFG_CPCS_PER_GPC;
  const uint32_t slices = VX_CFG_LTCS_PER_MP * VX_CFG_SLICES_PER_LTC;
  xbar_ref::NetCfg c;
  c.lanes    = VX_CFG_NOC_LANES;
  c.ser      = VX_CFG_NOC_LINK_SER;
  c.clk_div  = VX_CFG_NOC_LINK_CLK_DIV;
  c.clk_mul  = VX_CFG_NOC_LINK_CLK_MUL;
  c.ends_too = false;
  if (request) {
    c.max_len = packet_ref::REQ_MAX_LEN;
    c.share   = VX_CFG_NOC_SLICE_QUEUES != 0;
    c.places  = VX_CFG_NOC_REPLY_PLACES ? VX_CFG_NOC_REPLY_QUEUE : 0;
    c.row[0]  = {cpcs, VX_CFG_SMS_PER_CPC, 1, VX_CFG_NOC_CPC_QUEUE, VX_CFG_NOC_CPC_QUEUE_SRAM != 0};
    c.row[1]  = {VX_CFG_MPS_PER_PARTITION, slices, 1, VX_CFG_NOC_MP_QUEUE, VX_CFG_NOC_MP_QUEUE_SRAM != 0};
    c.stages  = {{VX_CFG_NOC_STAGES_SM, VX_CFG_NOC_STAGES_LANE, VX_CFG_NOC_STAGES_SLICE}};
  } else {
    c.max_len = 1;
    c.row[0]  = {VX_CFG_MPS_PER_PARTITION, slices, 1, VX_CFG_NOC_REPLY_QUEUE, VX_CFG_NOC_REPLY_QUEUE_SRAM != 0};
    c.reports = VX_CFG_NOC_REPLY_PLACES != 0;
    c.row[1]  = {cpcs, VX_CFG_SMS_PER_CPC, VX_CFG_NOC_EGRESS_BLOCKS, VX_CFG_NOC_EGRESS_QUEUE, false};
    c.stages  = {{VX_CFG_NOC_STAGES_SLICE, VX_CFG_NOC_STAGES_LANE, VX_CFG_NOC_STAGES_SM}};
  }
  __assert(c.refused() == nullptr, c.refused());
  return c;
}

// The slice's number in its partition.
inline uint32_t noc_dst(const NocReqPkt& p) { return p.hdr.dst.index; }

// The SM's place among the ends of the CPCs' switches (VX_noc_sm_place): its index
// counts the CPCs of a GPC before the TPCs of a CPC.
inline uint32_t noc_sm_end(uint32_t index) {
  static const hier::Shape shape = noc_hier();
  auto at = hier::decode(shape, index);
  return ((at.gpc * shape.cpcs_per_gpc + at.cpc) * shape.tpcs_per_cpc + at.tpc_slot) * shape.sms_per_tpc + at.parity;
}

inline uint32_t noc_dst(const NocRspPkt& p) { return noc_sm_end(p.hdr.dst.index); }

// The ends a push goes to, bit k for noc_dst + k; 0 for a reply that goes to dst alone.
// The packet numbers them as SM indices from the first one of a GPC on.
inline uint64_t noc_set(const NocRspPkt& p) {
  const auto& h = p.hdr;
  if (h.op != packet_ref::PUSH)
    return 0;
  const uint32_t gpc_sms = VX_CFG_CPCS_PER_GPC * VX_CFG_SMS_PER_CPC;
  __assert(VX_CFG_NOC_MULTICAST != 0, "a push to SM " << h.dst.index << ", and VX_CFG_NOC_MULTICAST is 0");
  __assert(h.rmask != 0 && uint64_t(h.rmask) >> gpc_sms == 0 && h.dst.index % gpc_sms == 0, "a push to set " << std::hex << h.rmask << std::dec << " from SM " << h.dst.index);
  uint64_t set = 0;
  for (uint32_t k = 0; k < gpc_sms; ++k) {
    if (h.rmask >> k & 1)
      set |= uint64_t(1) << (noc_sm_end(h.dst.index + k) - noc_sm_end(h.dst.index));
  }
  return set;
}

// The place that a request takes in the reply store of its slice. It comes back with the
// SM that the reply names.
inline uint32_t noc_need(const NocReqPkt& p) {
  const auto& h = p.hdr;
  if (h.op == packet_ref::RD_PUSH) {
    __assert(h.tag == h.rqst.index, "a push of SM " << h.rqst.index << " names SM " << h.tag << " as its issuer");
    return xbar_ref::NEED_PUSH;
  }
  if (!packet_ref::has_reply(h.op, h.ackw))
    return xbar_ref::NEED_NONE;
  __assert(h.ret.part == h.rqst.part && h.ret.kind == h.rqst.kind && h.ret.index == h.rqst.index, "SM " << h.rqst.index << " asks for a reply to somebody else");
  return xbar_ref::NEED_ANSWER;
}

// Whose place a reply had (NocSwitch::PlaceOf).
inline uint32_t noc_place(const NocRspPkt& p) {
  const bool push = p.hdr.op == packet_ref::PUSH;
  const uint32_t sm = push ? p.hdr.tag : p.hdr.dst.index;
  __assert(sm < VX_CFG_NUM_SMS / VX_CFG_NUM_PARTITIONS, "a reply names SM " << sm);
  return noc_sm_end(sm) / VX_CFG_SMS_PER_CPC << 1 | push;
}

} // namespace vortex
