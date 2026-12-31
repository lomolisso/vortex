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
    c.row[0]  = {cpcs, VX_CFG_SMS_PER_CPC, 1, VX_CFG_NOC_CPC_QUEUE, VX_CFG_NOC_CPC_QUEUE_SRAM != 0};
    c.row[1]  = {VX_CFG_MPS_PER_PARTITION, slices, 1, VX_CFG_NOC_MP_QUEUE, VX_CFG_NOC_MP_QUEUE_SRAM != 0};
    c.stages  = {{VX_CFG_NOC_STAGES_SM, VX_CFG_NOC_STAGES_LANE, VX_CFG_NOC_STAGES_SLICE}};
  } else {
    c.max_len = 1;
    c.row[0]  = {VX_CFG_MPS_PER_PARTITION, slices, 1, VX_CFG_NOC_REPLY_QUEUE, false};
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
inline uint32_t noc_dst(const NocRspPkt& p) {
  static const hier::Shape shape = noc_hier();
  auto at = hier::decode(shape, p.hdr.dst.index);
  return ((at.gpc * shape.cpcs_per_gpc + at.cpc) * shape.tpcs_per_cpc + at.tpc_slot) * shape.sms_per_tpc + at.parity;
}

} // namespace vortex
