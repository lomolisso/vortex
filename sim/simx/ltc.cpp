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

#include "ltc.h"
#include "constants.h"
#include "hier_table.h"
#ifdef VX_CFG_NOC_XBAR_ENABLE
#include "l2_slice_unit.h"
#include "traffic_taps.h"
#endif

using namespace vortex;

#ifdef VX_CFG_NOC_XBAR_ENABLE
Ltc::Ltc(const SimContext& ctx, const char* name, uint32_t partition_id, uint32_t ltc_id, uint32_t credits)
  : SimObject<Ltc>(ctx, name)
  , hub_req_out(VX_CFG_SLICES_PER_LTC, this)
  , hub_rsp_in(VX_CFG_SLICES_PER_LTC, this)
  , ltc_id_(ltc_id) {
  const uint32_t ltc = partition_id * VX_CFG_MPS_PER_PARTITION * VX_CFG_LTCS_PER_MP + ltc_id;
  HIER_ROW("HIER VX_ltc %d in VX_mp %d: %d VX_l2_slice, %d memory ports\n", ltc, ltc / VX_CFG_LTCS_PER_MP,
           VX_CFG_SLICES_PER_LTC, VX_CFG_SLICES_PER_LTC * VX_CFG_L2_MEM_PORTS);
  char sname[100];
  for (uint32_t i = 0; i < VX_CFG_SLICES_PER_LTC; ++i) {
    const uint32_t s = ltc_id * VX_CFG_SLICES_PER_LTC + i;
    HIER_ROW("HIER VX_l2_slice %d in VX_ltc %d: %d memory ports\n",
             ltc * VX_CFG_SLICES_PER_LTC + i, ltc, VX_CFG_L2_MEM_PORTS);
    snprintf(sname, 100, "partition%d-l2s%d", partition_id, s);
    slices_.push_back(L2SliceUnit::Create(sname, partition_id, s, credits));
    slices_.back()->HubReqOut.bind(&hub_req_out.at(i));
    hub_rsp_in.at(i).bind(&slices_.back()->HubRspIn);
    if (TrafficStats::on()) {
      traffic::tap_packets(slices_.back()->ReqIn, "l2", "sm", "partition" + std::to_string(partition_id) + "-slice" + std::to_string(s),
                           partition_id * (VX_CFG_NUM_SLICES / VX_CFG_NUM_PARTITIONS) + s);
    }
  }
}

Ltc::~Ltc() {}
#endif
