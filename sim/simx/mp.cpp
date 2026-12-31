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

#include "mp.h"
#include "constants.h"
#include "hier_table.h"
#ifdef VX_CFG_NOC_XBAR_ENABLE
#include "l2_slice_unit.h"
#include "noc_lanes.h"
#include "hub.h"
#endif

using namespace vortex;

#ifdef VX_CFG_NOC_XBAR_ENABLE
Mp::Mp(const SimContext& ctx, const char* name, uint32_t partition_id, uint32_t mp_id)
  : SimObject<Mp>(ctx, name)
  , mp_id_(mp_id) {
  HIER_ROW("HIER VX_mp %d in VX_l2_block %d: %d VX_ltc, %d slices\n",
           partition_id * VX_CFG_MPS_PER_PARTITION + mp_id,
           (partition_id * VX_CFG_MPS_PER_PARTITION + mp_id) / VX_CFG_MPS_PER_L2_BLOCK, VX_CFG_LTCS_PER_MP,
           VX_CFG_LTCS_PER_MP * VX_CFG_SLICES_PER_LTC);

  const auto req = noc_net(true), rsp = noc_net(false);
  const std::string prefix = std::string(name) + "-";
  requests_ = NocSwitch<NocReqPkt>::Create((prefix + "req-switch").c_str(), req, 1, [](const NocReqPkt& p) { return noc_dst(p); },
    req.places ? noc_need : NocSwitch<NocReqPkt>::NeedOf());
  std::vector<LinkRx<NocReqPkt>::Ptr> rx;
  for (uint32_t s = 0; s < req.row[1].ends; ++s) {
    rx.push_back(LinkRx<NocReqPkt>::Create((prefix + "req-rx" + std::to_string(s)).c_str(), req.link(2)));
    noc_join_dest(*requests_, s, *rx.back());
  }

  const uint32_t slices = VX_CFG_LTCS_PER_MP * VX_CFG_SLICES_PER_LTC;
  for (uint32_t s = 0; s < slices; ++s)
    hub_rx_.push_back(HubRx::Create((prefix + "hub-rx" + std::to_string(s)).c_str(), HubLane::rsp()));

  // The slices tick between the two directions.
  char sname[100];
  for (uint32_t i = 0; i < VX_CFG_LTCS_PER_MP; ++i) {
    const uint32_t id = mp_id * VX_CFG_LTCS_PER_MP + i;
    snprintf(sname, 100, "partition%d-ltc%d", partition_id, id);
    ltcs_.push_back(Ltc::Create(sname, partition_id, id, req.link(2).credits[0]));
  }

  // To the hub, a packet's flits are numbered as they leave.
  hub_seq_.resize(slices);
  for (uint32_t s = 0; s < slices; ++s) {
    auto& ltc = ltcs_.at(s / VX_CFG_SLICES_PER_LTC);
    const uint32_t i = s % VX_CFG_SLICES_PER_LTC;
    hub_tx_.push_back(HubTx::Create((prefix + "hub-tx" + std::to_string(s)).c_str(), HubLane::req()));
    ltc->hub_req_out.at(i).bind(&hub_tx_.back()->In.at(0), [this, s](const l2_ports::MemReq& f) {
      auto& seq = hub_seq_.at(s);
      seq = f.head ? 0 : seq + 1;
      return HubReqFlit{std::make_shared<l2_ports::MemReq>(f), seq, f.tail ? seq + 1 : HubLane::BLOCKS};
    });
    hub_rx_.at(s)->Out.at(0).bind(&ltc->hub_rsp_in.at(i), [](const HubRspFlit& f) { return *f.pkt; });
  }

  std::vector<LinkTx<NocRspPkt>::Ptr> tx;
  for (uint32_t s = 0; s < rsp.row[0].ends; ++s) {
    auto slice = ltcs_.at(s / VX_CFG_SLICES_PER_LTC)->slice(s % VX_CFG_SLICES_PER_LTC);
    rx.at(s)->Out.at(0).bind(&slice->ReqIn);
    tx.push_back(LinkTx<NocRspPkt>::Create((prefix + "rsp-tx" + std::to_string(s)).c_str(), rsp.link(0)));
    slice->RspOut.bind(&tx.back()->In.at(0));
  }
  replies_ = NocSwitch<NocRspPkt>::Create((prefix + "rsp-switch").c_str(), rsp, 0, [](const NocRspPkt& p) { return noc_dst(p); }, nullptr, noc_place, noc_set);
  for (uint32_t s = 0; s < tx.size(); ++s)
    noc_join_source(*tx.at(s), *replies_, s);
  if (req.places)
    noc_join_places(*replies_, *requests_);
}

bool Mp::busy() const {
  return !requests_->idle() || !replies_->idle();
}
#endif
