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

#include "cpc.h"
#include "cluster.h"
#include "constants.h"
#include "hier_table.h"
#ifdef VX_CFG_NOC_XBAR_ENABLE
#include "noc_lanes.h"
#include "noc_sm_port.h"
#endif

using namespace vortex;

Cpc::Cpc(const SimContext& ctx, const char* name, uint32_t cpc_id, Cluster* cluster)
  : SimObject<Cpc>(ctx, name)
  , cpc_id_(cpc_id)
  , sockets_(NUM_SOCKETS / VX_CFG_CPCS_PER_GPC)
{
  HIER_ROW("HIER VX_cpc %d in VX_cluster %d: %d VX_socket\n",
           cluster->id() * VX_CFG_CPCS_PER_GPC + cpc_id, cluster->id(), uint32_t(sockets_.size()));
  char sname[100];
  for (uint32_t t = 0; t < sockets_.size(); ++t) {
    uint32_t i = t * VX_CFG_CPCS_PER_GPC + cpc_id;
    uint32_t socket_id = cluster->id() * NUM_SOCKETS + i;
    snprintf(sname, 100, "%s-socket%d", cluster->name().c_str(), i);
    sockets_.at(t) = Socket::Create(sname, socket_id, cluster);
  }
  snprintf(sname, 100, "%s-sm2sm", name);
  sm2sm_ = Sm2SmCpc::Create(sname, sm2sm_ref::built());
  for (uint32_t s = 0; s < sm2sm_->Dn.size(); ++s) {
    sm2sm_->Dn.join(sockets_.at(s / VX_CFG_SOCKET_SIZE)->sm2sm()->Up, s % VX_CFG_SOCKET_SIZE, s);
  }

#ifdef VX_CFG_NOC_XBAR_ENABLE
  const auto req = noc_net(true), rsp = noc_net(false);
  const std::string prefix = cluster->name() + "-cpc" + std::to_string(cpc_id);
  const uint32_t sms = sockets_.size() * VX_CFG_SOCKET_SIZE;
  std::vector<LinkTx<NocReqPkt>::Ptr> tx;
  for (uint32_t i = 0; i < sms; ++i) {
    const uint32_t t = i / VX_CFG_SOCKET_SIZE, p = i % VX_CFG_SOCKET_SIZE;
    const uint32_t in_gpc = (t * VX_CFG_CPCS_PER_GPC + cpc_id) * VX_CFG_SOCKET_SIZE + p;
    const uint32_t cid = cluster->id() * NUM_SOCKETS * VX_CFG_SOCKET_SIZE + in_gpc;
    const auto& l2 = sockets_.at(t)->l2_sources(p);
    ports_.push_back(std::make_shared<NocSmPort>(cluster->name() + "-noc" + std::to_string(in_gpc),
                                                 uint32_t(l2.srcs.size()), l2.tma_src, cid));
    for (uint32_t s = 0; s < l2.srcs.size(); ++s)
      l2.srcs.at(s).req->bind(&ports_.back()->req_in(s));
  #ifdef VX_CFG_EXT_DXA_ENABLE
    ports_.back()->tma_acc_out().bind(l2.tma_acc);
  #endif
    tx.push_back(LinkTx<NocReqPkt>::Create((prefix + "-req-tx" + std::to_string(i)).c_str(), req.link(0)));
    ports_.back()->req_out().bind(&tx.back()->In.at(0));
  }
  auto dst_req = [](const NocReqPkt& p) { return noc_dst(p); };
  auto dst_rsp = [](const NocRspPkt& p) { return noc_dst(p); };
  requests_ = NocSwitch<NocReqPkt>::Create((prefix + "-req-switch").c_str(), req, 0, dst_req);
  replies_  = NocSwitch<NocRspPkt>::Create((prefix + "-rsp-switch").c_str(), rsp, 1, dst_rsp, nullptr, nullptr, noc_set,
    (cluster->id() * VX_CFG_CPCS_PER_GPC + cpc_id) % rsp.row[1].units);
  for (uint32_t i = 0; i < sms; ++i) {
    noc_join_source(*tx.at(i), *requests_, i);
    auto rx = LinkRx<NocRspPkt>::Create((prefix + "-rsp-rx" + std::to_string(i)).c_str(), rsp.link(2));
    noc_join_dest(*replies_, i, *rx);
    ports_.at(i)->create_reply(rsp.link(2).credits[0]);
    rx->Out.at(0).bind(&ports_.at(i)->rsp_in());
    const auto& l2 = sockets_.at(i / VX_CFG_SOCKET_SIZE)->l2_sources(i % VX_CFG_SOCKET_SIZE);
    for (uint32_t s = 0; s < l2.srcs.size(); ++s)
      ports_.at(i)->rsp_out(s).bind(l2.srcs.at(s).rsp);
  }
#endif
}

#ifdef VX_CFG_NOC_XBAR_ENABLE
bool Cpc::fences_open() const {
  for (auto& port : ports_) {
    if (port->busy())
      return true;
  }
  return false;
}

bool Cpc::switches_busy() const {
  return !requests_->idle() || !replies_->idle();
}
#endif
