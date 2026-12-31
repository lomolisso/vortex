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

#include "partition.h"
#include "cpc.h"
#include "constants.h"
#include "exec_domains.h"
#include "hier_table.h"
#ifdef VX_CFG_NOC_XBAR_ENABLE
#include "l2_slice_unit.h"
#include "noc_lanes.h"
#endif

using namespace vortex;

Partition::Partition(const SimContext& ctx, const char* name, uint32_t partition_id, ProcessorImpl* processor)
  : SimObject<Partition>(ctx, name)
  , partition_id_(partition_id)
  , clusters_(VX_CFG_NUM_CLUSTERS / VX_CFG_NUM_PARTITIONS)
{
#ifdef VX_CFG_NOC_XBAR_ENABLE
  const uint32_t l2_blocks = VX_CFG_L2_BLOCKS_PER_PARTITION;
#else
  const uint32_t l2_blocks = 0;
#endif
  HIER_ROW("HIER VX_partition %d in Vortex 0: %d VX_cluster, %d VX_l2_block\n",
           partition_id, uint32_t(clusters_.size()), l2_blocks);
  __unused(l2_blocks);
  char sname[100];
  for (uint32_t g = 0; g < clusters_.size(); ++g) {
    uint32_t cluster_id = partition_id * clusters_.size() + g;
    snprintf(sname, 100, "cluster%d", cluster_id);
    // the GPC's own execution domain in H100 builds, everything it builds included
    domains_.emplace_back(DomainLevel::Gpc);
    auto s = domains_.back().enter();
    clusters_.at(g) = Cluster::Create(sname, cluster_id, processor);
  }
#ifdef VX_CFG_NOC_XBAR_ENABLE
  for (uint32_t b = 0; b < l2_blocks; ++b) {
    snprintf(sname, 100, "partition%d-l2_block%d", partition_id, b);
    l2_blocks_.push_back(L2Block::Create(sname, partition_id, b));
  }
  for (uint32_t s = 0; s < VX_CFG_NUM_SLICES / VX_CFG_NUM_PARTITIONS; ++s)
    slices_.push_back(this->ltc_of(s)->slice(s % VX_CFG_SLICES_PER_LTC));

  std::vector<NocSwitch<NocReqPkt>::Ptr> cpc_req, mp_req;
  std::vector<NocSwitch<NocRspPkt>::Ptr> cpc_rsp, mp_rsp;
  for (auto& cluster : clusters_) {
    for (uint32_t c = 0; c < VX_CFG_CPCS_PER_GPC; ++c) {
      cpc_req.push_back(cluster->cpc(c)->requests());
      cpc_rsp.push_back(cluster->cpc(c)->replies());
    }
  }
  for (uint32_t m = 0; m < VX_CFG_MPS_PER_PARTITION; ++m) {
    mp_req.push_back(this->mp(m).requests());
    mp_rsp.push_back(this->mp(m).replies());
  }
  noc_join<NocReqPkt>(noc_net(true), cpc_req, mp_req);
  noc_join<NocRspPkt>(noc_net(false), mp_rsp, cpc_rsp);
#endif
}

Partition::~Partition() {}

#ifdef VX_CFG_NOC_XBAR_ENABLE
Mp& Partition::mp(uint32_t m) const {
  return *l2_blocks_.at(m / VX_CFG_MPS_PER_L2_BLOCK)->mp(m % VX_CFG_MPS_PER_L2_BLOCK);
}

const Ltc::Ptr& Partition::ltc_of(uint32_t s) const {
  const uint32_t ltc = s / VX_CFG_SLICES_PER_LTC;
  return this->mp(ltc / VX_CFG_LTCS_PER_MP).ltc(ltc % VX_CFG_LTCS_PER_MP);
}

SimChannel<MemReq>& Partition::mem_req_out(uint32_t s) { return slices_.at(s)->MemReqOut; }
SimChannel<MemRsp>& Partition::mem_rsp_in(uint32_t s) { return slices_.at(s)->MemRspIn; }

Mp::HubTx& Partition::hub_req_end(uint32_t s) const {
  constexpr uint32_t n = VX_CFG_LTCS_PER_MP * VX_CFG_SLICES_PER_LTC;
  return this->mp(s / n).hub_req_end(s % n);
}

Mp::HubRx& Partition::hub_rsp_end(uint32_t s) const {
  constexpr uint32_t n = VX_CFG_LTCS_PER_MP * VX_CFG_SLICES_PER_LTC;
  return this->mp(s / n).hub_rsp_end(s % n);
}

SimChannel<PartPort::Beat>& Partition::link_out(uint32_t s, uint32_t k) { return slices_.at(s)->LinkOut.at(k); }
SimChannel<PartPort::Beat>& Partition::link_in(uint32_t s, uint32_t k) { return slices_.at(s)->LinkIn.at(k); }

bool Partition::busy() const {
  for (auto slice : slices_) {
    if (slice->busy())
      return true;
  }
  for (auto& cluster : clusters_) {
    for (uint32_t c = 0; c < VX_CFG_CPCS_PER_GPC; ++c) {
      if (cluster->cpc(c)->switches_busy())
        return true;
    }
  }
  for (uint32_t m = 0; m < VX_CFG_MPS_PER_PARTITION; ++m) {
    if (this->mp(m).busy())
      return true;
  }
  return false;
}

void Partition::l2_flush_begin() {
  for (auto slice : slices_)
    slice->flush_begin();
}

bool Partition::l2_flush_done() const {
  for (auto slice : slices_) {
    if (!slice->flush_done())
      return false;
  }
  return true;
}

Cache::PerfStats Partition::l2_perf_stats() const {
  Cache::PerfStats sum;
  for (auto slice : slices_)
    sum += slice->perf_stats();
  return sum;
}
#endif
