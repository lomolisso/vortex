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

#include <memory>
#include <vector>
#include "types.h"
#include "cluster.h"
#include "l2_block.h"
#include "exec_domains.h"
#ifdef VX_CFG_NOC_XBAR_ENABLE
#include "part_link.h"
#endif

namespace vortex {

class ProcessorImpl;

// One partition: it creates and holds its GPCs (Cluster); GPC g is the
// chip's cluster partition_id * GPCS_PER_PARTITION + g. With the crossbars also
// its L2 blocks, and it joins the lanes between CPCs and memory partitions. A
// container only: no state, no tick, no cycle.
class Partition : public SimObject<Partition> {
public:
  Partition(const SimContext& ctx, const char* name, uint32_t partition_id, ProcessorImpl* processor);

  ~Partition();

  uint32_t id() const { return partition_id_; }

  const Cluster::Ptr& cluster(uint32_t g) const { return clusters_.at(g); }

  uint32_t num_clusters() const { return uint32_t(clusters_.size()); }

  // The execution domain of GPC g, for binding the channels that leave it.
  const ExecDomain& gpc_domain(uint32_t g) const { return domains_.at(g); }

#ifdef VX_CFG_NOC_XBAR_ENABLE
  // The memory side of L2 slice s.
  SimChannel<MemReq>& mem_req_out(uint32_t s);
  SimChannel<MemRsp>& mem_rsp_in(uint32_t s);

  // The lanes of slice s to the hub.
  SimChannel<l2_ports::MemReq>& hub_req_out(uint32_t s);
  SimChannel<l2_ports::MemRsp>& hub_rsp_in(uint32_t s);

  // The ends of link k of slice s; the far one is topology().far()'s.
  SimChannel<PartPort::Beat>& link_out(uint32_t s, uint32_t k);
  SimChannel<PartPort::Beat>& link_in(uint32_t s, uint32_t k);
  static PartTopology topology() { return {VX_CFG_NUM_PARTITIONS}; }

  // Packets are on their way in the switches or in the slices.
  bool busy() const;

  void l2_flush_begin();
  bool l2_flush_done() const;
  Cache::PerfStats l2_perf_stats() const;
#endif

private:
  uint32_t partition_id_;
  std::vector<Cluster::Ptr> clusters_;
  std::vector<ExecDomain>   domains_;
#ifdef VX_CFG_NOC_XBAR_ENABLE
  std::vector<L2Block::Ptr> l2_blocks_;
  std::vector<L2SliceUnit*> slices_;

  Mp& mp(uint32_t m) const;
  const Ltc::Ptr& ltc_of(uint32_t s) const;
#endif

  friend class SimObject<Partition>;
};

} // namespace vortex
