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
#include "ltc.h"

namespace vortex {

#ifdef VX_CFG_NOC_XBAR_ENABLE
struct NocReqPkt;
struct NocRspPkt;
template <typename Pkt> class NocSwitch;
template <typename Pkt> class LinkTx;
template <typename Pkt> class LinkRx;
#endif

// One memory partition (MP): the switches between the lanes of the CPCs and its
// slices, its LTCs and the slices' ends of the lanes to the hub (hw/rtl/l2/VX_mp.sv).
class Mp : public SimObject<Mp> {
public:
  // `mp_id` counts in the partition.
  Mp(const SimContext& ctx, const char* name, uint32_t partition_id, uint32_t mp_id);

  uint32_t id() const { return mp_id_; }

  const Ltc::Ptr& ltc(uint32_t i) const { return ltcs_.at(i); }

  uint32_t num_ltcs() const { return uint32_t(ltcs_.size()); }

#ifdef VX_CFG_NOC_XBAR_ENABLE
  const std::shared_ptr<NocSwitch<NocReqPkt>>& requests() const { return requests_; }
  const std::shared_ptr<NocSwitch<NocRspPkt>>& replies() const { return replies_; }

  using HubTx = LinkTx<l2_ports::MemReq>;
  using HubRx = LinkRx<l2_ports::MemRsp>;

  // The ends of slice s's lanes to the hub.
  HubTx& hub_req_end(uint32_t s) const { return *hub_tx_.at(s); }
  HubRx& hub_rsp_end(uint32_t s) const { return *hub_rx_.at(s); }

  // Flits inside a switch are in no channel.
  bool busy() const;
#endif

private:
  uint32_t mp_id_;
  std::vector<Ltc::Ptr> ltcs_;
#ifdef VX_CFG_NOC_XBAR_ENABLE
  std::shared_ptr<NocSwitch<NocReqPkt>> requests_;
  std::shared_ptr<NocSwitch<NocRspPkt>> replies_;
  std::vector<std::shared_ptr<HubTx>> hub_tx_;
  std::vector<std::shared_ptr<HubRx>> hub_rx_;
  std::vector<uint32_t> hub_seq_;
#endif

  friend class SimObject<Mp>;
};

} // namespace vortex
