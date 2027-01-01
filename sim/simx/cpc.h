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
#include "socket.h"

namespace vortex {

class Cluster;
#ifdef VX_CFG_NOC_XBAR_ENABLE
struct NocReqPkt;
struct NocRspPkt;
class NocSmPort;
template <typename Pkt> class NocSwitch;
#endif

// One CPC row of a GPC: it creates and holds its TPCs (Socket), in TPC-slot
// order; TPC slot t is the GPC's socket t * CPCS_PER_GPC + cpc. With the crossbars
// also the switches between its SMs and the lanes of the memory partitions
// (hw/rtl/VX_cpc.sv). It has no state, tick or cycle of its own.
class Cpc : public SimObject<Cpc> {
public:
  Cpc(const SimContext& ctx, const char* name, uint32_t cpc_id, Cluster* cluster);

  uint32_t id() const { return cpc_id_; }

  const Socket::Ptr& socket(uint32_t tpc_slot) const { return sockets_.at(tpc_slot); }

  // The CPC's part of the network between the SMs of the GPC.
  const Sm2SmCpc::Ptr& sm2sm() const { return sm2sm_; }

  uint32_t num_sockets() const { return uint32_t(sockets_.size()); }

#ifdef VX_CFG_NOC_XBAR_ENABLE
  const std::shared_ptr<NocSwitch<NocReqPkt>>& requests() const { return requests_; }
  const std::shared_ptr<NocSwitch<NocRspPkt>>& replies() const { return replies_; }

  // A fence of an SM waits for its slices, or its port holds a request.
  bool fences_open() const;

  // Flits inside a switch are in no channel.
  bool switches_busy() const;
#endif

private:
  uint32_t cpc_id_;
  std::vector<Socket::Ptr> sockets_;
  Sm2SmCpc::Ptr sm2sm_;
#ifdef VX_CFG_NOC_XBAR_ENABLE
  std::vector<std::shared_ptr<NocSmPort>> ports_;   // by TPC slot, then place in the TPC
  std::shared_ptr<NocSwitch<NocReqPkt>>   requests_;
  std::shared_ptr<NocSwitch<NocRspPkt>>   replies_;
#endif

  friend class SimObject<Cpc>;
};

} // namespace vortex
