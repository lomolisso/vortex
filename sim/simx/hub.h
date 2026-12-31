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

#include <algorithm>
#include <deque>
#include <memory>
#include <string>
#include <vector>
#include "types.h"
#include "noc_link.h"
#include "noc_mem_bus.h"

namespace vortex {

using HubReqFlit = LinkFlit<l2_ports::MemReq>;
using HubRspFlit = LinkFlit<l2_ports::MemRsp>;

// The lanes between the L2 slices and the hub, as VX_hub_pkg.sv.
struct HubLane {
  static constexpr uint32_t BLOCKS = packet_ref::LINE_SIZE / VX_CFG_L2_SLICE_MEM_BYTES;

  static LinkCfg link(uint32_t max_len) {
    LinkCfg c;
    c.ser        = VX_CFG_NOC_HUB_SER;
    c.stages     = VX_CFG_NOC_HUB_STAGES;
    c.credits[0] = std::max(2u, max_len);
    c.max_len[0] = max_len;
    return c;
  }
  static LinkCfg req() { return link(BLOCKS); }
  static LinkCfg rsp() { return link(1); }
};

// The hub between the ends of its lanes.
class HubCore : public SimObject<HubCore> {
public:
  std::vector<SimChannel<HubReqFlit>> req_in;   // by slice
  std::vector<SimChannel<HubRspFlit>> rsp_out;
  SimChannel<MemReq> mem_req_out;               // answers are for reads only
  SimChannel<MemRsp> mem_rsp_in;

  HubCore(const SimContext& ctx, const char* name, uint32_t lanes);

  // A request or an answer is inside.
  bool busy() const { return !buffer_.empty() || !answers_.empty() || !bus_.idle(); }

protected:
  void on_reset();
  void on_tick();

private:
  int next() const;

  uint32_t  lanes_;
  uint32_t  tag_bits_;                          // of a slice's tag
  NocMemBus bus_;
  std::deque<l2_ports::MemReq> buffer_;
  std::deque<l2_ports::MemRsp> answers_;
  uint32_t  free_ = 0;                          // places for answers
  uint32_t  first_ = 0;                         // whose turn it is
  int       lock_ = -1;                         // the lane whose packet is chosen
  bool      sent_ = false;                      // the first answer is with its link

  friend class SimObject<HubCore>;
};

// The way of the L2 slices to system memory and I/O, one per chip: the lanes of
// all slices, in turns, onto one memory bus, and its answers back (hw/rtl/noc/VX_hub.sv,
// cycle by cycle).
class Hub : public SimObject<Hub> {
public:
  using ReqEnd = LinkRx<l2_ports::MemReq>;
  using RspEnd = LinkTx<l2_ports::MemRsp>;

  Hub(const SimContext& ctx, const char* name, uint32_t lanes);

  // The ends of slice s's lanes.
  ReqEnd& req_end(uint32_t s) const { return *rx_.at(s); }
  RspEnd& rsp_end(uint32_t s) const { return *tx_.at(s); }

  SimChannel<MemReq>& mem_req_out() const { return core_->mem_req_out; }
  SimChannel<MemRsp>& mem_rsp_in() const { return core_->mem_rsp_in; }

  bool busy() const { return core_->busy(); }

private:
  std::vector<ReqEnd::Ptr> rx_;
  HubCore::Ptr             core_;
  std::vector<RspEnd::Ptr> tx_;

  friend class SimObject<Hub>;
};

// Splits the answers of a memory port that two sides share by the lowest bit of
// their tags, which is not theirs.
class MemRspSplit : public SimObject<MemRspSplit> {
public:
  SimChannel<MemRsp> In;
  std::vector<SimChannel<MemRsp>> Out;

  MemRspSplit(const SimContext& ctx, const char* name) : SimObject<MemRspSplit>(ctx, name), In(this), Out(2, this) {}

protected:
  void on_tick();

  friend class SimObject<MemRspSplit>;
};

} // namespace vortex
