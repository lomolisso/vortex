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

#include <functional>
#include <memory>
#include <string>
#include <vx_hash.h>
#include "cache.h"
#include "noc_adapter.h"

namespace vortex {

// Changes the address of what passes, in no time. Takes a request each `every` cycles.
class NocReaddress : public SimObject<NocReaddress> {
public:
  SimChannel<MemReq> In;
  SimChannel<MemReq> Out;

  NocReaddress(const SimContext& ctx, const char* name, std::function<uint64_t(const MemReq&)> map, uint32_t every = 1)
    : SimObject<NocReaddress>(ctx, name)
    , In(this)
    , Out(this)
    , map_(std::move(map))
    , every_(every)
  {}

protected:
  void on_tick() {
    if (In.empty()) {
      if (In.size() == 0)
        this->tick_sleep();
      return;
    }
    if (Out.full() || SimPlatform::instance().cycles() % every_ != 0)
      return;
    MemReq req(In.peek());
    req.addr = map_(req);
    Out.send(req, 0);
    In.pop();
  }

private:
  std::function<uint64_t(const MemReq&)> map_;
  uint32_t every_;

  friend class SimObject<NocReaddress>;
};

// An L2 slice made of a bank of today's cache (hw/rtl/noc/VX_noc_l2_bank.sv).
class NocL2Bank {
public:
  NocL2Bank(const std::string& name, uint32_t index, uint32_t credits) {
    const uint32_t slices = VX_CFG_NUM_SLICES / VX_CFG_NUM_PARTITIONS;
    const uint32_t line = log2ceil(packet_ref::LINE_SIZE), sel = log2ceil(slices);
    const uint32_t top  = VX_CFG_MEM_ADDR_WIDTH - sel;
    auto open = std::make_shared<NocOpen>();
    recv_ = NocReqRecv::Create((name + "-req-recv").c_str(), credits, open);
    // Packets carry plain addresses, the cache and the memory below it a line's place. Lines
    // of one slice differ above the slice's index: below, it would leave sets unused.
    auto inner = [=](const MemReq& req) -> uint64_t {
      const uint64_t addr = vx_hash_place(req.addr);
      // A fence visits every slice, wherever it points.
      __assert(req.flags.fence || req.op == MemOp::FLUSH || ((addr >> line) & (slices - 1)) == index, "a line of another slice");
      uint64_t offs = addr & ((uint64_t(1) << line) - 1), at = addr >> line;
      return ((at >> sel) << line) | offs | (sel ? ((at & (slices - 1)) << top) : 0);
    };
    auto outer = [=](const MemReq& req) -> uint64_t {
      const uint64_t addr = req.addr;
      uint64_t offs = addr & ((uint64_t(1) << line) - 1);
      uint64_t idx  = sel ? (addr >> top) : 0;
      uint64_t at   = (addr & ((uint64_t(1) << top) - 1)) >> line;
      return (((at << sel) | idx) << line) | offs;
    };
    uint32_t every = 1;
  #ifdef NOC_TEST_SLOW_SLICE   // as in VX_noc_l2_bank.sv
    if (index == slices - 1)
      every = NOC_TEST_SLOW_SLICE;
  #endif
    in_ = NocReaddress::Create((name + "-inner").c_str(), inner, every);
    cache_ = Cache::Create((name + "-cache").c_str(), Cache::Config{
      false,
      log2ceil(VX_CFG_L2_SIZE / slices),
      log2ceil(VX_CFG_L2_LINE_SIZE),
      log2ceil(VX_CFG_L2_SECTOR_SIZE),
      log2ceil(VX_CFG_L1_LINE_SIZE),
      log2ceil(VX_CFG_L2_NUM_WAYS),
      log2ceil(VX_CFG_L2_NUM_BANKS),
      VX_CFG_XLEN,
      1,                             // request size
      VX_CFG_L2_MEM_PORTS,
      VX_CFG_L2_WRITEBACK,
      VX_CFG_L2_DIRTYBYTES,
      false,                         // write response
      VX_CFG_L2_MSHR_SIZE,
      VX_CFG_L2_LATENCY,
      VX_CFG_L2_REPL_POLICY,
      true,                          // is_llc
      true,                          // fence_shared: every requester of a line meets here
    });
    out_  = NocReaddress::Create((name + "-outer").c_str(), outer);
    send_ = NocRspSend::Create((name + "-rsp-send").c_str(), open);
    recv_->Out.bind(&in_->In);
    in_->Out.bind(&cache_->core_req_in.at(0));
    cache_->core_rsp_out.at(0).bind(&send_->In);
    cache_->mem_req_out.at(0).bind(&out_->In);
  }

  SimChannel<LinkFlit<NocReqPkt>>& req_in()  { return recv_->In; }
  SimChannel<LinkFlit<NocRspPkt>>& rsp_out() { return send_->Out; }
  SimChannel<MemReq>& mem_req_out() { return out_->Out; }
  SimChannel<MemRsp>& mem_rsp_in()  { return cache_->mem_rsp_in.at(0); }

  const Cache::Ptr& cache() const { return cache_; }

private:
  NocReqRecv::Ptr   recv_;
  NocReaddress::Ptr in_, out_;
  Cache::Ptr        cache_;
  NocRspSend::Ptr   send_;
};

} // namespace vortex
