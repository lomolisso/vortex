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
#include <vector>
#include <VX_config.h>
#include "sm_l2_port_ref.h"
#include "noc_adapter.h"
#include "sm_port.h"

namespace vortex {

// One SM's port to the L2 as packets (hw/rtl/noc/VX_sm_l2_port.sv), cycle for
// cycle sm_l2_port_ref::PortRef. A source sends a line's blocks together, all
// but the last marked (sm_port_more), and gets its answer the same way.
//
// The request half ticks before the network and the reply half after it, on
// one state. What a taker does with a flit or an answer shows in its channel,
// so a cycle of the state ends when the next one begins.
struct SmL2PortState {
  struct Item {
    std::vector<MemReq> blocks;
    std::shared_ptr<NocReqPkt> pkt;
  };
  using ItemPtr = std::shared_ptr<Item>;
  using RspPtr  = std::shared_ptr<const NocRspPkt>;

  sm_l2_port_ref::PortRef<ItemPtr, RspPtr> ref;
  SimChannel<LinkFlit<NocReqPkt>>*  req_out = nullptr;
  std::vector<SimChannel<MemRsp>*>  rsp_out;
  bool     req_shown = false;    // the flit, or the answer, is in its channel
  bool     rsp_shown = false;
  uint64_t now = 0;

  explicit SmL2PortState(const sm_l2_port_ref::Cfg& cfg) : ref(cfg) {}

  void reset() {
    ref.reset();
    req_shown = rsp_shown = false;
    now = SimPlatform::instance().cycles();
  }

  void begin() {
    const uint64_t cycle = SimPlatform::instance().cycles();
    if (cycle == now)
      return;
    now = cycle;
    if (req_shown && req_out->size() == 0) {
      ref.take_req();
      req_shown = false;
    }
    if (rsp_shown && rsp_out.at(ref.answer()->to.src)->size() == 0) {
      ref.take_rsp();
      rsp_shown = false;
    }
    ref.edge();
  }
};

class SmL2PortReq : public SimObject<SmL2PortReq> {
public:
  using Flit = LinkFlit<NocReqPkt>;
  using Item = SmL2PortState::Item;

  static constexpr uint32_t LINE_BLOCKS = packet_ref::LINE_SIZE / NOC_HALF;

  std::vector<SimChannel<MemReq>> In;
  SimChannel<Flit> Out;
#ifdef VX_CFG_EXT_DXA_ENABLE
  // Each request of the copy engine that the queue takes, as its first block.
  SimChannel<MemReq> TmaAccOut;
#endif

  // `place` fills in where a packet goes, which the SM does not know. Source
  // `tma_src` is the copy engine, 0: there is none.
  SmL2PortReq(const SimContext& ctx, const char* name, uint32_t srcs, uint32_t tma_src, uint32_t cid,
              std::function<void(packet_ref::ReqHdr&)> place, std::shared_ptr<SmL2PortState> state)
    : SimObject<SmL2PortReq>(ctx, name)
    , In(srcs, SimChannel<MemReq>(this, LINE_BLOCKS))
    , Out(this)
  #ifdef VX_CFG_EXT_DXA_ENABLE
    , TmaAccOut(this)
  #endif
    , tma_src_(tma_src)
    , self_(NocPort::node(cid))
    , place_(std::move(place))
    , state_(std::move(state))
  {
    // The copy engine has an output register of two lines (VX_dxa_gmem_req); the L1
    // drives the port from its queue without one.
    if (tma_src != 0)
      In.at(tma_src) = SimChannel<MemReq>(this, 2 * LINE_BLOCKS);
  }

  // The source may show its next request.
  bool ready(uint32_t s) const { return In.at(s).size() == 0; }

  bool idle() const {
    for (uint32_t s = 0; s < In.size(); ++s) {
      if (!this->ready(s))
        return false;
    }
    return state_->ref.req_idle();
  }

protected:
  void on_reset() {
    state_->reset();
  }

  void on_tick() {
    auto& ref = state_->ref;
    state_->begin();
    std::vector<bool> valid(In.size());
    for (uint32_t s = 0; s < In.size(); ++s)
      valid.at(s) = !In.at(s).empty();
    const int s = ref.pick(valid);
    if (s >= 0) {
      auto item = this->item(In.at(s));
      DT(3, this->name() << " src" << s << " packet: " << item->blocks.front());
    #ifdef VX_CFG_EXT_DXA_ENABLE
      if (tma_src_ != 0 && uint32_t(s) == tma_src_)
        TmaAccOut.send(item->blocks.front(), 1);
    #endif
      ref.push(s, item->pkt->hdr, item);
    }
    if (ref.req_valid() && !state_->req_shown) {
      auto& pkt = ref.req().req->pkt;
      if (ref.seq() == 0)
        pkt->hdr.tag = ref.tag();
      Out.send(Flit{pkt, ref.seq(), ref.len()}, 0);
      state_->req_shown = true;
    }
    if (this->idle())
      this->tick_sleep();
  }

private:
  SmL2PortState::ItemPtr item(SimChannel<MemReq>& in) const {
    auto ptr = std::make_shared<Item>();
    auto& it = *ptr;
    bool more = true;
    while (more) {
      __assert(!in.empty() && it.blocks.size() < LINE_BLOCKS, "a line's blocks must come together");
      it.blocks.push_back(in.peek());
      in.pop();
      more = sm_port_has_more(it.blocks.back());
      it.blocks.back().flags.raw &= ~SM_PORT_MORE_BIT;
    }

    auto& first = it.blocks.front();
    const bool fence = first.flags.fence || first.op == MemOp::FLUSH;
    const uint32_t threads = log2ceil(VX_CFG_NUM_THREADS);
    auto pkt = std::make_shared<NocReqPkt>();
    sm_l2_port_ref::Ask ask;
    ask.line   = first.addr / packet_ref::LINE_SIZE;
    ask.warp   = (first.hart_id >> threads) % VX_CFG_NUM_WARPS;
    ask.thread = first.hart_id % VX_CFG_NUM_THREADS;
    for (auto& b : it.blocks) {
      const uint32_t at = b.addr % packet_ref::LINE_SIZE / NOC_HALF * NOC_HALF;
      __assert(b.op == first.op && b.flags.raw == first.flags.raw && b.addr / packet_ref::LINE_SIZE == ask.line,
               "the blocks of one request differ");
      // SimX's caches and engines leave a read's byte enables empty: the whole block.
      const uint64_t byteen = (b.op == MemOp::LD && b.byteen == 0) ? ~uint64_t(0) : b.byteen;
      for (uint32_t i = 0; i < NOC_HALF; ++i) {
        pkt->mask[at + i] = (byteen >> i) & 1;
        if (b.data)
          pkt->data.at(at + i) = b.data->at(i);
      }
    }

    MemFlags rest(first.flags);
    rest.io = 0;
    rest.fence = 0;
    rest.amo_unsigned = 0;
    __assert(rest.none(), "a flag that the L2 does not know");
    __assert((ask.line >> packet_ref::ADDR_WIDTH) == 0, "an address beyond the packets'");
    __assert(fence || pkt->mask.any(), "a request for no byte");

    if (fence) {
      ask.op = first.flags.fence ? packet_ref::FENCE : packet_ref::FLUSH;
    } else {
      const uint32_t sector = packet_ref::kth_sector(packet_ref::code_bytes(pkt->mask).smask, 0);
      const uint64_t addr = ask.line * packet_ref::LINE_SIZE + sector * packet_ref::SECTOR_SIZE;
      __assert(first.flags.io == (get_addr_type(addr) == AddrType::IO), "the I/O property must follow from the address");
      if (first.op == MemOp::LD) {
        ask.op = packet_ref::RD;
      } else if (first.op == MemOp::ST) {
        ask.op = packet_ref::WR;
      } else {
        const uint32_t size = pkt->mask.count();
        __assert(memop_is_atomic(first.op) && it.blocks.size() == 1 && (size == 4 || size == 8), "not an atomic of 4 or 8 bytes");
        ask.op    = packet_ref::AT_RET;
        ask.aop   = noc_amo_code(first.op);
        ask.esize = log2ceil(size) - 1;
        ask.ekind = noc_amo_kind(first.op, first.flags.amo_unsigned);
      }
    }
    ask.bytes  = pkt->mask;
    pkt->hdr   = sm_l2_port_ref::header(ask, self_);
    pkt->trace = first.uuid;
    if (place_)
      place_(pkt->hdr);
    it.pkt = std::move(pkt);
    return ptr;
  }

  uint32_t tma_src_;
  packet_ref::Node self_;
  std::function<void(packet_ref::ReqHdr&)> place_;
  std::shared_ptr<SmL2PortState> state_;

  friend class SimObject<SmL2PortReq>;
};

class SmL2PortRsp : public SimObject<SmL2PortRsp> {
public:
  using Flit = LinkFlit<NocRspPkt>;

  SimChannel<Flit> In;
  std::vector<SimChannel<MemRsp>> Out;

  SmL2PortRsp(const SimContext& ctx, const char* name, uint32_t srcs, std::shared_ptr<SmL2PortState> state)
    : SimObject<SmL2PortRsp>(ctx, name)
    , In(this)
    , Out(srcs, SimChannel<MemRsp>(this, SmL2PortReq::LINE_BLOCKS))
    , state_(std::move(state))
  {}

  // The lane's flit is taken in this cycle; without it the sender keeps it.
  bool ready() const {
    state_->begin();
    return state_->ref.rsp_ready();
  }

  bool idle() const { return In.size() == 0 && state_->ref.rsp_idle(); }

protected:
  void on_tick() {
    auto& ref = state_->ref;
    state_->begin();
    if (!In.empty()) {
      auto pkt = In.peek().pkt;
      __assert(ref.rsp_ready(), "a reply sent to a port that is not ready");
      __assert(pkt->hdr.op == packet_ref::DATA, "a reply without a taker");
      ref.arrive(pkt->hdr.tag, pkt);
      In.pop();
    }
    auto& answer = ref.answer();
    if (answer && !state_->rsp_shown) {
      __assert(answer->rsp->hdr.smask == answer->to.hdr.smask, "a reply with other sectors than asked for");
      auto& out = Out.at(answer->to.src);
      for (auto& b : answer->to.req->blocks) {
        const uint32_t at = b.addr % packet_ref::LINE_SIZE / NOC_HALF * NOC_HALF;
        auto block = make_mem_block();
        std::copy_n(answer->rsp->data.begin() + at, NOC_HALF, block->begin());
        out.send(MemRsp(b.tag, 0, b.uuid, block), 0);
      }
      state_->rsp_shown = true;
    }
    if (this->idle())
      this->tick_sleep();
  }

private:
  std::shared_ptr<SmL2PortState> state_;

  friend class SimObject<SmL2PortRsp>;
};

// Create the request half before the network and the reply half after it.
class SmL2Port {
public:
  SmL2Port(const std::string& name, uint32_t srcs, uint32_t tma_src, uint32_t cid, std::function<void(packet_ref::ReqHdr&)> place)
    : name_(name)
    , srcs_(srcs)
    , state_(std::make_shared<SmL2PortState>(sm_l2_port_ref::Cfg{srcs, VX_CFG_SM_L2_ENTRIES})) {
    req_ = SmL2PortReq::Create((name + "-req").c_str(), srcs, tma_src, cid, std::move(place), state_);
    state_->req_out = &req_->Out;
  }

  SmL2Port(const SmL2Port&) = delete;
  SmL2Port& operator=(const SmL2Port&) = delete;

  void create_reply() {
    rsp_ = SmL2PortRsp::Create((name_ + "-rsp").c_str(), srcs_, state_);
    for (auto& out : rsp_->Out)
      state_->rsp_out.push_back(&out);
  }

  const SmL2PortReq::Ptr& req() const { return req_; }
  const SmL2PortRsp::Ptr& rsp() const { return rsp_; }

  // No request and no answer, here or on its way.
  bool empty() const { return req_->idle() && rsp_->idle() && state_->ref.empty(); }

private:
  std::string name_;
  uint32_t    srcs_;
  std::shared_ptr<SmL2PortState> state_;
  SmL2PortReq::Ptr req_;
  SmL2PortRsp::Ptr rsp_;
};

} // namespace vortex
