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
#include "fence_ref.h"
#include "noc_adapter.h"

namespace vortex {

// An SM's memory port as packets, in front of its CPC's switches (hw/rtl/VX_cpc.sv).

// The fences of one SM that wait for their slices (VX_noc_fence_join).
struct NocFences {
  fence_ref::JoinRef ref;
  std::vector<std::shared_ptr<const NocReqPkt>> asked;   // per entry
  std::function<void()> wake;

  NocFences(uint32_t homes, uint32_t entries)
    : ref(fence_ref::Cfg{homes, entries})
    , asked(entries)
  {}
};

class NocFenceSend : public SimObject<NocFenceSend> {
public:
  using Flit = LinkFlit<NocReqPkt>;

  SimChannel<Flit> In;
  SimChannel<Flit> Out;

  NocFenceSend(const SimContext& ctx, const char* name, std::shared_ptr<NocFences> fences)
    : SimObject<NocFenceSend>(ctx, name)
    , In(this)
    , Out(this)
    , fences_(std::move(fences))
    , shape_(noc_shape())
  {}

protected:
  void on_reset() {
    fences_->ref.reset();
  }

  void on_tick() {
    auto& ref = fences_->ref;
    if (ref.copying()) {
      if (!Out.full()) {
        Out.send(Flit{this->copy(ref.copy_home(), ref.entry()), 0, 1}, 0);
        ref.copied();
      }
      return;
    }
    if (In.empty()) {
      if (In.size() == 0)
        this->tick_sleep();
      return;
    }
    auto& flit = In.peek();
    auto& h = flit.pkt->hdr;
    if (fence_ref::is_fence(h.op)) {
      if (!ref.can_take())
        return;
      uint32_t e = ref.take(h.op, SimPlatform::instance().cycles());
      fences_->asked.at(e) = flit.pkt;
      fences_->wake();
    } else {
      if (Out.full())
        return;
      Out.send(flit, 0);
      if (flit.head())
        ref.passed(h.op, h.home.part * shape_.part_slices + h.home.slice);
    }
    In.pop();
  }

private:
  std::shared_ptr<const NocReqPkt> copy(uint32_t home, uint32_t entry) const {
    auto pkt = std::make_shared<NocReqPkt>(*fences_->asked.at(entry));
    auto& h = pkt->hdr;
    h.home  = {home / shape_.part_slices, home % shape_.part_slices};
    h.dst   = packet_ref::route(h.rqst, h.home, false).dst;
    h.smask = 0;      // an acknowledgement will do
    h.tag   = entry;
    return pkt;
  }

  std::shared_ptr<NocFences> fences_;
  packet_ref::Shape shape_;

  friend class SimObject<NocFenceSend>;
};

class NocFenceRecv : public SimObject<NocFenceRecv> {
public:
  using Flit = LinkFlit<NocRspPkt>;

  SimChannel<Flit> In;
  SimChannel<Flit> Out;

  NocFenceRecv(const SimContext& ctx, const char* name, uint32_t credits, std::shared_ptr<NocFences> fences)
    : SimObject<NocFenceRecv>(ctx, name)
    , In(this, credits)
    , Out(this)
    , fences_(std::move(fences))
  {
    fences_->wake = [this]() { this->tick_wake(); };
  }

protected:
  void on_tick() {
    auto& ref = fences_->ref;
    const bool answer = ref.answer(SimPlatform::instance().cycles());
    if (answer && !Out.full()) {
      auto& req = *fences_->asked.at(ref.answer_entry());
      auto pkt = std::make_shared<NocRspPkt>();
      pkt->hdr.op    = packet_ref::DATA;
      pkt->hdr.dst   = req.hdr.ret;
      pkt->hdr.tag   = req.hdr.tag;
      pkt->hdr.smask = req.hdr.smask;
      pkt->trace     = req.trace;
      Out.send(Flit{pkt, 0, 1}, 0);
      ref.answered();
    }
    if (!In.empty()) {
      auto& flit = In.peek();
      if (flit.pkt->hdr.op == packet_ref::ACK) {
        ref.acked(flit.pkt->hdr.tag);
        In.pop();
      } else if (!answer && !Out.full()) {
        Out.send(flit, 0);
        In.pop();
      }
    } else if (In.size() == 0 && ref.idle()) {
      this->tick_sleep();
    }
  }

private:
  std::shared_ptr<NocFences> fences_;

  friend class SimObject<NocFenceRecv>;
};

// One SM's memory port as packets. Create the request half before the network
// and the reply half after it.
class NocSmPort {
public:
  NocSmPort(const std::string& name, const NocPort& port)
    : name_(name)
    , port_(port)
    , fences_(std::make_shared<NocFences>(VX_CFG_NUM_SLICES, VX_CFG_NOC_FENCES)) {
    send_  = NocReqSend::Create((name + "-req-send").c_str(), std::vector<NocPort>{port}, nullptr);
    fence_ = NocFenceSend::Create((name + "-fence-send").c_str(), fences_);
    send_->Out.at(0).bind(&fence_->In);
  }

  NocSmPort(const NocSmPort&) = delete;
  NocSmPort& operator=(const NocSmPort&) = delete;

  void create_reply(uint32_t credits) {
    answer_ = NocFenceRecv::Create((name_ + "-fence-recv").c_str(), credits, fences_);
    recv_   = NocRspRecv::Create((name_ + "-rsp-recv").c_str(), 2, port_);
    answer_->Out.bind(&recv_->In);
  }

  SimChannel<MemReq>& req_in()               { return send_->In.at(0); }
  SimChannel<LinkFlit<NocReqPkt>>& req_out() { return fence_->Out; }
  SimChannel<LinkFlit<NocRspPkt>>& rsp_in()  { return answer_->In; }
  SimChannel<MemRsp>& rsp_out()              { return recv_->Out; }

  bool busy() const { return !fences_->ref.idle(); }

private:
  std::string name_;
  NocPort     port_;
  std::shared_ptr<NocFences> fences_;
  NocReqSend::Ptr   send_;
  NocFenceSend::Ptr fence_;
  NocFenceRecv::Ptr answer_;
  NocRspRecv::Ptr   recv_;
};

} // namespace vortex
