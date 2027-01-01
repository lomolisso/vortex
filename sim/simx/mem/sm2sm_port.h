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
#include "sm2sm.h"
#include "dlmem/dlmem_types.h"

namespace vortex {

using Sm2SmFlit = LinkFlit<Sm2SmPkt>;

// An SM's sending end of the network between the SMs (VX_sm2sm_port): packets
// become flits, one per class and cycle, in front of the SM's LinkTx, which
// must tick after this object. It offers a flit and keeps the packet until the
// link takes the last one, so no flit is buffered in between. The SM's own
// requests and the lines of its TPC's TMA engine take turns packet by packet.
//
// The engine must tick after this object: its one line register is refilled in
// the cycle that sends the last flit.
class Sm2SmSend : public SimObject<Sm2SmSend> {
public:
  enum { CORE, ENGINE, SOURCES };
  std::vector<SimChannel<DlmemReqPkt>> ReqIn;   // per source
  SimChannel<DlmemRspPkt> RspIn;

  Sm2SmSend(const SimContext& ctx, const char* name)
    : SimObject<Sm2SmSend>(ctx, name)
    , RspIn(this)
    , out_(sm2sm_ref::CLASSES, SimChannel<Sm2SmFlit>(this))
    , cur_(sm2sm_ref::CLASSES) {
    ReqIn.reserve(SOURCES);
    ReqIn.emplace_back(this);
    ReqIn.emplace_back(this, 1);
  }

  void join(LinkTx<Sm2SmPkt>& tx) {
    for (uint32_t c = 0; c < sm2sm_ref::CLASSES; ++c) {
      out_.at(c).bind(&tx.In.at(c));
      tx.In.at(c).pop_callback([this, c]() { this->taken(c); });
    }
  }

  bool idle() const {
    return ReqIn.at(CORE).size() == 0 && ReqIn.at(ENGINE).size() == 0 && RspIn.size() == 0;
  }

protected:
  void on_reset() {
    for (auto& c : cur_)
      c = Sm2SmFlit{};
    source_ = ENGINE;
  }

  void on_tick() {
    if (!out_.at(0).full()) {
      // After a packet the other source goes first.
      const uint32_t other = 1 - source_;
      if (!cur_.at(0).pkt && !ReqIn.at(other).empty())
        source_ = other;
      this->offer(0, ReqIn.at(source_));
    }
    if (!out_.at(1).full())
      this->offer(1, RspIn);
    if (this->idle())
      this->tick_sleep();
  }

private:
  template <typename Pkt>
  void offer(uint32_t cls, SimChannel<Pkt>& in) {
    if (in.empty())
      return;
    auto& cur = cur_.at(cls);
    if (!cur.pkt) {
      auto pkt = std::make_shared<Pkt>(in.peek());
      pkt->key = pkt->path_key();
      cur.len  = pkt->flits();
      cur.pkt  = pkt;
      DT(4, this->name() << " send " << cur.len << " flits: " << *pkt);
    }
    out_.at(cls).send(cur, 0);
  }

  // The link has taken the flit; its packet leaves with the last one.
  void taken(uint32_t cls) {
    auto& cur = cur_.at(cls);
    if (!cur.tail()) {
      ++cur.seq;
      return;
    }
    cur = Sm2SmFlit{};
    if (cls == 0) {
      ReqIn.at(source_).pop();
    } else {
      RspIn.pop();
    }
  }

  std::vector<SimChannel<Sm2SmFlit>> out_;   // per class
  std::vector<Sm2SmFlit> cur_;     // per class, the flit offered, or the next one of its packet
  uint32_t source_ = ENGINE;       // of the last request flit

  friend class SimObject<Sm2SmSend>;
};

// The receiving end, behind the SM's LinkRx: takes one flit per class and cycle
// and passes a packet on with its last one. It gathers one request at a time, in
// a register that is refilled in the cycle it empties, so the ingress ticks first.
class Sm2SmRecv : public SimObject<Sm2SmRecv> {
public:
  std::vector<SimChannel<Sm2SmFlit>> In;     // per class
  SimChannel<DlmemReqPkt> ReqOut;
  SimChannel<DlmemRspPkt> RspOut;

  Sm2SmRecv(const SimContext& ctx, const char* name, const link_ref::LinkCfg& cfg)
    : SimObject<Sm2SmRecv>(ctx, name)
    , ReqOut(this)
    , RspOut(this) {
    In.reserve(cfg.classes);
    for (uint32_t c = 0; c < cfg.classes; ++c)
      In.emplace_back(this, cfg.credits.at(c));
  }

protected:
  void on_reset() {}

  void on_tick() {
    this->take(In.at(0), ReqOut);
    this->take(In.at(1), RspOut);
    if (In.at(0).size() == 0 && In.at(1).size() == 0)
      this->tick_sleep();
  }

private:
  template <typename Pkt>
  void take(SimChannel<Sm2SmFlit>& in, SimChannel<Pkt>& out) {
    if (in.empty() || out.full())
      return;
    auto& flit = in.peek();
    if (flit.tail())
      out.send(static_cast<const Pkt&>(*flit.pkt), 1);
    in.pop();
  }

  friend class SimObject<Sm2SmRecv>;
};

} // namespace vortex
