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
#include <string>
#include <vector>
#include "types.h"
#include "exec_domains.h"
#include "link_ref.h"

namespace vortex {

using link_ref::LinkCfg;

// One flit: its packet and its place in it. The payload is a pointer, so a
// link moves packets of any size without copying them.
template <typename Pkt>
struct LinkFlit {
  std::shared_ptr<const Pkt> pkt;
  uint32_t seq = 0;
  uint32_t len = 1;

  bool head() const { return seq == 0; }
  bool tail() const { return seq + 1 == len; }
};

template <typename Pkt>
struct LinkWire {
  LinkFlit<Pkt> flit;
  uint32_t cls = 0;
};

// The sending end of a credited link (VX_link_tx), its decisions those of
// link_ref::TxRef. An input holds one flit until its last cycle on the wires;
// a producer created before this object loses no cycle.
template <typename Pkt>
class LinkTx : public SimObject<LinkTx<Pkt>> {
public:
  using Ptr = std::shared_ptr<LinkTx<Pkt>>;

  std::vector<SimChannel<LinkFlit<Pkt>>> In;   // per class
  SimChannel<LinkWire<Pkt>> WireOut;
  SimChannel<uint32_t> CreditIn;               // a bit per class

  LinkTx(const SimContext& ctx, const char* name, const LinkCfg& cfg)
    : SimObject<LinkTx<Pkt>>(ctx, name)
    , In(cfg.classes, SimChannel<LinkFlit<Pkt>>(this, 1))
    , WireOut(this)
    , CreditIn(this, cfg.classes * (cfg.stages + 2))
    , cfg_(cfg)
    , tx_(cfg) {
    __assert(cfg.refused() == nullptr, cfg.refused());
    // Wires carry at least one cycle and the sender spends credits, so both
    // ends may live in different execution domains.
    WireOut.mark_boundary();
    // Credits count on arrival, before any tick of that cycle.
    CreditIn.tx_callback([this](const uint32_t& wires, uint64_t) {
      for (uint32_t c = 0; c < cfg_.classes; ++c) {
        if ((wires >> c) & 1)
          tx_.credit(c);
      }
    });
  }

  // Everything sent before this cycle has been taken at the far end. For a
  // caller that ticks before this object; a flit it still offers is its own.
  bool quiet() const { return tx_.empty(); }

protected:
  void on_reset() {
    tx_.reset();
  }

  void on_tick() {
    while (!CreditIn.empty()) {
      CreditIn.pop();
    }
    uint32_t valid = 0;
    for (uint32_t c = 0; c < cfg_.classes; ++c) {
      valid |= uint32_t(!In.at(c).empty()) << c;
    }
    auto r = tx_.tick(SimPlatform::instance().cycles(), valid);
    if (r.start >= 0) {
      WireOut.send(LinkWire<Pkt>{In.at(r.start).peek(), uint32_t(r.start)}, cfg_.flit_cycles() + cfg_.wire_cycles());
    }
    if (r.done >= 0) {
      In.at(r.done).pop();
    }
    if (tx_.idle() && CreditIn.size() == 0) {
      for (auto& in : In) {
        if (in.size() != 0)
          return;
      }
      this->tick_sleep();
    }
  }

private:
  LinkCfg cfg_;
  link_ref::TxRef tx_;

  friend class SimObject<LinkTx<Pkt>>;
};

// The receiving end (VX_link_rx), its decisions those of link_ref::RxRef. The
// consumer takes at most one flit per class and cycle straight out of the
// buffer: whatever `Out` is bound to must hold a whole buffer. A consumer
// created after this object sees a flit in its arrival cycle.
template <typename Pkt>
class LinkRx : public SimObject<LinkRx<Pkt>> {
public:
  using Ptr = std::shared_ptr<LinkRx<Pkt>>;

  SimChannel<LinkWire<Pkt>> WireIn;
  SimChannel<uint32_t> CreditOut;
  std::vector<SimChannel<LinkFlit<Pkt>>> Out;  // per class

  LinkRx(const SimContext& ctx, const char* name, const LinkCfg& cfg)
    : SimObject<LinkRx<Pkt>>(ctx, name)
    , WireIn(this, wire_flits(cfg))
    , CreditOut(this)
    , cfg_(cfg)
    , rx_(cfg)
    , part_(cfg.classes) {
    __assert(cfg.refused() == nullptr, cfg.refused());
    Out.reserve(cfg.classes);
    for (uint32_t c = 0; c < cfg.classes; ++c) {
      Out.emplace_back(this, cfg.credits.at(c));
    }
    CreditOut.mark_boundary();
  }

protected:
  void on_reset() {
    rx_.reset();
    for (uint32_t c = 0; c < cfg_.classes; ++c) {
      part_.at(c).clear();
      SimChannelBase* end = &Out.at(c);
      while (end->sink()) {
        end = end->sink();
      }
      __assert(end->capacity() >= cfg_.credits.at(c), "a link's receiver must show its whole buffer");
      __assert(same_domain(*end->module(), *this), "a link's receiver lives in its consumer's domain");
      end->pop_callback([this, c]() {
        rx_.pop(c);
        this->send_credits();
        this->tick_wake();
      });
    }
  }

  void on_tick() {
    while (!WireIn.empty()) {
      auto w = WireIn.peek();
      WireIn.pop();
      auto& part = part_.at(w.cls);
      __assert(w.flit.seq == part.size() && w.flit.len <= cfg_.max_len.at(w.cls), "broken packet on a link");
      rx_.push(w.cls, w.flit.tail());
      part.push_back(w.flit);
      if (w.flit.tail()) {
        for (auto& f : part) {
          Out.at(w.cls).send(f, 0);
        }
        part.clear();
      }
    }
    this->send_credits();
    if (WireIn.size() == 0 && !rx_.owes()) {
      this->tick_sleep();
    }
  }

private:
  static uint32_t wire_flits(const LinkCfg& cfg) {
    uint32_t n = 0;
    for (uint32_t c = 0; c < cfg.classes; ++c) {
      n += cfg.credits.at(c);
    }
    return n;
  }

  void send_credits() {
    uint32_t wires = 0;
    for (uint32_t c = 0; c < cfg_.classes; ++c) {
      wires |= uint32_t(rx_.credit(SimPlatform::instance().cycles(), c)) << c;
    }
    if (wires != 0) {
      CreditOut.send(wires, rx_.credit_cycles());
    }
  }

  LinkCfg cfg_;
  link_ref::RxRef rx_;
  std::vector<std::vector<LinkFlit<Pkt>>> part_;   // arrived flits of an unfinished packet

  friend class SimObject<LinkRx<Pkt>>;
};

// Both ends and the wires between them.
template <typename Pkt>
struct Link {
  typename LinkTx<Pkt>::Ptr tx;
  typename LinkRx<Pkt>::Ptr rx;

  // Both ends in the execution domain that is being built.
  Link(const std::string& name, const LinkCfg& cfg)
    : tx(LinkTx<Pkt>::Create((name + "-tx").c_str(), cfg))
    , rx(LinkRx<Pkt>::Create((name + "-rx").c_str(), cfg)) {
    this->connect();
  }

  // The ends in two execution domains.
  Link(const std::string& name, const LinkCfg& cfg, uint32_t tx_domain, uint32_t rx_domain) {
    {
      SimPlatform::DomainScope scope(tx_domain);
      tx = LinkTx<Pkt>::Create((name + "-tx").c_str(), cfg);
    }
    {
      SimPlatform::DomainScope scope(rx_domain);
      rx = LinkRx<Pkt>::Create((name + "-rx").c_str(), cfg);
    }
    this->connect();
  }

private:
  void connect() {
    tx->WireOut.bind(&rx->WireIn);
    rx->CreditOut.bind(&tx->CreditIn);
  }
};

} // namespace vortex
