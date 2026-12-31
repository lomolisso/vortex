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
#include "noc_link.h"
#include "xbar_ref.h"

namespace vortex {

// One switch of the way between SMs and L2 slices (VX_noc_switch with its input
// stores): the receiving end of every link before it and the sending end of every
// link behind it. Its decisions are those of xbar_ref.
template <typename Pkt>
class NocSwitch : public SimObject<NocSwitch<Pkt>> {
public:
  using Ptr   = std::shared_ptr<NocSwitch<Pkt>>;
  using Data  = LinkFlit<Pkt>;
  using DstOf = std::function<uint32_t(const Pkt&)>;
  using NeedOf = std::function<uint32_t(const Pkt&)>;     // of a packet in front of the counted places (xbar_ref::Need)
  using PlaceOf = std::function<uint32_t(const Pkt&)>;    // of one that had such a place: whose it was, group << 1 | push
  using SetOf = std::function<uint64_t(const Pkt&)>;      // of one with several receivers: dst + k for every bit k; else 0

  std::vector<SimChannel<LinkWire<Pkt>>> WireIn;
  std::vector<SimChannel<uint32_t>>      CreditOut;    // bit 0: a credit; above it the output whose flit left
  std::vector<SimChannel<LinkWire<Pkt>>> WireOut;
  std::vector<SimChannel<uint32_t>>      CreditIn;
  std::vector<SimChannel<uint32_t>>      PlaceOut;     // per input, with `reports`
  std::vector<SimChannel<uint32_t>>      PlaceIn;      // per output, with `places`

  // Row `row` of `cfg`: 0 in front of the lanes between the rows, 1 behind them. With
  // `set_of` a switch has to know its number in the row.
  NocSwitch(const SimContext& ctx, const char* name, const xbar_ref::NetCfg& cfg, uint32_t row, const DstOf& dst_of,
            const NeedOf& need_of = nullptr, const PlaceOf& place_of = nullptr,
            const SetOf& set_of = nullptr, uint32_t unit = 0)
    : SimObject<NocSwitch<Pkt>>(ctx, name)
    , WireIn(cfg.unit(row).inputs, SimChannel<LinkWire<Pkt>>(this, cfg.link(row).credits[0]))
    , CreditOut(cfg.unit(row).inputs, SimChannel<uint32_t>(this))
    , WireOut(cfg.unit(row).outputs, SimChannel<LinkWire<Pkt>>(this))
    , CreditIn(cfg.unit(row).outputs, SimChannel<uint32_t>(this, cfg.link(row + 1).stages + 2))
    , PlaceOut(cfg.unit(row).reports ? cfg.unit(row).inputs : 0, SimChannel<uint32_t>(this))
    , PlaceIn(cfg.unit(row).places ? cfg.unit(row).outputs : 0, SimChannel<uint32_t>(this, 6))    // one per cycle, up to four on the way
    , unit_(xbar_ref::make_unit<Data>(cfg, row, unit))
    , credit_cycles_(cfg.link(row).clk_div + cfg.link(row).wire_cycles())
    , flit_cycles_(cfg.link(row + 1).flit_cycles() + cfg.link(row + 1).wire_cycles())
    , place_cycles_(cfg.unit(row).late())
    , dst_of_(dst_of)
    , need_of_(need_of)
    , place_of_(place_of)
    , set_of_(set_of)
    , in_flits_(WireIn.size())
    , out_flits_(WireOut.size()) {
    // Every way out of here carries at least one cycle and a credit.
    for (auto& c : CreditOut) c.mark_boundary();
    for (auto& w : WireOut) w.mark_boundary();
    for (uint32_t o = 0; o < CreditIn.size(); ++o) {
      CreditIn.at(o).tx_callback([this, o](const uint32_t& wires, uint64_t) { unit_->credit(o, wires >> 1); });
    }
    for (auto& p : PlaceOut) p.mark_boundary();
    for (uint32_t o = 0; o < PlaceIn.size(); ++o) {
      PlaceIn.at(o).tx_callback([this, o](const uint32_t& whose, uint64_t) {
        __assert(unit_->place(o, whose >> 1, whose & 1), this->name() << ": output " << o << ": group " << (whose >> 1) << " gives back a place it does not hold");
      });
    }
  }

  // Flits since reset: arrived at an input, sent by an output.
  uint64_t in_flits(uint32_t lane) const { return in_flits_.at(lane); }
  uint64_t out_flits(uint32_t lane) const { return out_flits_.at(lane); }

  // Counted places behind an output that a group of inputs has.
  uint32_t placed(uint32_t output, uint32_t group) const { return unit_->placed(output, group); }

  // What is inside is in no channel, so the platform cannot see it.
  bool idle() const { return unit_->idle(); }

protected:
  void on_reset() {
    unit_->reset();
    in_flits_.assign(in_flits_.size(), 0);
    out_flits_.assign(out_flits_.size(), 0);
  }

  void on_tick() {
    for (auto& c : CreditIn) {
      while (!c.empty()) c.pop();
    }
    for (auto& p : PlaceIn) {
      while (!p.empty()) p.pop();
    }
    for (uint32_t i = 0; i < WireIn.size(); ++i) {
      auto& in = WireIn.at(i);
      while (!in.empty()) {
        auto& f = in.peek().flit;
        unit_->push(i, {f, dst_of_(*f.pkt), f.head(), f.tail(), set_of_ ? set_of_(*f.pkt) : 0, (need_of_ && f.head()) ? need_of_(*f.pkt) : 0});
        in.pop();
        ++in_flits_[i];
      }
    }
    sent_.clear();
    unit_->tick(SimPlatform::instance().cycles(), sent_);
    for (auto& f : sent_.flits) {
      WireOut.at(f.output).send(LinkWire<Pkt>{f.flit.data, 0}, f.late + flit_cycles_);
      ++out_flits_[f.output];
    }
    for (auto& c : sent_.credits) {
      CreditOut.at(c.input).send(1 | c.output << 1, credit_cycles_);
    }
    for (auto& f : sent_.freed) {
      PlaceOut.at(f.input).send(place_of_(*f.flit.data.pkt), place_cycles_);
    }
    if (unit_->settled() && this->quiet()) {
      this->tick_sleep();
    }
  }

private:
  bool quiet() const {
    for (auto& w : WireIn) {
      if (w.size() != 0)
        return false;
    }
    for (auto& c : CreditIn) {
      if (c.size() != 0)
        return false;
    }
    for (auto& p : PlaceIn) {
      if (p.size() != 0)
        return false;
    }
    return true;
  }

  std::unique_ptr<xbar_ref::UnitRef<Data>> unit_;
  uint32_t credit_cycles_;
  uint32_t flit_cycles_;
  uint32_t place_cycles_;
  DstOf   dst_of_;
  NeedOf  need_of_;
  PlaceOf place_of_;
  SetOf   set_of_;
  xbar_ref::Sent<Data> sent_;
  std::vector<uint64_t> in_flits_, out_flits_;

  friend class SimObject<NocSwitch<Pkt>>;
};

// The lanes between a first and a second row of switches, both ways.
template <typename Pkt>
void noc_join(const xbar_ref::NetCfg& cfg, const std::vector<typename NocSwitch<Pkt>::Ptr>& first,
              const std::vector<typename NocSwitch<Pkt>::Ptr>& second) {
  const uint32_t outs = cfg.unit(0).outputs;
  for (uint32_t w = 0; w < cfg.links(1); ++w) {
    auto& a = *first.at(w / outs);
    auto far = cfg.far_end(w);
    auto& b = *second.at(far.first);
    a.WireOut.at(w % outs).bind(&b.WireIn.at(far.second));
    b.CreditOut.at(far.second).bind(&a.CreditIn.at(w % outs));
  }
}

// Input i of the switch behind the counted places tells output i of the one in front.
template <typename Pkt, typename Ahead>
void noc_join_places(NocSwitch<Pkt>& behind, NocSwitch<Ahead>& ahead) {
  for (uint32_t i = 0; i < behind.PlaceOut.size(); ++i)
    behind.PlaceOut.at(i).bind(&ahead.PlaceIn.at(i));
}

template <typename Pkt>
void noc_join_source(LinkTx<Pkt>& tx, NocSwitch<Pkt>& sw, uint32_t input) {
  tx.WireOut.bind(&sw.WireIn.at(input));
  sw.CreditOut.at(input).bind(&tx.CreditIn);
}

template <typename Pkt>
void noc_join_dest(NocSwitch<Pkt>& sw, uint32_t output, LinkRx<Pkt>& rx) {
  sw.WireOut.at(output).bind(&rx.WireIn);
  rx.CreditOut.bind(&sw.CreditIn.at(output));
}

} // namespace vortex
