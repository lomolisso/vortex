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
#include "sm2sm_ref.h"
#include "vx_hash.h"
#include "vx_hier.h"

namespace vortex {

// A packet between two SMs of a GPC as the network sees it (sm2sm_dst and
// sm2sm_key in VX_sm2sm_pkg.sv); requests and replies add their fields.
struct Sm2SmPkt {
  uint32_t dst = 0;     // global SM index
  uint32_t key = 0;     // a request's line of shared memory, a reply's tag
  virtual ~Sm2SmPkt() {}
};

using Sm2SmWire = LinkWire<Sm2SmPkt>;

// Links to one neighbour level, by direction: up is towards the GPC.
struct Sm2SmLinks {
  std::vector<SimChannel<Sm2SmWire>> UpFlit, DnFlit;
  std::vector<SimChannel<uint32_t>>  UpCredit, DnCredit;   // for the flits of the same direction

  Sm2SmLinks(SimObjectBase* module, uint32_t n)
    : UpFlit(n, SimChannel<Sm2SmWire>(module))
    , DnFlit(n, SimChannel<Sm2SmWire>(module))
    , UpCredit(n, SimChannel<uint32_t>(module))
    , DnCredit(n, SimChannel<uint32_t>(module)) {}

  uint32_t size() const { return uint32_t(UpFlit.size()); }

  // Link `i` of the level below is link `at` of this one, the lower side of a level.
  void join(Sm2SmLinks& below, uint32_t i, uint32_t at) {
    below.UpFlit.at(i).bind(&UpFlit.at(at));
    UpCredit.at(at).bind(&below.UpCredit.at(i));
    DnFlit.at(at).bind(&below.DnFlit.at(i));
    below.DnCredit.at(i).bind(&DnCredit.at(at));
  }

  // Link `i` goes straight through a level, from its lower side to its upper one.
  void pass(Sm2SmLinks& upper, uint32_t i) {
    UpFlit.at(i).bind(&upper.UpFlit.at(i));
    upper.UpCredit.at(i).bind(&UpCredit.at(i));
    upper.DnFlit.at(i).bind(&DnFlit.at(i));
    DnCredit.at(i).bind(&upper.DnCredit.at(i));
  }

  // The SM's ends of link `i`.
  void join(LinkTx<Sm2SmPkt>& tx, LinkRx<Sm2SmPkt>& rx, uint32_t i) {
    tx.WireOut.bind(&UpFlit.at(i));
    UpCredit.at(i).bind(&tx.CreditIn);
    DnFlit.at(i).bind(&rx.WireIn);
    rx.CreditOut.bind(&DnCredit.at(i));
  }
};

// A switch between links that carry requests and replies (VX_sm2sm_unit), its
// decisions those of sm2sm_ref::UnitRef. The wire stages of a link count at its
// sending end, so a unit has those behind it.
class Sm2SmUnit : public SimObject<Sm2SmUnit> {
public:
  using Data  = LinkFlit<Sm2SmPkt>;
  using OutOf = std::function<uint32_t(uint32_t cls, const Sm2SmPkt&)>;

  std::vector<SimChannel<Sm2SmWire>> WireIn;
  std::vector<SimChannel<uint32_t>>  CreditOut;
  std::vector<SimChannel<Sm2SmWire>> WireOut;
  std::vector<SimChannel<uint32_t>>  CreditIn;

  // One of the switches of row `row` of `cfg`.
  Sm2SmUnit(const SimContext& ctx, const char* name, const sm2sm_ref::NetCfg& cfg, uint32_t row, const OutOf& out_of)
    : SimObject<Sm2SmUnit>(ctx, name)
    , WireIn(cfg.rows().at(row).inputs, SimChannel<Sm2SmWire>(this, sm2sm_ref::CLASSES * cfg.rows().at(row).depth))
    , CreditOut(WireIn.size(), SimChannel<uint32_t>(this))
    , WireOut(cfg.rows().at(row).outputs, SimChannel<Sm2SmWire>(this))
    , CreditIn(WireOut.size(), SimChannel<uint32_t>(this, sm2sm_ref::CLASSES * (cfg.behind(row).stages + 2)))
    , unit_(cfg, row, [](uint32_t, uint32_t out) { return out; })
    , out_of_(out_of)
    , given_(WireIn.size()) {
    auto r = cfg.rows().at(row);
    auto front = cfg.link(r.stages, r.depth), behind = cfg.behind(row);
    credit_cycles_ = front.clk_div + front.wire_cycles();
    flit_cycles_   = behind.flit_cycles() + behind.wire_cycles();
    // Every way out of here carries at least one cycle and a credit.
    for (auto& c : CreditOut) c.mark_boundary();
    for (auto& w : WireOut) w.mark_boundary();
    // Credits count on arrival, before any tick of that cycle.
    for (uint32_t o = 0; o < CreditIn.size(); ++o) {
      CreditIn.at(o).tx_callback([this, o](const uint32_t& classes, uint64_t) {
        for (uint32_t c = 0; c < sm2sm_ref::CLASSES; ++c) {
          if ((classes >> c) & 1)
            unit_.credit(o, c);
        }
      });
    }
  }

  // What is inside is in no channel, so the platform cannot see it.
  bool idle() const { return unit_.idle(); }

protected:
  void on_reset() {
    unit_.reset();
  }

  void on_tick() {
    for (auto& c : CreditIn) {
      while (!c.empty()) c.pop();
    }
    for (uint32_t i = 0; i < WireIn.size(); ++i) {
      auto& in = WireIn.at(i);
      while (!in.empty()) {
        auto& w = in.peek();
        unit_.push(i, w.cls, {w.flit, out_of_(w.cls, *w.flit.pkt), w.flit.head(), w.flit.tail()});
        in.pop();
      }
    }
    starts_.clear();
    taken_.clear();
    unit_.tick(SimPlatform::instance().cycles(), starts_, taken_);
    for (auto& s : starts_) {
      WireOut.at(s.output).send(Sm2SmWire{s.flit.data, s.cls}, flit_cycles_);
    }
    for (auto& t : taken_) given_[t.input] |= 1u << t.cls;
    for (auto& t : taken_) {
      if (given_[t.input] != 0) {
        CreditOut.at(t.input).send(given_[t.input], credit_cycles_);
        given_[t.input] = 0;
      }
    }
    if (unit_.idle() && this->quiet()) {
      this->tick_sleep();
    }
  }

private:
  bool quiet() const {
    for (auto& w : WireIn) if (w.size() != 0) return false;
    for (auto& c : CreditIn) if (c.size() != 0) return false;
    return true;
  }

  sm2sm_ref::UnitRef<Data> unit_;
  OutOf    out_of_;
  uint32_t credit_cycles_ = 0;
  uint32_t flit_cycles_   = 0;
  std::vector<sm2sm_ref::UnitRef<Data>::Start> starts_;
  std::vector<sm2sm_ref::UnitRef<Data>::Taken> taken_;
  std::vector<uint32_t> given_;     // classes that give a place back in this cycle, per input

  friend class SimObject<Sm2SmUnit>;
};

// The slots of the network in a TPC, a CPC and a GPC (VX_sm2sm_tpc, _cpc, _gpc):
// the same links below and above for every topology. SMs are numbered {CPC, TPC,
// SM in TPC}.
class Sm2SmSlot {
protected:
  explicit Sm2SmSlot(const sm2sm_ref::NetCfg& cfg) : cfg_(cfg), shape_{1, 1, cfg.cpcs, cfg.tpcs, cfg.sms} {
    __assert(cfg.refused() == nullptr, cfg.refused());
  }

  uint32_t port(uint32_t sm) const {
    auto p = hier::decode(shape_, sm % shape_.sms_per_gpc());
    return (p.cpc * cfg_.tpcs + p.tpc_slot) * cfg_.sms + p.parity;
  }

  // Row `row` of the golden's switches: which output a packet leaves by.
  Sm2SmUnit::OutOf out_of(uint32_t row) const {
    return [this, row](uint32_t, const Sm2SmPkt& p) {
      uint32_t dst  = this->port(p.dst);
      uint32_t path = vx_hash_sm2sm_path(p.key, dst, cfg_.uplinks);
      return cfg_.route(row, dst, path);
    };
  }

  static bool idle(const std::vector<Sm2SmUnit::Ptr>& units) {
    for (auto& u : units) if (!u->idle()) return false;
    return true;
  }

  sm2sm_ref::NetCfg cfg_;
  hier::Shape shape_;
};

class Sm2SmTpc : public SimObject<Sm2SmTpc>, private Sm2SmSlot {
public:
  Sm2SmLinks Dn, Up;

  Sm2SmTpc(const SimContext& ctx, const char* name, const sm2sm_ref::NetCfg& cfg)
    : SimObject<Sm2SmTpc>(ctx, name)
    , Sm2SmSlot(cfg)
    , Dn(this, cfg.sms)
    , Up(this, cfg.sms) {
    for (uint32_t i = 0; i < Dn.size(); ++i)
      Dn.pass(Up, i);
  }

  bool idle() const { return true; }

protected:
  void on_reset() {}
  friend class SimObject<Sm2SmTpc>;
};

class Sm2SmCpc : public SimObject<Sm2SmCpc>, private Sm2SmSlot {
public:
  Sm2SmLinks Dn, Up;

  Sm2SmCpc(const SimContext& ctx, const char* name, const sm2sm_ref::NetCfg& cfg)
    : SimObject<Sm2SmCpc>(ctx, name)
    , Sm2SmSlot(cfg)
    , Dn(this, cfg.cpc_sms())
    , Up(this, cfg.topology == sm2sm_ref::FLAT ? cfg.cpc_sms() : cfg.uplinks) {
    if (cfg.topology == sm2sm_ref::FLAT) {
      for (uint32_t i = 0; i < Dn.size(); ++i)
        Dn.pass(Up, i);
      return;
    }
    units_.push_back(Sm2SmUnit::Create((this->name() + "-up").c_str(), cfg_, 0u, this->out_of(0)));
    auto& up = *units_[0];
    for (uint32_t i = 0; i < Dn.size(); ++i) {
      Dn.UpFlit.at(i).bind(&up.WireIn.at(i));
      up.CreditOut.at(i).bind(&Dn.UpCredit.at(i));
    }
    for (uint32_t u = 0; u < Up.size(); ++u) {
      up.WireOut.at(u).bind(&Up.UpFlit.at(u));
      Up.UpCredit.at(u).bind(&up.CreditIn.at(u));
    }
    // An egress block per SM of a TPC, with one link from every plane.
    for (uint32_t s = 0; s < cfg.sms; ++s) {
      units_.push_back(Sm2SmUnit::Create((this->name() + "-egress" + std::to_string(s)).c_str(), cfg_, 2u, this->out_of(2)));
      auto& egress = *units_.back();
      for (uint32_t p = 0; p < cfg.planes; ++p) {
        Up.DnFlit.at(p * cfg.sms + s).bind(&egress.WireIn.at(p));
        egress.CreditOut.at(p).bind(&Up.DnCredit.at(p * cfg.sms + s));
      }
      for (uint32_t t = 0; t < cfg.tpcs; ++t) {
        egress.WireOut.at(t).bind(&Dn.DnFlit.at(t * cfg.sms + s));
        Dn.DnCredit.at(t * cfg.sms + s).bind(&egress.CreditIn.at(t));
      }
    }
  }

  bool idle() const { return Sm2SmSlot::idle(units_); }

protected:
  void on_reset() {}

private:
  std::vector<Sm2SmUnit::Ptr> units_;
  friend class SimObject<Sm2SmCpc>;
};

class Sm2SmGpc : public SimObject<Sm2SmGpc>, private Sm2SmSlot {
public:
  Sm2SmLinks Dn;

  Sm2SmGpc(const SimContext& ctx, const char* name, const sm2sm_ref::NetCfg& cfg)
    : SimObject<Sm2SmGpc>(ctx, name)
    , Sm2SmSlot(cfg)
    , Dn(this, cfg.topology == sm2sm_ref::FLAT ? cfg.ends() : cfg.cpcs * cfg.uplinks) {
    // The planes, or the one crossbar of the flat topology.
    bool flat    = cfg.topology == sm2sm_ref::FLAT;
    uint32_t row = flat ? 0 : 1;
    uint32_t per = flat ? Dn.size() : cfg.sms;       // links of a CPC to one unit
    for (uint32_t p = 0; p < cfg.rows().at(row).units; ++p) {
      std::string uname = this->name() + (flat ? "-flat" : "-plane" + std::to_string(p));
      units_.push_back(Sm2SmUnit::Create(uname.c_str(), cfg_, row, this->out_of(row)));
      auto& unit = *units_.back();
      for (uint32_t i = 0; i < unit.WireIn.size(); ++i) {
        uint32_t l = flat ? i : i / per * cfg.uplinks + p * per + i % per;
        Dn.UpFlit.at(l).bind(&unit.WireIn.at(i));
        unit.CreditOut.at(i).bind(&Dn.UpCredit.at(l));
        unit.WireOut.at(i).bind(&Dn.DnFlit.at(l));
        Dn.DnCredit.at(l).bind(&unit.CreditIn.at(i));
      }
    }
  }

  bool idle() const { return Sm2SmSlot::idle(units_); }

protected:
  void on_reset() {}

private:
  std::vector<Sm2SmUnit::Ptr> units_;
  friend class SimObject<Sm2SmGpc>;
};

} // namespace vortex
