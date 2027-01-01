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

#include <map>

#include "xbar_ref.h"

// Golden model of the network between the SMs of a GPC (hw/rtl/noc/VX_sm2sm_*.sv).
// Every topology is rows of switches (xbar_ref::SwitchRef) with credited links of
// two classes in front of, between and behind them. The classes, requests (0) and
// replies (1), have their own stores and credits everywhere and share only wires:
// each class has its own switch, and a few flits of each wait at an output for
// their turn on the link.
//
// SMs are numbered {CPC, TPC, SM in TPC}. The path of a packet follows from its
// line and target (vx_hash_sm2sm_path); a topology with one way between two SMs ignores it.

namespace sm2sm_ref {

using link_ref::LinkCfg;
using xbar_ref::Flit;

constexpr uint32_t CLASSES = 2;
constexpr uint32_t LINE_SIZE = 128;
enum Topology { FLAT = 0, PLANES = 1 };

struct NetCfg {
  uint32_t topology = PLANES;
  uint32_t cpcs = 4, tpcs = 2, sms = 2;             // CPCs, TPCs per CPC, SMs per TPC
  uint32_t uplinks = 4;                             // per CPC
  uint32_t planes  = 2;
  std::array<uint32_t, 3> depth{{16, 16, 16}};      // flits per input and class: CPC, plane, egress block
  std::array<uint32_t, 3> reads{{1, 1, 1}};         // of an input's store per cycle and class
  uint32_t wait = 4;                                // flits per class in front of an output's link
  std::array<uint32_t, 4> stages{{1, 1, 1, 1}};     // SM to CPC, CPC to plane, plane to egress block, egress block to SM
  std::array<uint32_t, CLASSES> max_len{{5, 4}};    // a line in 32-byte flits, and a request's byte mask
  uint32_t end_depth = 16;                          // flits per class at the SM

  uint32_t cpc_sms() const { return tpcs * sms; }
  uint32_t ends() const { return cpcs * this->cpc_sms(); }

  // A row of equal switches, and the link in front of it.
  struct Row { uint32_t units, inputs, outputs, depth, stages, reads; };

  std::vector<Row> rows() const {
    if (topology == FLAT)
      return {{1, this->ends(), this->ends(), depth[1], stages[0] + stages[1], reads[1]}};
    return {{cpcs, this->cpc_sms(), uplinks, depth[0], stages[0], reads[0]},
            {planes, cpcs * uplinks / planes, cpcs * sms, depth[1], stages[1], reads[1]},
            {cpcs * sms, planes, tpcs, depth[2], stages[2], reads[2]}};
  }
  LinkCfg behind(uint32_t r) const {
    auto all = this->rows();
    return r + 1 < all.size() ? this->link(all[r+1].stages, all[r+1].depth) : this->to_sm();
  }
  // The links as an SM sees them, whatever is behind them.
  LinkCfg to_net() const { auto r = this->rows().front(); return this->link(r.stages, r.depth); }
  LinkCfg to_sm() const { return this->link(this->end_stages(), end_depth); }
  uint32_t end_stages() const { return topology == FLAT ? stages[2] + stages[3] : stages[3]; }

  // Output of a switch of row r.
  uint32_t route(uint32_t r, uint32_t dst, uint32_t path) const {
    if (topology == FLAT)
      return dst;
    uint32_t cpc = dst / this->cpc_sms(), tpc = dst / sms % tpcs, sm = dst % sms;
    return r == 0 ? path : r == 1 ? cpc * sms + sm : tpc;
  }

  // Where output o of unit u of row r leads: {unit, input} of the next row, or {0, SM}.
  std::pair<uint32_t, uint32_t> next(uint32_t r, uint32_t u, uint32_t o) const {
    if (topology == FLAT)
      return {0, o};
    uint32_t per = uplinks / planes;
    if (r == 0)
      return {o / per, u * per + o % per};
    if (r == 1)
      return {o, u};
    return {0, u / sms * this->cpc_sms() + o * sms + u % sms};
  }

  // Input of the first row that SM s leads to.
  std::pair<uint32_t, uint32_t> first(uint32_t s) const {
    if (topology == FLAT)
      return {0, s};
    return {s / this->cpc_sms(), s % this->cpc_sms()};
  }

  LinkCfg link(uint32_t stages, uint32_t depth) const {
    LinkCfg c;
    c.classes = CLASSES;
    c.stages  = stages;
    for (uint32_t k = 0; k < CLASSES; ++k) {
      c.credits[k] = depth;
      c.max_len[k] = max_len[k];
    }
    return c;
  }

  // nullptr, or why no such network can be built.
  const char* refused() const {
    if (topology > PLANES)
      return "unknown topology";
    if (topology == PLANES && (planes == 0 || uplinks % planes != 0))
      return "the uplinks of a CPC must share the planes evenly";
    for (auto& r : this->rows()) {
      if (r.reads == 0 || r.outputs % r.reads != 0)
        return "the reads of a store must share the outputs evenly";
      if (auto e = this->link(r.stages, r.depth).refused())
        return e;
    }
    return this->to_sm().refused();
  }
};

#ifdef VX_CFG_SM2SM_TOPOLOGY
// The network of this build; VX_config.h names one of the topologies.
inline NetCfg built() {
  NetCfg c;
  c.topology = sm2sm_ref::VX_CFG_SM2SM_TOPOLOGY;
  c.max_len  = {{LINE_SIZE / VX_CFG_SM2SM_FLIT_BYTES + 1, LINE_SIZE / VX_CFG_SM2SM_FLIT_BYTES}};
  c.cpcs     = VX_CFG_CPCS_PER_GPC;
  c.tpcs     = VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE / VX_CFG_CPCS_PER_GPC;
  c.sms      = VX_CFG_SOCKET_SIZE;
  c.uplinks  = VX_CFG_SM2SM_LINKS_PER_CPC;
  c.planes   = VX_CFG_SM2SM_LINKS_PER_CPC / VX_CFG_SOCKET_SIZE;
  c.depth.fill(VX_CFG_SM2SM_DEPTH);
  c.stages    = {{VX_CFG_SM2SM_STAGES_SM, VX_CFG_SM2SM_STAGES_CPC, VX_CFG_SM2SM_STAGES_CPC, VX_CFG_SM2SM_STAGES_SM}};
  c.end_depth = VX_CFG_SM2SM_DEPTH;
  return c;
}
#endif

// One switch of a row with the sending ends of the links behind it.
template <typename Data>
class UnitRef {
public:
  struct Start { uint32_t output, cls; Flit<Data> flit; };
  struct Taken { uint32_t input, cls; };
  using RouteOf = std::function<uint32_t(uint32_t cls, uint32_t dst)>;

  UnitRef(const NetCfg& cfg, uint32_t row, const RouteOf& route)
    : outputs_(cfg.rows().at(row).outputs)
    , wait_(outputs_)
    , tx_(outputs_, link_ref::TxRef(cfg.behind(row))) {
    auto r = cfg.rows().at(row);
    xbar_ref::SwitchCfg s;
    s.inputs   = r.inputs;
    s.outputs  = r.outputs;
    s.in_depth = r.depth;
    s.blocks   = r.reads;
    LinkCfg in, wait;
    in.credits[0]   = r.depth;
    wait.credits[0] = cfg.wait;
    for (uint32_t c = 0; c < CLASSES; ++c) {
      in.max_len[0] = wait.max_len[0] = cfg.max_len[c];
      sw_.emplace_back(new xbar_ref::SwitchRef<Data>(s, in, wait, [route, c](uint32_t, uint32_t dst) { return route(c, dst); }));
    }
  }

  void reset() {
    for (auto& s : sw_) s->reset();
    for (auto& t : tx_) t.reset();
    for (auto& w : wait_) for (auto& c : w) c.clear();
    chosen_.clear();
  }

  // Before the tick of the cycle in which it arrives.
  void push(uint32_t input, uint32_t cls, const Flit<Data>& f) { sw_[cls]->push(input, f); }
  void credit(uint32_t output, uint32_t cls) { tx_[output].credit(cls); }

  // Flits whose first beat is on the wires in this cycle, and places given back.
  void tick(uint64_t now, std::vector<Start>& starts, std::vector<Taken>& taken) {
    while (!chosen_.empty() && chosen_.front().due == now) {
      auto& f = chosen_.front();
      wait_[f.output][f.cls].push_back(f.flit);
      chosen_.pop_front();
    }
    freed_.clear();
    for (uint32_t o = 0; o < outputs_; ++o) {
      uint32_t valid = 0;
      for (uint32_t c = 0; c < CLASSES; ++c)
        valid |= uint32_t(!wait_[o][c].empty()) << c;
      auto s = tx_[o].tick(now, valid);
      if (s.start >= 0) {
        starts.push_back({o, uint32_t(s.start), wait_[o][s.start].front()});
        wait_[o][s.start].pop_front();
        freed_.push_back({o, uint32_t(s.start)});
      }
    }
    for (uint32_t c = 0; c < CLASSES; ++c) {
      sent_.clear();
      sw_[c]->tick(now, sent_);
      for (auto& f : sent_.flits)
        chosen_.push_back({now + f.late, f.output, c, f.flit});
      for (auto& k : sent_.credits)
        taken.push_back({k.input, c});
    }
    // A place in front of a link counts from the next cycle on.
    for (auto& f : freed_)
      sw_[f.cls]->credit(f.output);
  }

  bool idle() const {
    if (!chosen_.empty())
      return false;
    for (auto& s : sw_) if (!s->idle()) return false;
    for (auto& t : tx_) if (!t.idle()) return false;
    for (auto& w : wait_) for (auto& c : w) if (!c.empty()) return false;
    return true;
  }

private:
  struct Chosen { uint64_t due; uint32_t output, cls; Flit<Data> flit; };
  struct Freed  { uint32_t output, cls; };

  uint32_t outputs_;
  std::vector<std::unique_ptr<xbar_ref::SwitchRef<Data>>> sw_;        // per class
  std::deque<Chosen> chosen_;                                         // on their way through a switch
  std::vector<std::array<std::deque<Flit<Data>>, CLASSES>> wait_;     // per output
  std::vector<link_ref::TxRef> tx_;
  std::vector<Freed> freed_;
  xbar_ref::Sent<Data> sent_;
};

template <typename Data>
class NetRef {
public:
  struct Payload {
    Data     data{};
    uint32_t path = 0;
  };
  using F = Flit<Data>;

  struct In {
    std::vector<uint32_t> valid;          // per SM, a bit per class; held until taken
    std::vector<std::array<F, CLASSES>> flit;
    std::vector<std::array<uint32_t, CLASSES>> path;
    std::vector<uint32_t> out_ready;
    explicit In(uint32_t n) : valid(n), flit(n), path(n), out_ready(n) {}
  };
  struct Out {
    std::vector<uint32_t> in_ready;
    std::vector<uint32_t> valid;
    std::vector<std::array<F, CLASSES>> flit;
  };

  explicit NetRef(const NetCfg& cfg) : cfg_(cfg), rows_(cfg.rows()) {
    uint32_t n = cfg.ends();
    out_.in_ready.resize(n);
    out_.valid.resize(n);
    out_.flit.resize(n);
    auto front = cfg.to_net();
    hops_.resize(rows_.size() + 1);
    hops_[0].link = front;
    for (uint32_t i = 0; i < n; ++i) tx_.emplace_back(front);
    for (size_t r = 0; r < rows_.size(); ++r) {
      auto& row = rows_[r];
      hops_[r+1].link = cfg.behind(r);
      units_.emplace_back();
      for (uint32_t u = 0; u < row.units; ++u) {
        units_[r].emplace_back(new UnitRef<Payload>(cfg, r, [this, r](uint32_t, uint32_t dst) {
          return cfg_.route(r, dst & 0xffff, dst >> 16);
        }));
      }
    }
    for (uint32_t i = 0; i < n; ++i) rx_.emplace_back(hops_.back().link);
    buf_.resize(n);
  }

  const Out& tick(const In& in) {
    // what arrives in this cycle
    for (size_t h = 0; h < hops_.size(); ++h) {
      auto& hop = hops_[h];
      while (!hop.credits.empty() && hop.credits.front().due == now_) {
        auto& c = hop.credits.front();
        if (h == 0)
          tx_[c.lane].credit(c.cls);
        else
          units_[h-1][c.lane / rows_[h-1].outputs]->credit(c.lane % rows_[h-1].outputs, c.cls);
        hop.credits.pop_front();
      }
      while (!hop.flits.empty() && hop.flits.front().due == now_) {
        auto& f = hop.flits.front();
        if (h == rows_.size()) {
          auto end = cfg_.next(h - 1, f.lane / rows_[h-1].outputs, f.lane % rows_[h-1].outputs).second;
          rx_[end].push(f.cls, f.flit.tail);
          buf_[end][f.cls].push_back(this->plain(f.flit));
        } else {
          auto at = h ? cfg_.next(h - 1, f.lane / rows_[h-1].outputs, f.lane % rows_[h-1].outputs) : cfg_.first(f.lane);
          units_[h][at.first]->push(at.second, f.cls, f.flit);
        }
        hop.flits.pop_front();
      }
    }

    // the SMs' ends of the first links
    for (uint32_t i = 0; i < cfg_.ends(); ++i) {
      auto s = tx_[i].tick(now_, in.valid[i]);
      out_.in_ready[i] = (s.done >= 0) ? (1u << s.done) : 0;
      if (s.start >= 0) {
        Flit<Payload> f;
        f.data.data = in.flit[i][s.start].data;
        f.head = in.flit[i][s.start].head;
        f.tail = in.flit[i][s.start].tail;
        f.dst  = in.flit[i][s.start].dst | (in.path[i][s.start] << 16);
        this->send(0, i, s.start, f);
      }
    }

    for (size_t r = 0; r < rows_.size(); ++r) {
      for (uint32_t u = 0; u < rows_[r].units; ++u) {
        starts_.clear();
        taken_.clear();
        units_[r][u]->tick(now_, starts_, taken_);
        for (auto& f : starts_)
          this->send(r + 1, u * rows_[r].outputs + f.output, f.cls, f.flit);
        for (auto& t : taken_)
          this->give(r, u, t.input, t.cls);
      }
    }

    // the SMs' ends of the last links
    for (uint32_t i = 0; i < cfg_.ends(); ++i) {
      out_.valid[i] = 0;
      for (uint32_t c = 0; c < CLASSES; ++c) {
        if (!rx_[i].valid(c))
          continue;
        out_.valid[i] |= 1u << c;
        out_.flit[i][c] = buf_[i][c].front();
        if ((in.out_ready[i] >> c) & 1) {
          rx_[i].pop(c);
          buf_[i][c].pop_front();
        }
      }
      for (uint32_t c = 0; c < CLASSES; ++c) {
        if (rx_[i].credit(now_, c))
          this->give(rows_.size(), 0, i, c);
      }
    }
    ++now_;
    return out_;
  }

  uint64_t now() const { return now_; }

private:
  struct OnWire {
    uint64_t due;
    uint32_t lane, cls;
    Flit<Payload> flit;
  };
  struct OnCredit {
    uint64_t due;
    uint32_t lane, cls;
  };
  struct Hop {                    // the links in front of row h, or of the SMs
    LinkCfg link;
    std::deque<OnWire> flits;
    std::deque<OnCredit> credits;
  };
  F plain(const Flit<Payload>& f) const {
    F p;
    p.data = f.data.data;
    p.dst  = f.dst & 0xffff;
    p.head = f.head;
    p.tail = f.tail;
    return p;
  }

  void send(size_t h, uint32_t lane, uint32_t c, const Flit<Payload>& f) {
    auto& hop = hops_[h];
    hop.flits.push_back({now_ + hop.link.flit_cycles() + hop.link.wire_cycles(), lane, c, f});
  }

  // A place at input i of unit u behind hop h.
  void give(size_t h, uint32_t u, uint32_t i, uint32_t c) {
    auto& hop = hops_[h];
    uint32_t lanes = h ? rows_[h-1].units * rows_[h-1].outputs : cfg_.ends();
    if (back_.size() <= h) back_.resize(hops_.size());
    if (back_[h].empty()) {
      for (uint32_t l = 0; l < lanes; ++l) {
        auto at = h ? cfg_.next(h - 1, l / rows_[h-1].outputs, l % rows_[h-1].outputs) : cfg_.first(l);
        back_[h][at] = l;
      }
    }
    hop.credits.push_back({now_ + hop.link.clk_div + hop.link.wire_cycles(), back_[h].at({u, i}), c});
  }

  NetCfg cfg_;
  std::vector<NetCfg::Row> rows_;
  uint64_t now_ = 0;
  std::vector<Hop> hops_;
  std::vector<link_ref::TxRef> tx_;                  // of the SMs
  std::vector<std::vector<std::unique_ptr<UnitRef<Payload>>>> units_;  // per row
  std::vector<std::map<std::pair<uint32_t, uint32_t>, uint32_t>> back_;
  std::vector<link_ref::RxRef> rx_;
  std::vector<std::array<std::deque<F>, CLASSES>> buf_;
  std::vector<typename UnitRef<Payload>::Start> starts_;
  std::vector<typename UnitRef<Payload>::Taken> taken_;
  Out out_;
};

} // namespace sm2sm_ref
