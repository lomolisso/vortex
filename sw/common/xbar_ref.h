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
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <queue>
#include <utility>
#include <vector>

#include "link_ref.h"

// Golden model of the switches between the SMs and the L2 slices of a partition
// (hw/rtl/noc/VX_noc_switch.sv, sim/simx/mem/noc_switch.h), and of one direction
// of the whole way: sources, a first row of switches, a second row, destinations,
// with a credited link in front of, between and behind them. Requests pass the
// request switch of their CPC and the entry switch of their MP, replies the reply
// switch of the MP and the egress blocks of the CPC. SimX runs SwitchRef itself;
// the RTL bench compares the hardware with NetRef every cycle.
//
// A switch input is one store with a queue per output. A packet asks for its
// output once it is there whole. An output is given away per flit, and only
// against a credit of the buffer at the far end of its link, so an output never
// waits for anything and an input whose output has no credit serves the others.
//
// Timing, in core cycles. A flit in its queue in cycle t can be given its output
// in t and is on the wires LATE cycles later (command, store, crosspoint). Its
// place in the store is credited in t+1.
//
// An output chooses its input one cycle ahead. Queues are private to an input
// and an output, so the choice is as good as one made in the cycle itself, but
// for one thing: which inputs will be busy with an open packet is only foreseen
// from what the outputs asked for the cycle before.
//
// Behind an output there may be several destinations that share the far buffer (the
// slices of an MP, behind a lane). So that one of them that stands still does not
// keep the others from it, a flit may take a place there only while its destination
// holds fewer than are free: alone it gets half, and the more destinations stand
// still, the less each of them holds. That is asked once, before the head and for the
// longest packet, so an open packet never waits for its share. The count is two
// cycles old when it decides, so a destination may take two flits more.
// The share opens for moments only, and an input that is busy then would miss every
// one of them. So the inputs that waited for a destination when a flit for it went
// go in rounds: until each of them has had its turn, no other may start one for it.
// Packets for the other destinations pass meanwhile.
// The input then keeps a queue per destination, or the packet that has to wait
// would stand in front of the others. With each place that comes back, the far end
// says whose it was.
//
// A flit may have several receivers. It then stands in the queue of every output it
// needs but takes one place in the store, which is free once the last copy has left.
// The copies leave independently: one that waits for its output holds the place, not
// the flits behind it on the way to other outputs.
//
// What a packet causes behind its output may need a place in a store of its own, the
// answer of a slice for example. Then the packet leaves only against such a place, and
// that store can never be the reason that a slice stops. The inputs form groups (the
// CPCs) that share the places: a group may take one while it holds fewer than are free,
// for a push only while its pushes are also fewer than half of the free ones. So a
// group alone gets half of the places, its pushes a third of them, and nobody can keep
// the last ones from the others. The switch with that store reports each flit that has
// left it. These counts are two cycles old as well, and in two cycles an output gives
// out two places at most. A queue that gave a flit in both of the last two cycles has
// not yet read what its next one needs, and takes it for a push.
//
// An output leaves out busy inputs and notes the ones it passed over, also when
// it stands idle because all of them are busy. One output
// of a block at a time then holds itself for such an input (VX_noc_switch has the
// reasons and the bound).

namespace xbar_ref {

using link_ref::LinkCfg;

struct SwitchCfg {
  uint32_t inputs   = 1;
  uint32_t outputs  = 1;
  uint32_t blocks   = 1;    // output o belongs to block o % blocks; they share the stores, each reads and chooses alone
  uint32_t in_depth = 8;    // flits per input
  bool     sram     = false;
  uint32_t subs     = 1;    // queues per input and output
  uint32_t sharers  = 1;    // destinations that share the buffer behind an output; 1: nothing to share
  uint32_t room     = 0;    // places that a whole packet needs beyond its destination's own: two per flit after the head
  uint32_t places   = 0;    // per output, for what its packets cause behind it; 0: nobody counts them
  uint32_t groups   = 1;    // of neighbouring inputs, that share the places
  bool     reports  = false;    // says which flit has left the store

  // From the choice of a flit to its first cycle on the wires.
  uint32_t late() const { return sram ? 4 : 3; }
};

// Round robin (VX_noc_pick).
class PickRef {
public:
  void reset() { next_ = 0; }

  int pick(uint64_t requests) const {
    if (requests == 0)
      return -1;
    uint64_t behind = (next_ < 64) ? (requests >> next_ << next_) : 0;
    return __builtin_ctzll(behind ? behind : requests);
  }

  void used(int i) { next_ = uint32_t(i) + 1; }
  uint32_t next() const { return next_; }

private:
  uint32_t next_ = 0;
};

// The place that a packet takes behind its output.
enum Need : uint32_t { NEED_NONE = 0, NEED_ANSWER = 1, NEED_PUSH = 2 };

template <typename Data>
struct Flit {
  Data     data{};
  uint32_t dst  = 0;
  bool     head = false;
  bool     tail = false;
  uint64_t set  = 0;        // several receivers: dst + k for every bit k. 0: dst alone
  uint32_t need = NEED_NONE;    // of the head flit
};

// What a unit puts on its wires in one cycle.
template <typename Data>
struct Sent {
  struct Out {
    uint32_t   output;
    uint32_t   late;       // cycles until its first one on the wires
    Flit<Data> flit;
  };
  std::vector<Out> flits;
  struct Credit {
    uint32_t input;        // whose credit wire takes it
    uint32_t output;       // the freed place was of a flit to this output
  };
  std::vector<Credit> credits;
  struct Freed {
    uint32_t   input;
    Flit<Data> flit;       // its place is free `late` cycles from now
  };
  std::vector<Freed> freed;
  void clear() { flits.clear(); credits.clear(); freed.clear(); }
};

template <typename Data>
class UnitRef {
public:
  virtual ~UnitRef() {}
  virtual void reset() = 0;
  // Both before the tick of the cycle they count in.
  virtual void push(uint32_t in, const Flit<Data>& f) = 0;
  // `sharer`: the destination behind the output that gave the place back.
  virtual void credit(uint32_t out, uint32_t sharer = 0) = 0;
  // A place behind an output is free again. False if that group had none.
  virtual bool place(uint32_t out, uint32_t group, bool push) = 0;
  // Places behind an output that a group has.
  virtual uint32_t placed(uint32_t out, uint32_t group) const = 0;
  virtual void tick(uint64_t now, Sent<Data>& sent) = 0;
  // Nothing inside, no credit left to send, and every place behind an output is back.
  virtual bool idle() const = 0;
  // Another tick without an event would change nothing.
  virtual bool settled() const = 0;
};

// Where a packet goes from an input: the output, which of the input's queues for it,
// and which of the destinations that share the buffer behind it. All packets of a
// queue go to the same destination, if there are any that share.
struct Way {
  uint32_t output;
  uint32_t sub;
  uint32_t sharer;
  Way(uint32_t o, uint32_t q = 0, uint32_t s = 0) : output(o), sub(q), sharer(s) {}
};

template <typename Data>
class SwitchRef : public UnitRef<Data> {
public:
  using RouteOf = std::function<Way(uint32_t input, uint32_t dst)>;
  using SplitOf = std::function<uint64_t(uint32_t input, const Flit<Data>& f)>;     // a bit per output, for a flit with a set

  SwitchRef(const SwitchCfg& cfg, const LinkCfg& in, const LinkCfg& out, const RouteOf& route, const SplitOf& split = nullptr)
    : cfg_(cfg)
    , in_(in)
    , out_(out)
    , route_(route)
    , split_(split)
    , per_block_(cfg.outputs / cfg.blocks)
    , inputs_(cfg.inputs)
    , outputs_(cfg.outputs)
    , blocks_(cfg.blocks) {
    for (auto& i : inputs_) {
      i.queues.resize(cfg.outputs * cfg.subs);
      i.subs.resize(cfg.outputs);
      i.pick.resize(cfg.blocks);
    }
    this->reset();
  }

  void reset() override {
    for (auto& i : inputs_) {
      for (auto& q : i.queues) {
        q.flits.clear();
        q.packets = 0;
        q.last = q.before = 0;
      }
      for (auto& p : i.pick) p.reset();
      for (auto& p : i.subs) p = Subs();
      i.flits = 0;
      i.owed.clear();
    }
    for (auto& o : outputs_) {
      o = Output();
      o.credits = out_.credits[0];
      if (cfg_.sharers > 1) {
        o.has.assign(cfg_.sharers, 0);
        o.waits.assign(cfg_.sharers, 0);
        o.round.assign(cfg_.sharers, 0);
        o.may.assign(cfg_.sharers, ~uint64_t(0));
        o.may_next = o.may;
      }
      if (cfg_.places != 0) {
        o.has.assign(2 * cfg_.groups, 0);
        o.fits = o.fits_next = this->fits(o);
      }
    }
    for (auto& b : blocks_) b = Block();
  }

  void push(uint32_t in, const Flit<Data>& f) override {
    auto& i = inputs_[in];
    ++i.flits;
    if (f.set) {
      // only where no destinations share, so an output has one queue
      uint64_t outs = split_(in, f);
      auto left = std::make_shared<uint32_t>(__builtin_popcountll(outs));
      for (; outs != 0; outs &= outs - 1) {
        uint32_t o = __builtin_ctzll(outs);
        auto& q = i.queues[o * cfg_.subs];
        q.flits.push_back({f, left});
        q.packets += f.tail;
        this->note(in, o);
      }
      return;
    }
    Way w = route_(in, f.dst);
    auto& q = i.queues[w.output * cfg_.subs + w.sub];
    q.flits.push_back({f, nullptr});
    q.packets += f.tail;
    q.sharer = w.sharer;
    if (!this->gated())
      this->note(in, w.output);
    else if (this->shares() && f.tail)
      outputs_[w.output].waits[w.sharer] |= uint64_t(1) << in;
  }

  void credit(uint32_t out, uint32_t sharer = 0) override {
    auto& o = outputs_[out];
    ++o.credits;
    if (this->shares())
      --o.has[sharer];
  }

  bool place(uint32_t out, uint32_t group, bool push) override {
    auto& has = outputs_[out].has;
    if (group >= cfg_.groups || has[group] == 0 || (push && has[cfg_.groups + group] == 0))
      return false;
    --has[group];
    has[cfg_.groups + group] -= push;
    return true;
  }

  uint32_t placed(uint32_t out, uint32_t group) const override {
    return cfg_.places ? outputs_[out].has[group] : 0;
  }

  void tick(uint64_t now, Sent<Data>& sent) override {
    granted_.clear();
    if (this->gated())
      this->share(now);
    for (uint32_t b = 0; b < cfg_.blocks; ++b)
      this->choose(b, now);

    for (uint32_t i = 0; i < cfg_.inputs; ++i) {
      auto& in = inputs_[i];
      if (!in.owed.empty() && now % in_.clk_div == 0) {
        sent.credits.push_back({i, in.owed.front()});
        in.owed.pop_front();
      }
    }

    for (auto& p : granted_) {
      auto& in  = inputs_[p.first];
      auto& out = outputs_[p.second];
      auto& subs = in.subs[p.second];
      auto& q   = in.queues[p.second * cfg_.subs + subs.sub];
      auto f = q.flits.front().flit;
      auto left = q.flits.front().left;
      q.flits.pop_front();
      q.packets -= f.tail;
      if (!left || --*left == 0) {
        --in.flits;
        in.owed.push_back(p.second);
        if (cfg_.reports)
          sent.freed.push_back({p.first, f});
      }
      if (this->gated()) {
        if (this->shares()) {
          ++out.has[q.sharer];
          // The waiting inputs are those before this grant, which takes from no other.
          uint64_t others = ~(uint64_t(1) << p.first);
          auto& round = out.round[q.sharer];
          auto& waits = out.waits[q.sharer];
          round &= others;
          if (round == 0)
            round = waits & others;
          if (q.packets == 0)
            waits &= others;
        }
        if (cfg_.places != 0 && f.need != NEED_NONE) {
          ++out.has[this->group(p.first)];
          out.has[cfg_.groups + this->group(p.first)] += (f.need == NEED_PUSH);
        }
        q.before = q.last;
        q.last = now + 1;
        subs.open = !f.tail;
        if (f.tail)
          subs.pick.used(subs.sub);
      } else {
        this->note(p.first, p.second);
      }
      out.owner = f.tail ? -1 : int(p.first);
      out.start = this->start(out, now);
      out.sent  = true;
      --out.credits;
      sent.flits.push_back({p.second, uint32_t(out.start - now), std::move(f)});
    }
  }

  bool idle() const override {
    if (cfg_.places != 0) {
      for (auto& o : outputs_) {
        for (auto h : o.has) {
          if (h != 0)
            return false;
        }
      }
    }
    return this->empty();
  }

  bool settled() const override {
    if (!this->empty())
      return false;
    for (auto& o : outputs_) {
      if (cfg_.places != 0 && (o.fits != o.fits_next || o.fits != this->fits(o)))
        return false;
      if (!this->shares())
        continue;
      for (uint32_t s = 0; s < cfg_.sharers; ++s) {
        if (o.may[s] != o.may_next[s] || o.may[s] != this->may(o, s))
          return false;
      }
    }
    return true;
  }

private:
  struct Stored {
    Flit<Data> flit;
    std::shared_ptr<uint32_t> left;     // copies still in the store, if there are several
  };
  struct Queue {
    std::deque<Stored> flits;
    uint32_t packets = 0;     // whole ones
    uint32_t sharer  = 0;
    uint64_t last = 0, before = 0;      // the cycles after its last two grants
  };
  // Which of an input's queues for an output is next.
  struct Subs {
    PickRef  pick;
    uint32_t sub  = 0;
    bool     open = false;    // the packet from `sub` goes on
  };
  struct Input {
    std::vector<Queue> queues;    // per output and sub
    std::vector<Subs>  subs;      // per output
    std::vector<PickRef> pick;    // per block
    uint32_t flits = 0;
    std::deque<uint32_t> owed;    // places given up, by output
  };
  struct Output {
    PickRef  pick;
    uint64_t ready   = 0;     // inputs with a whole packet, or the rest of one, for this output
    uint32_t credits = 0;
    bool     sent    = false;
    uint64_t start   = 0;     // first cycle on the wires of the flit given out last
    int      owner   = -1;    // of the open packet
    uint64_t passed  = 0;     // inputs passed over since they were served last
    int      held    = -1;    // input this output takes next
    int      due     = -1;    // the same, once the choice made ahead knows it
    std::vector<uint32_t> has;    // places of the far buffer, per sharer; or the counted ones, per group, all and then pushes
    // per sharer, a set of inputs
    std::vector<uint64_t> waits;      // have a whole packet for it
    std::vector<uint64_t> round;      // the ones whose turn it is, if any
    std::vector<uint64_t> may;        // may start a packet for it
    std::vector<uint64_t> may_next;
    uint64_t fits      = 0;       // groups that may take a counted place, for an answer and then for a push
    uint64_t fits_next = 0;
  };
  struct Block {
    uint64_t busy = 0;        // inputs, foreseen in the last cycle
    int      lane = -1;       // output whose turn it is to hold
    PickRef  pick;
  };

  // On a link that needs several cycles per flit, one flit may wait in front of
  // it while the one before is on the wires.
  bool open(uint64_t start, uint64_t now) const { return now + cfg_.late() >= start; }

  uint64_t start(const Output& o, uint64_t now) const {
    uint64_t at = now + cfg_.late();
    if (o.sent)
      at = std::max(at, o.start + out_.flit_cycles());
    return (at + out_.clk_div - 1) / out_.clk_div * out_.clk_div;
  }

  void choose(uint32_t b, uint64_t now) {
    auto outs = [&](uint32_t l) -> Output& { return outputs_[l * cfg_.blocks + b]; };
    auto& blk = blocks_[b];
    offers_.assign(cfg_.inputs, 0);
    opened_.assign(cfg_.inputs, 0);
    kept_.assign(cfg_.inputs, 0);
    idle_.clear();
    uint64_t busy = 0;    // next cycle: inputs whose packet goes on, or for which an output holds
    for (uint32_t l = 0; l < per_block_; ++l) {
      auto& o = outs(l);
      if (o.credits == 0)
        continue;
      if (o.held >= 0)
        busy |= uint64_t(1) << o.held;
      if (!this->open(o.start, now)) {
        if (o.owner >= 0 && this->open(o.start, now + 1))
          busy |= uint64_t(1) << o.owner;
        continue;
      }
      int i = (o.owner < 0 && o.due >= 0) ? o.due
            : o.pick.pick(o.ready & ((o.owner >= 0) ? (uint64_t(1) << o.owner) : ~blk.busy));
      if (i < 0) {
        if (o.ready != 0)
          idle_.push_back(l);
        continue;
      }
      uint64_t bit = uint64_t(1) << l;
      offers_[i] |= bit;
      opened_[i] |= (o.owner >= 0) ? bit : 0;
      kept_[i]   |= (o.held == i) ? bit : 0;
      if (!this->front(i, l * cfg_.blocks + b).tail && this->open(this->start(o, now), now + 1))
        busy |= uint64_t(1) << i;
    }
    blk.busy = busy;
    auto next = this->next_hold(b);
    for (uint32_t i = 0; i < cfg_.inputs; ++i) {
      auto& pick = inputs_[i].pick[b];
      int l = pick.pick(opened_[i] ? opened_[i] : kept_[i] ? kept_[i] : offers_[i]);
      if (l < 0)
        continue;
      pick.used(l);
      auto& o = outs(l);
      if (o.owner < 0) {
        for (uint32_t k = o.pick.next() % cfg_.inputs; k != i; k = (k + 1) % cfg_.inputs)
          o.passed |= o.ready & (uint64_t(1) << k);
        o.passed &= ~(uint64_t(1) << i);
        if (o.held == int(i))
          o.held = -1;
        if (next.first == l && next.second == int(i))
          next.second = -1;
      }
      o.pick.used(i);
      granted_.push_back({i, uint32_t(l) * cfg_.blocks + b});
    }
    for (auto l : idle_)
      outs(l).passed |= outs(l).ready;
    for (uint32_t l = 0; l < per_block_; ++l)
      outs(l).due = outs(l).held;
    if (next.first >= 0)
      outs(next.first).held = next.second;
  }

  // The output that may hold from now on, and for which input; {-1, -1} while
  // the turn is another's. On the state before this cycle's grants.
  std::pair<int, int> next_hold(uint32_t b) {
    auto& h = blocks_[b];
    auto outs = [&](uint32_t l) -> const Output& { return outputs_[l * cfg_.blocks + b]; };
    if (h.lane >= 0) {
      auto& o = outs(h.lane);
      if (o.credits != 0 && (o.held >= 0 || o.owner >= 0))
        return {-1, -1};
    }
    uint64_t asks = 0;
    for (uint32_t l = 0; l < per_block_; ++l) {
      if (outs(l).held < 0 && (outs(l).ready & outs(l).passed) != 0)
        asks |= uint64_t(1) << l;
    }
    h.lane = h.pick.pick(asks);
    if (h.lane < 0)
      return {-1, -1};
    h.pick.used(h.lane);
    auto& o = outs(h.lane);
    return {h.lane, o.pick.pick(o.ready & o.passed)};
  }

  bool shares() const { return cfg_.sharers > 1; }
  bool gated() const { return this->shares() || cfg_.places != 0; }     // a packet that is here whole may have to wait
  uint32_t group(uint32_t in) const { return in / (cfg_.inputs / cfg_.groups); }

  bool empty() const {
    for (auto& i : inputs_) {
      if (i.flits != 0 || !i.owed.empty())
        return false;
    }
    return true;
  }

  bool may_go(const Output& o, uint32_t in, const Queue& q, uint64_t now) const {
    if (this->shares())
      return o.may[q.sharer] >> in & 1;
    bool unread = now > 1 && q.last == now && q.before == now - 1;
    uint32_t need = unread ? uint32_t(NEED_PUSH) : q.flits.front().flit.need;
    return need == NEED_NONE || (o.fits >> (this->group(in) + (need == NEED_PUSH) * cfg_.groups) & 1);
  }

  uint64_t may(const Output& o, uint32_t s) const {
    if (o.has[s] + cfg_.room >= o.credits)
      return 0;
    return o.round[s] ? o.round[s] : ~uint64_t(0);
  }

  uint64_t fits(const Output& o) const {
    uint32_t free = cfg_.places;
    for (uint32_t g = 0; g < cfg_.groups; ++g)
      free -= o.has[g];
    uint64_t f = 0;
    for (uint32_t g = 0; g < cfg_.groups; ++g) {
      bool any = o.has[g] + 2 < free;
      bool push = any && 2 * o.has[cfg_.groups + g] < free;
      f |= uint64_t(any) << g | uint64_t(push) << (cfg_.groups + g);
    }
    return f;
  }

  // Which queue each input would serve for each output, if any. An output that
  // holds for an input which now has none lets go of it.
  void share(uint64_t now) {
    for (uint32_t n = 0; n < cfg_.outputs; ++n) {
      auto& o = outputs_[n];
      o.ready = 0;
      for (uint32_t i = 0; i < cfg_.inputs; ++i) {
        if (inputs_[i].flits == 0)
          continue;
        auto& subs = inputs_[i].subs[n];
        if (!subs.open) {
          uint64_t may = 0;
          for (uint32_t s = 0; s < cfg_.subs; ++s) {
            auto& q = inputs_[i].queues[n * cfg_.subs + s];
            may |= uint64_t(q.packets != 0 && this->may_go(o, i, q, now)) << s;
          }
          int s = subs.pick.pick(may);
          if (s < 0)
            continue;
          subs.sub = s;
        }
        o.ready |= uint64_t(1) << i;
      }
      if (o.held >= 0 && !(o.ready >> o.held & 1))
        o.held = o.due = -1;
      if (cfg_.places != 0) {
        o.fits = o.fits_next;
        o.fits_next = this->fits(o);
      }
      if (!this->shares())
        continue;
      o.may.swap(o.may_next);
      for (uint32_t s = 0; s < cfg_.sharers; ++s)
        o.may_next[s] = this->may(o, s);
    }
  }

  void note(uint32_t in, uint32_t out) {
    auto& o = outputs_[out];
    uint64_t bit = uint64_t(1) << in;
    o.ready = inputs_[in].queues[out].packets ? (o.ready | bit) : (o.ready & ~bit);
  }

  const Flit<Data>& front(uint32_t in, uint32_t out) const {
    auto& i = inputs_[in];
    return i.queues[out * cfg_.subs + i.subs[out].sub].flits.front().flit;
  }

  SwitchCfg cfg_;
  LinkCfg   in_, out_;
  RouteOf   route_;
  SplitOf   split_;
  uint32_t  per_block_;
  std::vector<Input>  inputs_;
  std::vector<Output> outputs_;
  std::vector<Block>  blocks_;
  std::vector<std::pair<uint32_t, uint32_t>> granted_;
  std::vector<uint64_t> offers_;    // per input, the outputs that chose it
  std::vector<uint64_t> opened_;    // of these, the outputs with its open packet
  std::vector<uint64_t> kept_;      // and the outputs that hold for it
  std::vector<uint32_t> idle_;      // outputs that found all their inputs busy
};

// One row of switches: `units` of them, `ends` nodes each on their outer side.
struct RowCfg {
  uint32_t units  = 1;
  uint32_t ends   = 1;
  uint32_t blocks = 1;
  uint32_t depth  = 8;
  bool     sram   = false;
};

// One direction. Every switch of the first row has `lanes` links to every switch
// of the second. A packet's lane follows from its source and its destination, so a
// pair keeps its order, while the packets of one source, and those to one
// destination, spread over the lanes, and all lanes carry equally many pairs.
struct NetCfg {
  RowCfg   row[2];
  uint32_t lanes    = 1;
  uint32_t max_len  = 1;
  std::array<uint32_t, 3> stages{{0, 0, 0}};
  uint32_t ser = 1, clk_div = 1, clk_mul = 1;     // of the lanes between the rows
  bool     ends_too = true;                       // and of the links at both ends
  bool     share    = false;                      // the ends of a second switch share the places behind a lane
  uint32_t places   = 0;                          // behind each destination, counted per switch of the first row
  bool     reports  = false;                      // the first row says which flits have left its stores

  uint32_t srcs() const { return row[0].units * row[0].ends; }
  uint32_t dsts() const { return row[1].units * row[1].ends; }

  SwitchCfg unit(uint32_t r) const {
    SwitchCfg c;
    c.inputs   = r ? row[0].units * lanes : row[0].ends;
    c.outputs  = r ? row[1].ends : row[1].units * lanes;
    c.blocks   = row[r].blocks;
    c.in_depth = row[r].depth;
    c.sram     = row[r].sram;
    if (r == 0 && share) {
      c.sharers = row[1].ends;
      c.subs    = std::max(1u, row[1].ends / lanes);
      c.room    = 2 * (max_len - 1);
    }
    if (r == 1 && places != 0) {
      c.places = places;
      c.groups = row[0].units;
    }
    c.reports = (r == 0) && reports;
    return c;
  }

  // Links before, between and behind the rows: their number, and one of them.
  uint32_t links(uint32_t hop) const {
    return hop == 0 ? this->srcs() : hop == 1 ? row[0].units * row[1].units * lanes : this->dsts();
  }
  uint32_t late(uint32_t hop) const { return hop ? this->unit(hop - 1).late() : 0; }

  LinkCfg link(uint32_t hop) const {
    LinkCfg c;
    if (hop == 1 || ends_too) {
      c.ser = ser;
      c.clk_div = clk_div;
      c.clk_mul = clk_mul;
    }
    c.stages = stages[hop];
    c.max_len[0] = max_len;
    c.credits[0] = (hop < 2) ? row[hop].depth : link_ref::pow2_up(this->loop(hop) + max_len - 1);
    return c;
  }

  // Credits that keep the link busy: from a flit's choice to the next one its
  // place allows. A switch gives a place back one cycle later than a receiver.
  uint32_t loop(uint32_t hop) const {
    LinkCfg c;
    if (hop == 1 || ends_too) {
      c.ser = ser;
      c.clk_div = clk_div;
      c.clk_mul = clk_mul;
    }
    c.stages = stages[hop];
    uint32_t t = c.flit_cycles();
    return (c.round_trip() + this->late(hop) + (hop < 2) + t - 1) / t;
  }

  // Lane of a packet from input i of a switch of the first row to end d of one of
  // the second.
  uint32_t lane(uint32_t i, uint32_t d) const {
    return (i * std::max(1u, lanes / row[0].ends) + d) % lanes;
  }

  // Link of hop 1 at output o of switch u of the first row, and back.
  uint32_t wire_at(uint32_t u, uint32_t o) const { return u * row[1].units * lanes + o; }
  std::pair<uint32_t, uint32_t> far_end(uint32_t wire) const {
    uint32_t k = wire % lanes, second = wire / lanes % row[1].units, first = wire / lanes / row[1].units;
    return {second, first * lanes + k};
  }
  uint32_t near_end(uint32_t u, uint32_t i) const { return this->wire_at(i / lanes, u * lanes + i % lanes); }

  // nullptr, or why no such network can be built.
  const char* refused() const {
    for (uint32_t r = 0; r < 2; ++r) {
      auto c = this->unit(r);
      if (c.inputs > 64 || c.outputs > 64)
        return "a switch has at most 64 inputs and 64 outputs";
      if (c.sharers > 64 || (c.sharers > 1 && c.sharers % lanes != 0 && lanes % c.sharers != 0))
        return "the ends that share a lane are at most 64 and spread evenly over the lanes";
      if (c.sharers > 1 && row[1].depth <= c.room)
        return "a packet must fit into its destination's share of an empty store";
      if (c.places != 0 && (c.places < 4 || c.groups > 32))
        return "a group of 32 at most needs three free places to take one";
      if (c.blocks == 0 || c.outputs % c.blocks != 0)
        return "the blocks of a switch share its outputs evenly";
    }
    for (uint32_t h = 0; h < 3; ++h) {
      auto l = this->link(h);
      if (l.refused())
        return l.refused();
      if (l.credits[0] < this->loop(h) + max_len - 1)
        return "a switch input is too short for the link in front of it";
    }
    return nullptr;
  }
};

// Switch `unit` of a row. A flit with several receivers names the first end of a
// switch of the second row and those behind it: the first row sends it once to each
// switch that has some of them, on the lane of that switch's first end.
template <typename Data>
std::unique_ptr<UnitRef<Data>> make_unit(const NetCfg& cfg, uint32_t row, uint32_t unit) {
  const uint32_t ends = cfg.row[1].ends, lanes = cfg.lanes;
  typename SwitchRef<Data>::RouteOf route;
  auto ends_of = [=](const Flit<Data>& f, uint32_t c) {
    return c * ends < 64 ? f.set >> (c * ends) & (~uint64_t(0) >> (64 - ends)) : 0;
  };
  auto split = [=](uint32_t input, const Flit<Data>& f) {
    const uint32_t first = f.dst / ends;
    if (row != 0)
      return unit >= first ? ends_of(f, unit - first) : 0;
    uint64_t outs = 0;
    for (uint32_t c = 0; c * ends < 64; ++c) {
      if (ends_of(f, c) != 0)
        outs |= uint64_t(1) << ((first + c) * lanes + cfg.lane(input, 0));
    }
    return outs;
  };
  if (row == 0)
    route = [=](uint32_t input, uint32_t dst) {
      uint32_t d = dst % ends;
      return Way(dst / ends * lanes + cfg.lane(input, d), cfg.share ? d / lanes : 0, d);
    };
  else
    route = [=](uint32_t, uint32_t dst) { return Way(dst % ends); };
  return std::unique_ptr<UnitRef<Data>>(new SwitchRef<Data>(cfg.unit(row), cfg.link(row), cfg.link(row + 1), route, split));
}

template <typename Data>
class NetRef {
public:
  using F = Flit<Data>;

  struct In {
    std::vector<uint8_t> valid;   // per source; held until taken
    std::vector<F> flit;
    std::vector<uint8_t> out_ready;
  };

  struct Out {
    std::vector<uint8_t> in_ready;
    std::vector<uint8_t> valid;
    std::vector<F> flit;
  };

  explicit NetRef(const NetCfg& cfg) : cfg_(cfg) {
    for (uint32_t h = 0; h < 3; ++h) {
      wires_[h].link = cfg.link(h);
      flits_[h].assign(cfg.links(h), 0);
    }
    for (uint32_t r = 0; r < 2; ++r) {
      for (uint32_t u = 0; u < cfg.row[r].units; ++u) units_[r].push_back(make_unit<Data>(cfg, r, u));
    }
    for (uint32_t i = 0; i < cfg.srcs(); ++i) tx_.emplace_back(wires_[0].link);
    for (uint32_t i = 0; i < cfg.dsts(); ++i) rx_.emplace_back(wires_[2].link);
    buf_.resize(cfg.dsts());
    out_.in_ready.resize(cfg.srcs());
    out_.valid.resize(cfg.dsts());
    out_.flit.resize(cfg.dsts());
  }

  const Out& tick(const In& in) {
    const uint32_t ins = cfg_.row[0].ends, outs = cfg_.unit(0).outputs, ends = cfg_.row[1].ends;
    for (uint32_t h = 0; h < 3; ++h) {
      auto& w = wires_[h];
      while (!w.credits.empty() && w.credits.front().due == now_) {
        uint32_t i = w.credits.front().lane;
        if (h == 0)
          tx_[i].credit(0);
        else if (h == 1)
          units_[0][i / outs]->credit(i % outs, w.credits.front().from);
        else
          units_[1][i / ends]->credit(i % ends);
        w.credits.pop_front();
      }
      while (!w.flits.empty() && w.flits.top().due == now_) {
        auto f = w.flits.top();
        if (h == 0) {
          units_[0][f.lane / ins]->push(f.lane % ins, f.flit);
        } else if (h == 1) {
          auto at = cfg_.far_end(f.lane);
          units_[1][at.first]->push(at.second, f.flit);
        } else {
          rx_[f.lane].push(0, f.flit.tail);
          buf_[f.lane].push_back(f.flit);
        }
        w.flits.pop();
      }
    }

    for (uint32_t i = 0; i < tx_.size(); ++i) {
      auto r = tx_[i].tick(now_, in.valid[i]);
      if (r.start >= 0)
        this->send(0, i, 0, in.flit[i]);
      out_.in_ready[i] = (r.done >= 0);
    }
    for (uint32_t r = 0; r < 2; ++r) {
      for (uint32_t u = 0; u < units_[r].size(); ++u) {
        sent_.clear();
        units_[r][u]->tick(now_, sent_);
        for (auto& f : sent_.flits)
          this->send(r + 1, r ? u * ends + f.output : cfg_.wire_at(u, f.output), f.late, f.flit);
        for (auto& f : sent_.freed)
          freed_.push_back({now_ + cfg_.late(1), u * ins + f.input, f.flit});
        for (auto& c : sent_.credits)
          this->give(r, r ? cfg_.near_end(u, c.input) : u * ins + c.input, c.output);
      }
    }
    for (uint32_t i = 0; i < rx_.size(); ++i) {
      out_.valid[i] = rx_[i].valid(0);
      if (out_.valid[i]) {
        out_.flit[i] = buf_[i].front();
        if (in.out_ready[i]) {
          rx_[i].pop(0);
          buf_[i].pop_front();
        }
      }
      if (rx_[i].credit(now_, 0))
        this->give(2, i);
    }
    ++now_;
    return out_;
  }

  // The flits whose place in the first row's stores is free from the next tick on,
  // as (source, flit). To be asked before each tick.
  template <typename Fn>
  void freed(const Fn& fn) {
    for (; !freed_.empty() && freed_.front().due == now_; freed_.pop_front())
      fn(freed_.front().lane, freed_.front().flit);
  }

  // A place behind a destination is free again, before the tick that counts it.
  bool place(uint32_t dst, uint32_t group, bool push) {
    return units_[1][dst / cfg_.row[1].ends]->place(dst % cfg_.row[1].ends, group, push);
  }

  uint32_t placed(uint32_t dst, uint32_t group) const {
    return units_[1][dst / cfg_.row[1].ends]->placed(dst % cfg_.row[1].ends, group);
  }

  uint64_t now() const { return now_; }

  // Flits sent on a link before (0), between (1) and behind (2) the rows.
  uint64_t flits(uint32_t hop, uint32_t link) const { return flits_[hop][link]; }

private:
  struct OnWire {
    uint64_t due;
    uint32_t lane;
    F        flit;
    bool operator<(const OnWire& o) const { return due > o.due; }
  };
  struct Wires {
    LinkCfg  link;
    std::priority_queue<OnWire> flits;
    struct Credit {
      uint64_t due;
      uint32_t lane, from;    // `from`: the output at the far end whose flit left
    };
    std::deque<Credit> credits;
  };

  // Flits of one hop may start up to a flit's length apart from their order here.
  void send(uint32_t h, uint32_t lane, uint32_t late, const F& f) {
    auto& w = wires_[h];
    w.flits.push({now_ + late + w.link.flit_cycles() + w.link.wire_cycles(), lane, f});
    ++flits_[h][lane];
  }

  void give(uint32_t h, uint32_t lane, uint32_t from = 0) {
    auto& w = wires_[h];
    w.credits.push_back({now_ + w.link.clk_div + w.link.wire_cycles(), lane, from});
  }

  NetCfg cfg_;
  uint64_t now_ = 0;
  std::array<Wires, 3> wires_;
  std::deque<OnWire> freed_;
  std::array<std::vector<std::unique_ptr<UnitRef<Data>>>, 2> units_;
  std::vector<link_ref::TxRef> tx_;
  std::vector<link_ref::RxRef> rx_;
  std::vector<std::deque<F>> buf_;
  std::array<std::vector<uint64_t>, 3> flits_;
  Out out_;
  Sent<Data> sent_;
};

} // namespace xbar_ref
