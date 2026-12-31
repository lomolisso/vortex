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

// Drives all L2 slices of a GPU with the links between its partitions: each
// slice at its crossbar's ports, as the SMs of its partition would, and at its
// memory. One ledger knows all requests, so an access that crosses to another
// partition is checked like one that does not.

#include <mem/l2_slice.h>
#include <mem/part_link.h>

#include <l2_cases.h>

#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>

namespace part_bench {

using namespace l2_bench;
using vortex::L2Config;
using vortex::L2Slice;
using vortex::PartLinkConfig;
using vortex::PartFlow;
using vortex::PartLinkPerf;
using vortex::PartPort;
using vortex::PartTopology;

// What one slice has behind it: its share of In, before the slices are
// evaluated, and what it finds in Out.
class Memory {
public:
  virtual ~Memory() {}
  virtual bool idle() const = 0;
  virtual void offer(In& in) = 0;
  virtual void watch(const In& in, const Out& out, Counts& count) = 0;
};

// At the slice's own port, in its packets.
class PacketMemory : public Memory {
public:
  PacketMemory(Ledger& l, Rng& rng, const Env& env, const Node& self, uint32_t bytes) : port_(l, rng, env, self, bytes) {}

  bool idle() const override { return port_.idle(); }
  void offer(In& in) override { port_.offer(in); }
  void watch(const In& in, const Out& out, Counts& count) override { port_.watch(in, out, count); }

private:
  MemoryPort port_;
};

// Slices are numbered partition by partition. Of In and Out a bench drives and
// reads the crossbar's side and the memory's; the rest is what the links did.
class System {
public:
  virtual ~System() {}

  virtual Shape    shape() const = 0;
  virtual L2Config slice() const = 0;
  virtual PartLinkConfig links() const = 0;

  virtual void eval(std::vector<In>& in, std::vector<Out>& out) = 0;
  virtual void tick() = 0;
  virtual void reset() = 0;

  virtual std::unique_ptr<Memory> memory(uint32_t i, Ledger& l, Rng& rng, const Env& env) {
    return std::make_unique<PacketMemory>(l, rng, env, this->node(i), this->slice().mem_bytes);
  }

  virtual Perf perf(uint32_t i) const = 0;
  virtual PartLinkPerf perf(uint32_t i, uint32_t link) const = 0;
  virtual PartFlow flow(uint32_t i, uint32_t requester, uint32_t home) const = 0;

  // Lines of other partitions that arrived since the last call. Only SimX
  // reports them.
  virtual bool reports() const { return true; }
  virtual std::vector<PartPort::Foreign> foreign() = 0;

  PartTopology topology() const { return {this->shape().parts}; }
  uint32_t slices() const { return this->shape().parts * this->shape().part_slices; }
  Node node(uint32_t i) const { return {i / this->shape().part_slices, SLICE, i % this->shape().part_slices}; }
  uint32_t at(uint32_t part, uint32_t index) const { return part * this->shape().part_slices + index; }
};

class SimxSystem : public System {
public:
  SimxSystem(const Shape& shape, const L2Config& slice, const PartLinkConfig& links)
    : shape_(shape), config_(slice), link_config_(links) {
    this->reset();
  }

  Shape    shape() const override { return shape_; }
  L2Config slice() const override { return config_; }
  PartLinkConfig links() const override { return link_config_; }

  void eval(std::vector<In>& in, std::vector<Out>& out) override {
    for (uint32_t i = 0; i < slices_.size(); ++i) {
      ports_[i].show(in[i]);
      ports_[i].offer(slices_[i].eval(in[i]), in[i]);
      out[i] = slices_[i].eval(in[i]);
      ports_[i].taken(out[i]);
    }
  }

  void tick() override {
    for (uint32_t i = 0; i < slices_.size(); ++i) {
      slices_[i].tick();
      ports_[i].tick([&](uint32_t link, const PartPort::Beat& beat, uint32_t cycles) {
        Node n = this->node(i);
        auto far = this->topology().far(n.part, link);
        wires_.emplace(now_ + cycles, Wire{this->at(far.part, n.index), far.link, beat});
      });
    }
    ++now_;
    for (auto w = wires_.begin(); w != wires_.end() && w->first <= now_; w = wires_.erase(w))
      ports_[w->second.to].arrive(w->second.link, w->second.beat);
  }

  void reset() override {
    slices_.clear();
    ports_.clear();
    wires_.clear();
    foreign_.clear();
    for (uint32_t i = 0; i < this->slices(); ++i) {
      Node n = this->node(i);
      slices_.emplace_back(config_, shape_, n);
      ports_.emplace_back(link_config_, shape_, n.part, n.index);
      ports_.back().on_foreign = [this](const PartPort::Foreign& f) { foreign_.push_back(f); };
    }
  }

  Perf perf(uint32_t i) const override { return slices_[i].perf(); }
  PartLinkPerf perf(uint32_t i, uint32_t link) const override { return ports_[i].perf(link); }
  PartFlow flow(uint32_t i, uint32_t requester, uint32_t home) const override { return ports_[i].flow(requester, home); }

  std::vector<PartPort::Foreign> foreign() override { return std::exchange(foreign_, {}); }

private:
  Shape    shape_;
  L2Config config_;
  PartLinkConfig link_config_;
  struct Wire { uint32_t to, link; PartPort::Beat beat; };
  uint64_t now_ = 0;
  std::vector<L2Slice>  slices_;
  std::vector<PartPort> ports_;
  std::multimap<uint64_t, Wire> wires_;   // by the cycle of arrival
  std::vector<PartPort::Foreign> foreign_;
};

// Home of a set of lines, for the generators that ask a slice about itself.
class Place : public Slice {
public:
  Place(const System& s, uint32_t i) : shape_(s.shape()), config_(s.slice()), self_(s.node(i)) {}

  Shape    shape() const override { return shape_; }
  Node     self() const override { return self_; }
  uint32_t mem_bytes() const override { return config_.mem_bytes; }
  uint32_t fetch_bytes() const override { return config_.fetch_bytes; }
  uint32_t sets() const override { return config_.lanes * config_.sets; }
  uint32_t ways() const override { return config_.ways; }
  uint32_t set_of(uint64_t line) const override {
    return config_.index_of(line, this->slices());
  }
  Out  eval(const In&) override { std::abort(); }
  void tick() override { std::abort(); }
  void reset() override { std::abort(); }
  Perf perf() const override { return Perf(shape_.parts); }

private:
  Shape    shape_;
  L2Config config_;
  Node     self_;
};

///////////////////////////////////////////////////////////////////////////////

// Requests of the SMs of partition i / part_slices that enter slice i. A
// packet needs what l2_bench::Gen says.
class SystemGen {
public:
  virtual ~SystemGen() {}
  virtual bool next(uint32_t i, Packet& p) = 0;
  virtual bool finished() const = 0;
  virtual void reply(const Packet&, const Line&, uint64_t /* cycles since its first flit */) {}
};

class PartBench {
public:
  Report& rep;
  Rng     rng;
  Env     env;
  uint64_t cycles = 0;
  // Per slice. Flits and replies are counted where SMs send and get them, side
  // LINK for lines of other partitions; sectors at their home.
  std::vector<Counts> count;
  uint32_t deaf = ~0u;               // the SMs of this partition take no reply
  uint32_t silent = ~0u;             // the memory of this partition takes and answers nothing
  // Packets and data bytes given to the slices, by partition of requester and
  // home; replies by partition of their receiver, which a push may choose.
  struct Given { uint64_t packets = 0, bytes = 0, replies = 0, reply_bytes = 0; };
  std::vector<Given> given;
  std::vector<uint64_t> asked;       // request flits, by slice they entered and partition of the home
  Ledger  ledger;

  PartBench(System& system, Report& r, uint64_t seed)
    : rep(r), rng(seed), count(system.slices()), given(system.shape().parts * system.shape().parts), asked(system.slices() * system.shape().parts), ledger(r, system.shape()), system_(system), errors_(r.errors)
    , feed_(system.slices()), held_(system.slices()), in_(system.slices()), out_(system.slices()) {
    for (uint32_t i = 0; i < system.slices(); ++i)
      memory_.push_back(system.memory(i, ledger, rng, env));
    system_.reset();
    system_.foreign();
  }

  bool idle() const {
    return ledger.live.empty() && std::all_of(feed_.begin(), feed_.end(), [](const Feed& f) { return !f.cur; })
        && std::all_of(memory_.begin(), memory_.end(), [](const auto& m) { return m->idle(); });
  }

  // As l2_bench::Bench::run.
  bool run(SystemGen& gen, uint64_t length = 0) {
    uint64_t end = length ? cycles + length : UINT64_MAX;
    while (cycles < end) {
      if (length == 0 && gen.finished() && this->idle()) {
        rep.check(foreign_.empty(), std::to_string(foreign_.size()) + " foreign lines were reported and never came");
        return true;
      }
      this->cycle(gen);
      if (cycles - ledger.moved > 20000) {
        rep.check(false, "stuck, " + std::to_string(ledger.live.size()) + " requests open");
        ledger.show_open();
        return false;
      }
      if (rep.errors > errors_ + 20)
        return false;
    }
    return true;
  }

  // At rest: what crossed is what the SMs asked of other partitions, no more
  // and no less, whichever way the links took it.
  void check_counters() {
    uint32_t parts = system_.shape().parts, links = system_.topology().links();
    std::vector<Given> sum(parts * parts);
    PartLinkPerf all;
    for (uint32_t i = 0; i < system_.slices(); ++i) {
      for (uint32_t k = 0; k < links; ++k) {
        auto p = system_.perf(i, k);
        all.req.bytes += p.req.bytes;
        all.rsp.bytes += p.rsp.bytes;
      }
      for (uint32_t r = 0; r < parts; ++r) {
        for (uint32_t h = 0; h < parts; ++h) {
          auto f = system_.flow(i, r, h);
          auto& s = sum[r * parts + h];
          s.packets += f.requests;
          s.bytes += f.request_bytes;
          s.replies += f.replies;
          s.reply_bytes += f.reply_bytes;
        }
      }
    }
    Given want_all;
    for (uint32_t r = 0; r < parts; ++r) {
      for (uint32_t h = 0; h < parts; ++h) {
        Given want = (r == h) ? Given{} : given[r * parts + h];
        const auto& got = sum[r * parts + h];
        std::string name = "partition " + std::to_string(r) + " to " + std::to_string(h) + ": ";
        rep.check(got.packets == want.packets, name + std::to_string(got.packets) + " packets on the links, " + std::to_string(want.packets) + " given");
        rep.check(got.bytes == want.bytes, name + std::to_string(got.bytes) + " bytes of requests on the links, " + std::to_string(want.bytes) + " given");
        rep.check(got.replies == want.replies && got.reply_bytes == want.reply_bytes, name + std::to_string(got.replies) + " replies on the links with "
                    + std::to_string(got.reply_bytes) + " bytes, " + std::to_string(want.replies) + " with " + std::to_string(want.reply_bytes) + " came");
        want_all.bytes += want.bytes;
        want_all.reply_bytes += want.reply_bytes;
      }
    }
    rep.check(all.req.bytes == want_all.bytes && all.rsp.bytes == want_all.reply_bytes, "the links' bytes are not those of the traffic");
  }

private:
  using Line_ = std::tuple<uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint32_t>;   // slice, partitions of requester and home, line, sectors, operation

  void cycle(SystemGen& gen) {
    for (uint32_t i = 0; i < feed_.size(); ++i) {
      auto& in = in_[i] = In{};
      auto& f = feed_[i];
      if (!f.cur) {
        Packet p;
        if (!chance(rng, env.idle) && gen.next(i, p)) {
          p.side = system_.node(i).part;
          f.cur = ledger.complete(p, system_.node(i));
        }
      }
      f.offer(rng, env.idle, in.req_valid[XBAR], in.req[XBAR]);
      in.rsp_ready[XBAR] = !chance(rng, env.rsp_stall[XBAR]) && system_.node(i).part != deaf;
      memory_[i]->offer(in);
      if (system_.node(i).part == silent)
        in.mem_req_ready = in.mem_rsp_valid = false;
    }
    system_.eval(in_, out_);
    for (uint32_t i = 0; i < feed_.size(); ++i)
      this->watch_request(i);
    for (auto& f : system_.foreign())
      foreign_.insert({system_.at(f.part, f.slice), f.requester, f.home, f.line, f.smask, f.op});
    for (uint32_t i = 0; i < feed_.size(); ++i) {
      Node n = system_.node(i);
      for (auto& c : out_[i].commit) {
        if (c.valid)
          ledger.commit(c, {n.part, n.index}, count[i]);
      }
      this->watch_reply(gen, i);
      memory_[i]->watch(in_[i], out_[i], count[i]);
      ++count[i].cycles;
    }
    system_.tick();
    ledger.now = ++cycles;
  }

  Given& given_of(const Packet& p) { return given[p.a.hdr.rqst.part * system_.shape().parts + p.a.hdr.home.part]; }

  // On the data wires of a request: sectors, the flit of a byte mask, a push's
  // receivers.
  static uint64_t bytes_of(const Packet& p) {
    const auto& h = p.a.hdr;
    bool any = (h.op == RD_PUSH) || (has_payload(h.op) && h.smask != 0);
    return any ? p.flits.size() * SECTOR_SIZE : 0;
  }

  uint32_t side(uint32_t i, const Packet& p) const { return p.a.hdr.home.part == system_.node(i).part ? XBAR : LINK; }

  void watch_request(uint32_t i) {
    if (!in_[i].req_valid[XBAR] || !out_[i].req_ready[XBAR])
      return;
    auto& f = feed_[i];
    ledger.moved = cycles;
    ++count[i].flits[this->side(i, *f.cur)];
    ++asked[i * system_.shape().parts + f.cur->a.hdr.home.part];
    if (f.at == 0) {
      f.cur->born = cycles;
      auto& g = this->given_of(*f.cur);
      ++g.packets;
      g.bytes += this->bytes_of(*f.cur);
      ledger.live[f.cur->id] = f.cur;
      ledger.accept(f.cur);
    }
    f.taken();
  }

  void watch_reply(SystemGen& gen, uint32_t i) {
    const auto& f = out_[i].rsp[XBAR];
    held_[i].watch(ledger, out_[i].rsp_valid[XBAR], in_[i].rsp_ready[XBAR], f, "a reply");
    if (!out_[i].rsp_valid[XBAR] || !in_[i].rsp_ready[XBAR])
      return;
    ledger.moved = cycles;
    auto it = ledger.live.find(f.trace);
    if (!rep.check(it != ledger.live.end(), "a reply nobody waits for: " + std::to_string(f.trace)))
      return;
    auto p = it->second;
    const auto& h = p->a.hdr;
    rep.check(system_.at(Ledger::receiver(*p).part, h.home.slice) == i, "the reply came out in another place: " + ledger.name(*p));
    ledger.check_reply(*p, f);
    ++count[i].rsp[this->side(i, *p)];
    auto& g = given[system_.node(i).part * system_.shape().parts + h.home.part];
    ++g.replies;
    if (f.hdr.op != ACK) {
      g.reply_bytes += sectors_of(f.hdr.smask) * SECTOR_SIZE;
      ++count[i].rd_lines;
      count[i].rd_sectors += sectors_of(f.hdr.smask);
      if (this->side(i, *p) == LINK && system_.reports()) {
        auto r = foreign_.find({i, h.rqst.part, h.home.part, h.addr, h.smask, h.op});
        if (rep.check(r != foreign_.end(), "a foreign line came back unseen: " + ledger.name(*p)))
          foreign_.erase(r);
      }
    }
    ledger.live.erase(it);
    gen.reply(*p, f.data, cycles - p->born);
  }

  System& system_;
  uint32_t errors_;                  // before this run
  std::vector<Feed> feed_;
  std::vector<std::unique_ptr<Memory>> memory_;
  std::vector<Held<RspFlit>> held_;
  std::vector<In>  in_;
  std::vector<Out> out_;
  std::multiset<Line_> foreign_;     // reported by the links, not yet at an SM
};

} // namespace part_bench
