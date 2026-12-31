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

// All L2 controllers of a GPU with the links between its partitions, under the cases
// of part_link's bench, with SimX's LtcLane beside every slice: the same
// packets to and from the crossbars, to the hub and on the memory bus in every
// cycle, and all counters whenever nothing moves. Memory is behind the bus, a
// stand-in for the hub takes and answers system memory and I/O.
//
//   ltc [name=value ...] [cases ...]       see part_lockstep.h

#include "VVX_ltc_top.h"

#include <mem/ltc_lane.h>
#include <part_lockstep.h>
#include <vx_hash.h>

#include <verilated.h>
#include <vl_simulator.h>

namespace vortex {

inline bool operator==(const MemBusReq& a, const MemBusReq& b) {
  bool same = a.write == b.write && a.io == b.io && a.addr == b.addr && a.tag == b.tag;
  if (same && a.write) {
    same = (a.bytes == b.bytes);
    for (uint32_t i = 0; i < packet_ref::LINE_SIZE && same; ++i)
      same = !a.bytes[i] || a.data[i] == b.data[i];
  }
  return same;
}

} // namespace vortex

using namespace part_bench;
using vortex::LtcLane;
using vortex::MemBusReq;
using vortex::MemBusRsp;

namespace {

// DRAM at one slice's bus: a request takes effect when the bus takes it, an
// answer comes when the latency is over and its bytes have had their turn.
class BusPort {
public:
  BusPort(Ledger& l, Rng& rng, const Env& env, uint32_t bytes) : l_(l), rng_(rng), env_(env), bytes_(bytes) {}

  bool idle() const { return out_.empty(); }

  void offer(LtcLane::In& in) {
    in.dram_req_ready = (busy_ < double(l_.now) + 64) && !chance(rng_, env_.mem_stall) && (env_.mem_reads == 0 || out_.size() < env_.mem_reads);
    if (offer_ < 0) {
      for (uint32_t k = 0; k < out_.size() && k < 64 && offer_ < 0; ++k)
        offer_ = (out_[k].due <= l_.now) ? int(k) : -1;
    }
    in.dram_rsp_valid = (offer_ >= 0);
    if (in.dram_rsp_valid)
      in.dram_rsp = out_[offer_].rsp;
  }

  void watch(const LtcLane::In& in, const LtcLane::Out& out, Counts& count) {
    held_.watch(l_, out.dram_req_valid, in.dram_req_ready, out.dram_req, "a request on the memory bus");
    if (in.dram_rsp_valid && out.dram_rsp_ready) {
      l_.moved = l_.now;
      out_.erase(out_.begin() + offer_);
      offer_ = -1;
    }
    if (!out.dram_req_valid || !in.dram_req_ready)
      return;
    l_.moved = l_.now;
    const auto& r = out.dram_req;
    l_.rep.check(!r.io, "I/O on the way to DRAM");
    l_.rep.check(r.addr % bytes_ == 0, "an address inside a block");
    busy_ = std::max(busy_, double(l_.now)) + bytes_ / env_.mem_rate;
    Line& line = l_.mem.at(r.addr / LINE_SIZE);
    uint32_t at = r.addr % LINE_SIZE;
    if (r.write) {
      count.mem_wr += bytes_;
      for (uint32_t b = 0; b < bytes_; ++b) {
        if (r.bytes[b])
          line[at + b] = r.data[b];
      }
    } else {
      count.mem_rd += bytes_;
      Pending p;
      p.rsp.tag = r.tag;
      std::copy_n(&line[at], bytes_, p.rsp.data.begin());
      p.due = std::max(uint64_t(busy_), l_.now + env_.mem_latency) + (env_.mem_jitter ? rng_() % env_.mem_jitter : 0);
      out_.push_back(p);
    }
  }

private:
  struct Pending { uint64_t due; MemBusRsp rsp; };

  Ledger&    l_;
  Rng&       rng_;
  const Env& env_;
  uint32_t   bytes_;
  Held<MemBusReq> held_;
  std::vector<Pending> out_;
  int        offer_ = -1;
  double     busy_ = 0;
};

// Both ways out of an LTC. The hub's stand-in answers the slice's packets as
// l2_bench's memory does, which knows the order that I/O has to keep.
class Outside : public Memory {
public:
  Outside(Ledger& l, Rng& rng, const Env& env, const Node& self, uint32_t bytes, LtcLane::In& in, const LtcLane::Out& out)
    : rep_(l.rep), in_(in), out_(out), dram_(l, rng, env, bytes), hub_(l, rng, env, self, bytes) {}

  bool idle() const override { return dram_.idle() && hub_.idle(); }

  void offer(In&) override {
    in_ = LtcLane::In{};
    dram_.offer(in_);
    hub_in_ = In{};
    hub_.offer(hub_in_);
    in_.hub_req_ready = hub_in_.mem_req_ready;
    in_.hub_rsp_valid = hub_in_.mem_rsp_valid;
    in_.hub_rsp       = hub_in_.mem_rsp;
  }

  void watch(const In&, const Out&, Counts& count) override {
    dram_.watch(in_, out_, count);
    Out o;
    o.mem_req_valid = out_.hub_req_valid;
    o.mem_req       = out_.hub_req;
    o.mem_rsp_ready = out_.hub_rsp_ready;
    rep_.check(!o.mem_req_valid || l2_ref::is_io(o.mem_req.hdr.addr, o.mem_req.hdr.smask), "memory traffic on the way to the hub");
    hub_.watch(hub_in_, o, count);
  }

private:
  Report&  rep_;
  LtcLane::In& in_;
  const LtcLane::Out& out_;
  BusPort  dram_;
  MemoryPort hub_;
  In       hub_in_;
};

///////////////////////////////////////////////////////////////////////////////

class Rtl {
public:
  std::vector<LtcLane::In>  in;      // what is not in l2_bench's
  std::vector<LtcLane::Out> out;

  explicit Rtl(const Shape& shape) : in(shape.parts * shape.part_slices), out(in.size()), t_(sim_.operator->()), shape_(shape) {}

  uint32_t info(uint32_t i) {
    t_->eval();
    return t_->info[i];
  }

  uint32_t setting(uint32_t i) {
    t_->eval();
    return t_->setting[i];
  }

  uint64_t counter(uint32_t i, uint32_t c) const { return get(t_->perf[i], c * 64, 64); }
  uint64_t part_counter(uint32_t i, uint32_t c) const { return get(t_->part_perf[i], c * 64, 64); }
  uint64_t cache_counter(uint32_t i, uint32_t c) const { return get(t_->cache_perf[i], c * 64, 64); }

  void reset() {
    std::fill(in.begin(), in.end(), LtcLane::In{});
    this->drive(std::vector<In>(in.size()));
    ticks_ = sim_.reset(ticks_);
  }

  bool eval(const std::vector<In>& i, std::vector<Out>& o) {
    this->drive(i);
    t_->eval();
    this->read(o);
    return true;
  }

  void tick() { ticks_ = sim_.step(ticks_, 2); }

private:
  void drive(const std::vector<In>& all) {
    uint64_t req_valid = 0, req_head = 0, req_tail = 0, rsp_ready = 0, bus_ready = 0, back_valid = 0, hub_req_ready = 0, hub_rsp_valid = 0;
    for (uint32_t i = 0; i < all.size(); ++i) {
      const auto& a = all[i];
      const auto& b = in[i];
      auto bit = [i](uint64_t& v, bool x) { v |= uint64_t(x) << i; };
      bit(req_valid, a.req_valid[XBAR]);
      bit(req_head, a.req[XBAR].head);
      bit(req_tail, a.req[XBAR].tail);
      bit(rsp_ready, a.rsp_ready[XBAR]);
      put_bits(t_->req_hdr[i], 0, pack(shape_, a.req[XBAR].hdr));
      put_bytes(t_->req_data[i], 0, a.req[XBAR].data.data(), SECTOR_SIZE);
      t_->req_trace[i] = a.req[XBAR].trace;
      bit(bus_ready, b.dram_req_ready);
      bit(back_valid, b.dram_rsp_valid);
      t_->back_tag[i] = b.dram_rsp.tag;
      put_bytes(t_->back_data[i], 0, b.dram_rsp.data.data(), VX_CFG_L2_SLICE_MEM_BYTES);
      bit(hub_req_ready, b.hub_req_ready);
      bit(hub_rsp_valid, b.hub_rsp_valid);
      put_bits(t_->hub_rsp_hdr[i], 0, pack(shape_, b.hub_rsp.hdr));
      put_bytes(t_->hub_rsp_data[i], 0, b.hub_rsp.data.data(), VX_CFG_L2_SLICE_MEM_BYTES);
    }
    t_->req_valid = req_valid;
    t_->req_head  = req_head;
    t_->req_tail  = req_tail;
    t_->rsp_ready = rsp_ready;
    t_->bus_ready = bus_ready;
    t_->back_valid = back_valid;
    t_->hub_req_ready = hub_req_ready;
    t_->hub_rsp_valid = hub_rsp_valid;
  }

  void read(std::vector<Out>& all) {
    for (uint32_t i = 0; i < all.size(); ++i) {
      auto bit = [i](uint64_t v) { return bool((v >> i) & 1); };
      Out o;
      o.req_ready[XBAR] = bit(t_->req_ready);
      o.rsp_valid[XBAR] = bit(t_->rsp_valid);
      if (o.rsp_valid[XBAR]) {
        auto& f = o.rsp[XBAR];
        f.head  = bit(t_->rsp_head);
        f.tail  = bit(t_->rsp_tail);
        f.hdr   = unpack<RspHdr>(shape_, get_bits(t_->rsp_hdr[i], 0, RSP_WORDS));
        f.trace = t_->rsp_trace[i];
        get_bytes(t_->rsp_data[i], 0, f.data.data(), LINE_SIZE);
      }
      for (uint32_t l = 0; l < VX_CFG_L2_SLICE_LANES; ++l) {
        auto& c = o.commit[l];
        c.valid = get(t_->commit_valid[i], l, 1);
        if (!c.valid)
          continue;
        c.trace   = get(t_->commit_trace[i], l * 64, 64);
        c.smask   = get(t_->commit_smask[i], l * 8, 8);
        c.sc_fail = get(t_->commit_fail[i], l, 1);
      }
      all[i] = o;

      LtcLane::Out x;
      x.dram_req_valid = bit(t_->bus_valid);
      if (x.dram_req_valid) {
        auto& r = x.dram_req;
        r.write = bit(t_->bus_write);
        r.io    = bit(t_->bus_io);
        // The RTL's bus has places, SimX makes them after LtcLane.
        r.addr  = vx_hash_unplace(t_->bus_addr[i] * VX_CFG_L2_SLICE_MEM_BYTES);
        r.tag   = t_->bus_tag[i];
        if (r.write) {
          get_bytes(t_->bus_data[i], 0, r.data.data(), VX_CFG_L2_SLICE_MEM_BYTES);
          for (uint32_t b = 0; b < VX_CFG_L2_SLICE_MEM_BYTES; ++b)
            r.bytes[b] = (t_->bus_byteen[i] >> b) & 1;
        }
      }
      x.dram_rsp_ready = in[i].dram_rsp_valid && bit(t_->back_ready);
      x.hub_req_valid  = bit(t_->hub_req_valid);
      if (x.hub_req_valid) {
        auto& r = x.hub_req;
        r.head  = bit(t_->hub_req_head);
        r.tail  = bit(t_->hub_req_tail);
        r.hdr   = unpack<ReqHdr>(shape_, get_bits(t_->hub_req_hdr[i], 0, REQ_WORDS));
        r.trace = t_->hub_req_trace[i];
        get_bytes(t_->hub_req_data[i], 0, r.data.data(), VX_CFG_L2_SLICE_MEM_BYTES);
        for (uint32_t b = 0; b < VX_CFG_L2_SLICE_MEM_BYTES; ++b)
          r.bytes[b] = (t_->hub_req_byteen[i] >> b) & 1;
      }
      x.hub_rsp_ready = in[i].hub_rsp_valid && bit(t_->hub_rsp_ready);
      out[i] = x;
    }
  }

  vl_simulator<VVX_ltc_top> sim_;
  VVX_ltc_top* t_;
  Shape    shape_;
  uint64_t ticks_ = 0;
};

///////////////////////////////////////////////////////////////////////////////

// A lane that has nothing to do is not evaluated, as L2SliceUnit does it.
class Simx {
public:
  std::vector<LtcLane::In>  in;
  std::vector<LtcLane::Out> out;
  uint64_t slept = 0;                // slices times cycles

  Simx(const Shape& shape, const L2Config& slice, const PartLinkConfig& links) : shape_(shape), config_(slice), links_(links), topology_{shape.parts} { this->reset(); }

  void reset() {
    uint32_t n = shape_.parts * shape_.part_slices;
    lanes_.clear();
    wires_.clear();
    foreign_.clear();
    for (uint32_t i = 0; i < n; ++i) {
      lanes_.emplace_back(config_, links_, shape_, Node{i / shape_.part_slices, SLICE, i % shape_.part_slices});
      lanes_.back().port().on_foreign = [this](const PartPort::Foreign& f) { foreign_.push_back(f); };
    }
    in.assign(n, {});
    out.assign(n, {});
    sleeps_.assign(n, false);
  }

  void eval(const std::vector<In>& i, std::vector<Out>& o) {
    for (uint32_t k = 0; k < lanes_.size(); ++k) {
      auto& a = in[k];
      a.req_valid = i[k].req_valid[XBAR];
      a.req       = i[k].req[XBAR];
      a.rsp_ready = i[k].rsp_ready[XBAR];
      sleeps_[k]  = lanes_[k].idle() && !a.req_valid && !a.dram_rsp_valid && !a.hub_rsp_valid;
      if (sleeps_[k]) {
        ++slept;
        out[k] = LtcLane::Out{};
        out[k].req_ready = true;     // it would take a request at once
      } else {
        out[k] = lanes_[k].eval(a);
      }
      o[k] = Out{};
      o[k].req_ready[XBAR] = out[k].req_ready;
      o[k].rsp_valid[XBAR] = out[k].rsp_valid;
      o[k].rsp[XBAR]       = out[k].rsp;
      std::copy(std::begin(out[k].commit), std::end(out[k].commit), std::begin(o[k].commit));
    }
  }

  void tick() {
    for (uint32_t k = 0; k < lanes_.size(); ++k) {
      if (sleeps_[k]) {
        lanes_[k].skip(1);
        continue;
      }
      lanes_[k].tick([&](uint32_t link, const PartPort::Beat& beat, uint32_t cycles) {
        auto far = topology_.far(k / shape_.part_slices, link);
        wires_.emplace(now_ + cycles, Wire{far.part * shape_.part_slices + k % shape_.part_slices, far.link, beat});
      });
    }
    ++now_;
    for (auto w = wires_.begin(); w != wires_.end() && w->first <= now_; w = wires_.erase(w))
      lanes_[w->second.to].arrive(w->second.link, w->second.beat);
  }

  Perf perf(uint32_t i) const { return lanes_[i].perf(); }
  PartLinkPerf perf(uint32_t i, uint32_t link) const { return lanes_[i].port().perf(link); }
  PartFlow flow(uint32_t i, uint32_t requester, uint32_t home) const { return lanes_[i].port().flow(requester, home); }
  std::vector<PartPort::Foreign> foreign() { return std::exchange(foreign_, {}); }

private:
  struct Wire { uint32_t to, link; PartPort::Beat beat; };

  Shape    shape_;
  L2Config config_;
  PartLinkConfig links_;
  PartTopology topology_;
  uint64_t now_ = 0;
  std::vector<LtcLane> lanes_;
  std::vector<bool> sleeps_;
  std::multimap<uint64_t, Wire> wires_;   // by the cycle of arrival
  std::vector<PartPort::Foreign> foreign_;
};

class Both : public Lockstep<Rtl, Simx> {
public:
  using Lockstep::Lockstep;

  ~Both() override { std::printf("SimX slept %llu cycles of its slices\n", (unsigned long long)simx_.slept); }

  std::unique_ptr<Memory> memory(uint32_t i, Ledger& l, Rng& rng, const Env& env) override {
    return std::make_unique<Outside>(l, rng, env, this->node(i), config_.mem_bytes, rtl_.in[i], rtl_.out[i]);
  }

protected:
  void follow() override { simx_.in = rtl_.in; }

  void settle() override {
    for (auto& i : rtl_.in) {
      i = LtcLane::In{};
      i.dram_req_ready = i.hub_req_ready = true;
    }
  }

  bool moves(uint32_t i) const override {
    const auto& in = rtl_.in[i];
    const auto& o = rtl_.out[i];
    return in.dram_rsp_valid || in.hub_rsp_valid || o.dram_req_valid || o.hub_req_valid;
  }

  std::string differs_more(uint32_t i) const override {
    const auto& r = rtl_.out[i];
    const auto& s = simx_.out[i];
    std::string d;
    auto bit = [&](const char* what, bool a, bool b) {
      if (a != b)
        d += std::string(what) + " " + std::to_string(a) + " and " + std::to_string(b) + "; ";
      return a && b;
    };
    if (bit("request on the memory bus", r.dram_req_valid, s.dram_req_valid) && !(r.dram_req == s.dram_req))
      d += "the request on the memory bus; ";
    bit("ready for the memory bus", r.dram_rsp_ready, s.dram_rsp_ready);
    // The hub's lane has the packets of a slice's memory port.
    auto packets = [](const LtcLane::Out& o) {
      Out p;
      p.mem_req_valid = o.hub_req_valid;
      p.mem_req       = o.hub_req;
      p.mem_rsp_ready = o.hub_rsp_ready;
      return p;
    };
    std::string hub = differs(shape_, 0, packets(r), packets(s));
    if (!hub.empty())
      d += "to the hub: " + hub;
    return d;
  }
};

} // namespace

int main(int argc, char** argv) { return run_bench<Both>(argc, argv); }
