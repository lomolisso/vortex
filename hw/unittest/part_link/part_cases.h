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

// The traffic of the partition link benches: every operation from the SMs of
// all partitions on the same few lines, the rates, and the time of one access.

#include "part_bench.h"

#include <numeric>

namespace part_bench {

// Some other partition, each as likely.
inline uint32_t other(uint32_t part, uint32_t parts, Rng& rng) {
  return (part + 1 + rng() % (parts - 1)) % parts;
}

inline std::vector<Place> places_of(const System& s) {
  std::vector<Place> v;
  for (uint32_t i = 0; i < s.slices(); ++i)
    v.emplace_back(s, i);
  return v;
}

using Pools = std::vector<std::vector<uint64_t>>;         // lines of each slice

// Every operation from every partition to every other one and to itself, on
// pools that all of them share.
class MixedGen : public SystemGen {
public:
  MixedGen(const System& s, const std::vector<Place>& places, const l2_ref::Golden& golden, const Pools& pools, const Mix& mix, uint64_t packets, uint64_t seed)
    : system_(s), parts_(s.shape().parts), rng_(seed) {
    Mix m = mix;
    m.foreign = 0;                 // each generator has one home; next() chooses between them
    for (uint32_t i = 0; i < s.slices(); ++i) {
      for (uint32_t h = 0; h < parts_; ++h) {
        uint32_t home = s.at(h, s.node(i).index);
        gens_.emplace_back(places[home], golden, pools[home], m, packets / parts_, rng_());
      }
    }
  }

  bool finished() const override {
    return std::all_of(gens_.begin(), gens_.end(), [](const RandomGen& g) { return g.finished(); });
  }

  bool next(uint32_t i, Packet& p) override {
    uint32_t own = system_.node(i).part;
    uint32_t h = (parts_ == 1 || rng_() % 2) ? own : other(own, parts_, rng_);
    for (uint32_t n = 0; n < parts_; ++n, h = (h + 1) % parts_) {
      p.side = (h == own) ? XBAR : LINK;
      if (!gens_[i * parts_ + h].next(p.side, p))
        continue;
      p.a.hdr.rqst.part = own;
      p.push.group.part = (rng_() % 4) ? own : rng_() % parts_;
      return true;
    }
    return false;
  }

private:
  const System& system_;
  uint32_t parts_;
  Rng rng_;
  std::vector<RandomGen> gens_;    // by slice entered and partition of the home
};

// Packets in a given order at each slice.
class QueueGen : public SystemGen {
public:
  explicit QueueGen(const System& s) : system_(s), list_(s.slices()) {}

  // From SM `sm` of `part` to the slice that owns the line.
  Packet& add(uint32_t part, uint32_t op, uint64_t line, uint32_t smask, uint32_t sm = 0, uint32_t kind = SM) {
    Packet p;
    auto& h = p.a.hdr;
    auto to = packet_ref::addr_map(system_.shape(), line);
    h.op = op;
    h.rqst = {part, kind, sm % system_.shape().part_sms};
    h.home = {to.part, to.slice};
    h.addr = line;
    h.smask = smask;
    h.scope = 1;
    auto& l = list_[system_.at(part, h.home.slice)];
    l.push_back(p);
    return l.back();
  }

  bool finished() const override {
    return std::all_of(list_.begin(), list_.end(), [](const std::deque<Packet>& l) { return l.empty(); });
  }

  bool next(uint32_t i, Packet& p) override {
    if (list_[i].empty())
      return false;
    p = list_[i].front();
    list_[i].pop_front();
    return true;
  }

private:
  const System& system_;
  std::vector<std::deque<Packet>> list_;
};

// One FLUSH for every slice, from any partition; then memory has to hold
// everything, and the host changes some of it.
inline bool flush_and_compare(System& s, PartBench& b, const Pools& pools) {
  QueueGen g(s);
  Shape w = s.shape();
  for (uint32_t i = 0; i < s.slices(); ++i)
    g.add(b.rng() % w.parts, FLUSH, packet_ref::line_at(w, {s.node(i).part, s.node(i).index}, 1000), 0, 0, HUB);
  if (!b.run(g))
    return false;
  b.ledger.compare_memory();
  for (auto& pool : pools) {
    for (uint64_t l : pool) {
      if (b.rng() % 2)
        b.ledger.host_write(l, b.rng());
    }
  }
  return true;
}

inline void run_random(System& s, Report& rep, uint64_t seed, double scale = 1) {
  auto places = places_of(s);
  uint32_t parts = s.shape().parts;
  for (auto& c : random_cases()) {
    rep.where = c.name;
    PartBench b(s, rep, seed);
    b.env = c.env;
    Pools pools;
    for (uint32_t i = 0; i < s.slices(); ++i) {
      Lines lines(places[i], seed + i);
      pools.push_back(c.sets ? lines.in_sets(c.sets, c.each) : lines.some(c.each));
    }
    bool ok = true;
    for (uint32_t round = 0; round < 2 && ok; ++round) {
      MixedGen g(s, places, b.ledger.golden, pools, c.mix, uint64_t(c.packets * scale), seed * 100 + round);
      ok = b.run(g) && flush_and_compare(s, b, pools);
    }
    if (ok)
      b.check_counters();
    uint64_t own = 0, foreign = 0;
    for (uint32_t r = 0; r < parts; ++r) {
      for (uint32_t h = 0; h < parts; ++h)
        (r == h ? own : foreign) += b.given[r * parts + h].packets;
    }
    std::printf("%-20s %8llu cycles, %llu packets to the own partition, %llu to others\n", c.name, (unsigned long long)b.cycles,
                (unsigned long long)own, (unsigned long long)foreign);
  }
}

///////////////////////////////////////////////////////////////////////////////
// Order: what a store of one partition is worth to an SM of another

// An SM of partition `from` stores to one line of every slice, sends each slice
// a fence, and sets a flag when all fences are answered. SMs of the other
// partitions read the flag again and again; whoever sees a new value reads the
// lines and has to find stores at least as new.
class MessageGen : public SystemGen {
public:
  MessageGen(const System& s, uint32_t from, uint32_t rounds, uint64_t seed)
    : system_(s), w_(s.shape()), from_(from), rounds_(rounds), queue_(s.slices()), readers_(w_.parts) {
    const uint64_t n = 5000 + seed % 1000;
    for (uint32_t i = 0; i < s.slices(); ++i)
      data_.push_back(packet_ref::line_at(w_, {s.node(i).part, s.node(i).index}, n));
    flag_ = packet_ref::line_at(w_, {0, 0}, n + 1);
    for (uint64_t l : data_)
      this->store(l, 0);
    this->fences();
    for (uint32_t p = 0; p < w_.parts; ++p)
      readers_[p].idle = (p == from_ && w_.parts > 1);
  }

  uint32_t stale = 0, seen = 0;

  bool finished() const override {
    return round_ > rounds_ && std::all_of(queue_.begin(), queue_.end(), [](const std::deque<Packet>& q) { return q.empty(); });
  }

  bool next(uint32_t i, Packet& p) override {
    auto& q = queue_[i];
    if (q.empty())
      return false;
    p = q.front();
    q.pop_front();
    return true;
  }

  void reply(const Packet& p, const Line& data, uint64_t) override {
    const auto& h = p.a.hdr;
    uint32_t got;
    std::memcpy(&got, data.data(), 4);
    if (h.op == FENCE) {
      if (--fences_ == 0) {
        auto& f = this->store(flag_, round_);
        f.a.hdr.ackw = true;
      }
    } else if (h.op == WR) {
      if (round_++ == 0) {         // memory's first content is gone, reading may begin
        for (uint32_t r = 0; r < w_.parts; ++r) {
          if (!readers_[r].idle)
            this->send(r, RD, flag_, 1);
        }
      }
      if (round_ <= rounds_) {
        for (uint64_t l : data_)
          this->store(l, round_);
        this->fences();
      }
    } else if (h.addr == flag_) {
      auto& r = readers_[h.rqst.part];
      if (got == r.flag) {
        this->look(h.rqst.part);
        return;
      }
      r.flag = got;
      r.left = data_.size();
      for (uint64_t l : data_)
        this->send(h.rqst.part, RD, l, 1);
    } else {
      auto& r = readers_[h.rqst.part];
      ++seen;
      stale += (got < r.flag);
      if (--r.left == 0)
        this->look(h.rqst.part);
    }
  }

private:
  struct Reader { bool idle = false; uint32_t flag = 0; size_t left = 0; };

  Packet& send(uint32_t part, uint32_t op, uint64_t line, uint32_t smask) {
    Packet p;
    auto& h = p.a.hdr;
    auto to = packet_ref::addr_map(w_, line);
    h.op = op;
    h.rqst = {part, SM, 0};
    h.home = {to.part, to.slice};
    h.addr = line;
    h.smask = smask;
    auto& q = queue_[system_.at(part, to.slice)];
    q.push_back(p);
    return q.back();
  }

  Packet& store(uint64_t line, uint32_t value) {
    auto& p = this->send(from_, WR, line, 1);
    p.a.mask = byte_mask(1, BYTES_SECTORS, 0, 0);
    std::memcpy(p.a.data.data(), &value, 4);
    return p;
  }

  void fences() {
    fences_ = data_.size();
    for (uint64_t l : data_)
      this->send(from_, FENCE, l, 0);
  }

  void look(uint32_t part) {
    if (round_ <= rounds_)
      this->send(part, RD, flag_, 1);
  }

  const System& system_;
  Shape    w_;
  uint32_t from_, rounds_, round_ = 0;
  size_t   fences_ = 0;
  uint64_t flag_;
  std::vector<uint64_t> data_;     // one line of every slice
  std::vector<std::deque<Packet>> queue_;
  std::vector<Reader> readers_;
};

inline void run_message(System& s, Report& rep, uint64_t seed) {
  for (uint32_t from = 0; from < s.shape().parts; ++from) {
    rep.where = "message from partition " + std::to_string(from);
    PartBench b(s, rep, seed);
    b.env.mem_latency = 40;
    b.env.rsp_stall[XBAR] = 0.2;
    MessageGen g(s, from, 40, seed);
    b.run(g);
    rep.check(g.stale == 0, std::to_string(g.stale) + " reads saw the flag and not the store before it");
    rep.check(g.seen >= 10 * s.slices(), "the flag was hardly seen, " + std::to_string(g.seen) + " reads behind it");
    std::printf("%s: %u reads behind the flag, %u of them stale\n", rep.where.c_str(), g.seen, g.stale);
  }
}

///////////////////////////////////////////////////////////////////////////////
// Rates

enum Kind : uint32_t { LINES = 0, SECTORS_1, STORE_1, STORE_4, STORE_ACK, ADD, KINDS };

struct Flow {
  Kind   kind = LINES;
  double foreign = 0;              // share that belongs to other partitions
  bool   spread = true;            // to all of them alike; else all to one
};

// Each partition has its own flow, on lines that are all in the L2.
class FlowGen : public SystemGen {
public:
  FlowGen(const System& s, const std::vector<Place>& places, std::vector<Flow> flows, uint32_t lines, uint64_t seed)
    : system_(s), w_(s.shape()), flows_(std::move(flows)), rng_(seed) {
    for (uint32_t i = 0; i < s.slices(); ++i)
      pools_.push_back(Lines(places[i], seed + i).some(lines));
  }

  // The one partition that a flow without `spread` asks: they pair up.
  static uint32_t partner(uint32_t part) { return part ^ 1; }

  bool finished() const override { return true; }

  bool next(uint32_t i, Packet& p) override {
    Node n = system_.node(i);
    const Flow& f = flows_[n.part];
    uint32_t to = n.part;
    if (w_.parts > 1 && chance(rng_, f.foreign))
      to = f.spread ? other(n.part, w_.parts, rng_) : partner(n.part);
    auto& pool = pools_[system_.at(to, n.index)];
    auto& h = p.a.hdr;
    h.rqst = {n.part, SM, uint32_t(rng_() % w_.part_sms)};
    h.home = {to, n.index};
    h.addr = pool[rng_() % pool.size()];
    h.smask = (f.kind == LINES || f.kind == STORE_4) ? 15 : 1u << (rng_() % 4);
    h.op = (f.kind == LINES || f.kind == SECTORS_1) ? RD : (f.kind == ADD) ? AT_RET : WR;
    h.ackw = (f.kind == STORE_ACK);
    if (f.kind == ADD) {
      h.aux.aop = l2_ref::OP_ADD;
      h.aux.esize = 1;
    }
    if (has_payload(h.op)) {
      p.a.mask = byte_mask(h.smask, BYTES_SECTORS, 0, 0);
      p.a.data = l2_ref::initial(rng_());
    }
    return true;
  }

  const Pools& pools() const { return pools_; }

private:
  const System& system_;
  Shape w_;
  std::vector<Flow> flows_;
  Rng   rng_;
  Pools pools_;
};

// Per partition: request flits taken from its SMs and replies to them, per
// cycle and slice; what the links allow its busiest slice, and the least part of
// that which one of its slices reached.
struct Rate { double least = 9, mean = 0, answers = 0, allowed = 1, part = 9; };

// Request flits per cycle that slice i can get rid of, all others at their own
// limit, with the homes that a run drew. A slice hands over one flit after the
// other, requests and replies apart, and takes one request flit of a link per
// cycle; what waits, waits in order, so the busiest place on the way decides.
inline double link_limit(const System& s, uint32_t i, const std::vector<Flow>& flows, const std::vector<uint64_t>& asked) {
  auto topology = s.topology();
  double req = s.links().req_link(topology).flit_cycles(), rsp = s.links().rsp_link(topology).flit_cycles();
  uint32_t parts = s.shape().parts, slice = s.node(i).index, own = s.node(i).part;
  auto share = [&](uint32_t from, uint32_t to) {             // of what enters this slice at `from`
    uint32_t at = s.at(from, slice) * parts;
    double all = std::accumulate(&asked[at], &asked[at] + parts, 0.0);
    return (from == to || all == 0) ? 0 : asked[at + to] / all;
  };
  double out = 0, busiest = 1;
  for (uint32_t home = 0; home < parts; ++home) {
    out += share(own, home) * req;
    double in = 0, back = 0;
    for (uint32_t from = 0; from < parts; ++from) {
      Kind k = flows[from].kind;
      double replies = (k == STORE_1 || k == STORE_4) ? 0 : (k == LINES) ? double(LINE_SIZE) / s.links().rsp_bytes : 1;
      in += share(from, home);
      back += share(from, home) * replies * rsp;
    }
    if (share(own, home) > 0)
      busiest = std::max({busiest, in, back});
  }
  return 1 / std::max(busiest, out);
}

inline std::vector<Rate> run_flows(System& s, Report& rep, uint64_t seed, const std::vector<Flow>& flows, uint64_t window, uint32_t deaf = ~0u) {
  auto places = places_of(s);
  PartBench b(s, rep, seed);
  b.env.mem_latency = 20;
  b.env.mem_rate = 64;
  FlowGen g(s, places, flows, 1024, seed);
  QueueGen warm(s);
  for (auto& pool : g.pools()) {
    for (uint64_t l : pool)
      warm.add(packet_ref::addr_map(s.shape(), l).part, RD, l, 15);
  }
  b.run(warm);
  b.deaf = deaf;
  b.run(g, 3000);
  auto from = b.count;
  auto asked = b.asked;
  b.run(g, window);
  for (uint32_t n = 0; n < asked.size(); ++n)
    asked[n] = b.asked[n] - asked[n];
  Shape w = s.shape();
  std::vector<Rate> out(w.parts);
  for (uint32_t i = 0; i < s.slices(); ++i) {
    auto c = b.count[i] - from[i];
    auto& r = out[s.node(i).part];
    double x = double(c.flits[XBAR] + c.flits[LINK]) / window;
    double allowed = link_limit(s, i, flows, asked);
    r.least = std::min(r.least, x);
    r.allowed = std::min(r.allowed, allowed);
    r.part = std::min(r.part, x / allowed);
    r.mean += x / w.part_slices;
    r.answers += double(c.rsp[XBAR] + c.rsp[LINK]) / window / w.part_slices;
  }
  b.deaf = ~0u;
  QueueGen none(s);
  b.run(none);                     // everything is answered in the end
  b.check_counters();
  return out;
}

inline void run_rates(System& s, Report& rep, uint64_t seed, uint64_t window = 10000) {
  Shape w = s.shape();
  static const char* names[KINDS] = {"read hits, lines", "read hits, one sector", "stores of a sector", "stores of a line", "stores, acknowledged", "atomics"};
  std::printf("%-24s %-20s %7s %7s %7s | %s\n", "flits per cycle, slice", "to", "least", "mean", "answers", "the links allow");
  for (uint32_t k = 0; k < KINDS; ++k) {
    double local = 0;
    struct { const char* to; double foreign; bool spread; double share; } runs[] = {
      {"the own partition", 0, true, 0.95}, {"half to others", 0.5, true, 0.95},
      {"all to one other", 1, false, k == LINES ? 0.99 : 0.95}, {"all to the others", 1, true, 0.95},
    };
    for (auto& r : runs) {
      if ((r.foreign > 0 && w.parts == 1) || (r.foreign == 1 && r.spread && w.parts == 2))
        continue;                  // no other one, or the same as the run before
      Flow f;
      f.kind = Kind(k);
      f.foreign = r.foreign;
      f.spread = r.spread;
      rep.where = std::string(names[k]) + ", " + r.to;
      Rate sum;
      for (auto& x : run_flows(s, rep, seed, std::vector<Flow>(w.parts, f), window)) {
        sum.least = std::min(sum.least, x.least);
        sum.mean += x.mean / w.parts;
        sum.answers += x.answers / w.parts;
        sum.allowed = std::min(sum.allowed, x.allowed);
        sum.part = std::min(sum.part, x.part);
      }
      if (r.foreign == 0)
        local = sum.least;
      double want = r.share * (r.foreign == 0 ? 1 : local);
      std::printf("%-24s %-20s %7.3f %7.3f %7.3f | %.3f, least part of it %.3f\n", names[k], r.to, sum.least, sum.mean, sum.answers, sum.allowed, sum.part);
      rep.check(sum.part >= want, "a slice reached " + std::to_string(sum.part) + " of what the links allow it, wanted " + std::to_string(want));
    }
  }
  if (w.parts == 1)
    return;

  // Partition 0 asks partition 1 for all that the link carries. The SMs of
  // partition 1 have the other input of the same slices, and keep it. Banks and
  // replies of a slice serve both inputs at 1.88 lines per cycle.
  rep.where = "local beside foreign";
  std::vector<Flow> flows(w.parts);
  flows[0].foreign = 1;
  flows[0].spread = false;
  auto got = run_flows(s, rep, seed, flows, window);
  double limit = got[0].allowed;
  uint32_t to = FlowGen::partner(0);
  std::printf("lines of partition %u: its own SMs read %.3f per cycle and slice, partition 0 beside them %.3f\n", to, got[to].least, got[0].least);
  double want = std::min(0.95, 0.95 * 1.88 - limit), foreign = std::min(0.95 * limit, 0.95 * 1.88 / 2);
  rep.check(got[to].least >= want, "foreign requests slow down the owner's to " + std::to_string(got[to].least) + ", wanted " + std::to_string(want));
  rep.check(got[0].least >= foreign, "the owner slows down foreign requests to " + std::to_string(got[0].least) + ", wanted " + std::to_string(foreign));

  // The SMs of a partition take no reply at all. What they asked of another one
  // fills its queues, and that one goes on with its own lines.
  rep.where = "a partition that takes no reply";
  std::swap(flows[0], flows[to]);
  got = run_flows(s, rep, seed, flows, window, to);
  std::printf("lines of partition 0 while partition %u takes no reply: its own SMs read %.3f per cycle and slice\n", to, got[0].least);
  rep.check(got[0].least >= 0.95, "another partition's SMs hold up the own ones, " + std::to_string(got[0].least));
}

///////////////////////////////////////////////////////////////////////////////

// One read of a line that is in the L2 at a time.
class OneGen : public SystemGen {
public:
  OneGen(const System& s, uint32_t part, uint64_t line, uint32_t reads) : system_(s), part_(part), line_(line), left_(reads) {}
  uint64_t least = UINT64_MAX, most = 0;

  bool finished() const override { return left_ == 0; }

  bool next(uint32_t i, Packet& p) override {
    auto to = packet_ref::addr_map(system_.shape(), line_);
    if (i != system_.at(part_, to.slice) || waits_ || left_ == 0)
      return false;
    --left_;
    waits_ = true;
    p.a.hdr.rqst = {part_, SM, 0};
    p.a.hdr.home = {to.part, to.slice};
    p.a.hdr.addr = line_;
    p.a.hdr.smask = 15;
    return true;
  }

  void reply(const Packet&, const Line&, uint64_t cycles) override {
    waits_ = false;
    least = std::min(least, cycles);
    most = std::max(most, cycles);
  }

private:
  const System& system_;
  uint32_t part_;
  uint64_t line_;
  uint32_t left_;
  bool     waits_ = false;
};

// A foreign access takes the local one's time, the slice that it passes in both
// directions, both ways on the wires, and a register in front of the home. On a
// link clock slower than the slice's it may also wait for the next link edge.
inline void run_latency(System& s, Report& rep) {
  rep.where = "latency";
  constexpr uint32_t THROUGH = 2 + 1;    // a request: input register and forward queue; a reply: output register
  Shape w = s.shape();
  auto req = s.links().req_link(s.topology()), rsp = s.links().rsp_link(s.topology());
  // A link shows a packet when all of it is there. The pieces of a line then take
  // a cycle each into the register that puts them together.
  uint32_t join = s.links().rsp_bytes < LINE_SIZE ? rsp.max_len[0] : 0;
  uint32_t wires = req.flit_cycles() + req.wire_cycles() + 1 + rsp.max_len[0] * rsp.flit_cycles() + rsp.wire_cycles() + join;
  uint32_t edges = (req.clk_div - 1) + (rsp.clk_div - 1);
  uint64_t local = 0;
  for (uint32_t home = 0; home < w.parts; ++home) {
    uint64_t line = packet_ref::line_at(w, {home, 1 % w.part_slices}, 3000);
    for (uint32_t n = 0; n < w.parts; ++n) {
      uint32_t part = (home + n) % w.parts;
      PartBench b(s, rep, 1);
      b.env.mem_latency = 0;
      OneGen miss(s, part, line, 1), hit(s, part, line, 20);
      b.run(miss);
      b.run(hit);
      if (home == 0 && n == 0)
        local = hit.least;
      if (home == 0 && n == 1)
        std::printf("a read hit takes %llu cycles in the own partition and %llu to %llu in another one: %u in the slice it passes, %u in links with %u and %u stages\n",
                    (unsigned long long)local, (unsigned long long)hit.least, (unsigned long long)hit.most, THROUGH, wires, req.stages, rsp.stages);
      uint64_t want = local + (n ? THROUGH + wires : 0);
      rep.check(hit.least >= want && hit.most <= want + (n ? edges : 0),
                "partition " + std::to_string(part) + " to " + std::to_string(home) + " takes " + std::to_string(hit.least) + " to "
                  + std::to_string(hit.most) + " cycles, not " + std::to_string(want));
    }
  }
}

} // namespace part_bench
