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

// The partition links seen by somebody who did not write them. All expected
// numbers are worked out here by hand from the traffic and the link's widths:
// counters of own and foreign accesses, a partition that stops answering, and
// how the rate begins.

#include "part_cases.h"

namespace part_blackbox {

using namespace part_bench;

// A line of slice `index` of partition `part`.
inline uint64_t line_at(const System& s, uint32_t part, uint32_t index, uint64_t n) {
  return packet_ref::line_at(s.shape(), {part, index}, n);
}

///////////////////////////////////////////////////////////////////////////////
// Counters

// Reads, stores and atomics from every partition to every one, another number
// of each, so that no two cells can be taken for each other. One packet is on
// its way at a time: a flit waits at the link for its own time and for nothing
// else.
class CountGen : public SystemGen {
public:
  enum Class : uint32_t { READ, STORE, ATOMIC, CLASSES };

  CountGen(const System& s, uint64_t seed) : system_(s), parts_(s.shape().parts) {
    Rng rng(seed);
    for (uint32_t r = 0; r < parts_; ++r) {
      for (uint32_t h = 0; h < parts_; ++h) {
        for (uint32_t c = 0; c < CLASSES; ++c) {
          for (uint32_t n = 0; n < packets(r, h, c); ++n)
            todo_.push_back({r, h, c, n});
        }
      }
    }
    std::shuffle(todo_.begin(), todo_.end(), rng);
  }

  uint64_t packets(uint32_t r, uint32_t h, uint32_t c) const { return 2 * (1 + (r * parts_ + h) * CLASSES + c); }

  bool finished() const override { return at_ == todo_.size() && !open_; }

  bool next(uint32_t i, Packet& p) override {
    if (open_ || at_ == todo_.size())
      return false;
    const auto& t = todo_[at_];
    if (i != system_.at(t.r, t.n % system_.shape().part_slices))
      return false;
    auto& h = p.a.hdr;
    h.rqst = {t.r, SM, t.n % system_.shape().part_sms};
    h.home = {t.h, system_.node(i).index};
    h.addr = line_at(system_, t.h, h.home.slice, 7000 + t.n % 50);
    h.op = t.c == READ ? RD : t.c == STORE ? WR : AT_RET;
    // Reads: a line, the last sector, in turns. Stores: a line. Atomics: a sector.
    h.smask = t.c == ATOMIC ? 1u << (t.n % 4) : (t.c == READ && t.n % 2) ? 8 : 15;
    if (t.c != READ) {
      p.a.mask = byte_mask(h.smask, BYTES_SECTORS, 0, 0);
      p.a.data = l2_ref::initial(t.n);
    }
    h.ackw = t.c == STORE;
    if (t.c == ATOMIC) {
      h.aux.aop = l2_ref::OP_ADD;
      h.aux.esize = 1;
    }
    open_ = true;
    ++at_;
    return true;
  }

  void reply(const Packet&, const Line&, uint64_t) override { open_ = false; }

private:
  struct Todo { uint32_t r, h, c, n; };
  const System& system_;
  uint32_t parts_;
  std::vector<Todo> todo_;
  size_t at_ = 0;
  bool   open_ = false;
};

inline void run_counters(System& s, Report& rep, uint64_t seed) {
  Shape w = s.shape();
  rep.where = "counters, one packet at a time";
  PartBench b(s, rep, seed);
  b.env.mem_latency = 20;
  CountGen g(s, seed);
  if (!b.run(g))
    return;
  QueueGen none(s);
  b.run(none, 200);
  auto same = [&](uint64_t got, uint64_t want, const std::string& what) {
    rep.check(got == want, what + " is " + std::to_string(got) + ", by hand " + std::to_string(want));
  };
  auto t = s.topology();
  const auto req = s.links().req_link(t), rsp = s.links().rsp_link(t);
  const uint64_t pieces = LINE_SIZE / s.links().rsp_bytes;
  uint64_t waits = 0;
  for (uint32_t r = 0; r < w.parts; ++r) {
    for (uint32_t h = 0; h < w.parts; ++h) {
      const std::string cell = " of partition " + std::to_string(r) + " at " + std::to_string(h);
      uint64_t rd = g.packets(r, h, CountGen::READ), wr = g.packets(r, h, CountGen::STORE), at = g.packets(r, h, CountGen::ATOMIC);

      // At the home: who asked, whether it is this partition or another one.
      Perf home(w.parts);
      PartFlow flow;
      for (uint32_t i = 0; i < s.slices(); ++i) {
        auto f = s.flow(i, r, h);
        flow.requests += f.requests;
        flow.request_bytes += f.request_bytes;
        flow.replies += f.replies;
        flow.reply_bytes += f.reply_bytes;
        if (s.node(i).part != h)
          continue;
        Perf p = s.perf(i);
        home.reads[r] += p.reads[r];
        home.writes[r] += p.writes[r];
        home.atomics[r] += p.atomics[r];
        home.read_bytes[r] += p.read_bytes[r];
        home.write_bytes[r] += p.write_bytes[r];
        home.atomic_bytes[r] += p.atomic_bytes[r];
      }
      same(home.reads[r], rd, "reads" + cell);
      same(home.writes[r], wr, "stores" + cell);
      same(home.atomics[r], at, "atomics" + cell);
      same(home.read_bytes[r], rd / 2 * (128 + 32), "bytes read" + cell);
      same(home.write_bytes[r], wr * 128, "bytes stored" + cell);
      same(home.atomic_bytes[r], at * 32, "bytes of atomics" + cell);

      // On the links: nothing of a partition's own traffic.
      const uint64_t far = (r != h);
      same(flow.requests, far * (rd + wr + at), "requests on links" + cell);
      same(flow.request_bytes, far * (wr * 128 + at * 32), "request bytes on links" + cell);
      same(flow.replies, far * (rd + wr + at), "replies on links" + cell);
      same(flow.reply_bytes, far * (rd / 2 * (128 + 32) + at * 32), "reply bytes on links" + cell);
      if (!far)
        continue;
      PartLinkPerf::Way out, back;
      for (uint32_t i = 0; i < w.part_slices; ++i) {
        auto a = s.perf(s.at(r, i), t.link(r, h)).req;
        auto c = s.perf(s.at(h, i), t.link(h, r)).rsp;
        out.flits += a.flits;
        out.waits += a.waits;
        back.flits += c.flits;
        back.waits += c.waits;
      }
      const uint64_t flits = rd + 4 * wr + at, answers = rd / 2 * (pieces + 1) + wr + at, all = rd + wr + at;
      same(out.flits, flits, "request flits" + cell);
      same(back.flits, answers, "reply flits" + cell);
      auto between = [&](uint64_t got, uint64_t least, uint64_t edges, const std::string& what) {
        rep.check(got >= least && got <= least + edges, what + " is " + std::to_string(got) + ", by hand " + std::to_string(least) + " to " + std::to_string(least + edges));
      };
      // A link clock slower than the slice's: a packet also waits for its edge.
      between(out.waits, flits * (req.flit_cycles() - 1), all * (req.clk_div - 1), "cycles that request flits waited" + cell);
      between(back.waits, answers * (rsp.flit_cycles() - 1), all * (rsp.clk_div - 1), "cycles that reply flits waited" + cell);
      waits += out.waits + back.waits;
    }
  }
  std::printf("counters, one packet at a time: %llu cycles, %llu cycles waited at links that are free\n", (unsigned long long)b.cycles, (unsigned long long)waits);
}

///////////////////////////////////////////////////////////////////////////////
// A partition that stops answering

// Lines per cycle that one slice hands to its links and SMs when `foreign` of
// all reads cross: a slice has one reply output for all of its links.
inline double lines_allowed(const System& s, double foreign) {
  auto t = s.topology();
  double back = foreign * (LINE_SIZE / s.links().rsp_bytes) * s.links().rsp_link(t).flit_cycles();
  double out = foreign * s.links().req_link(t).flit_cycles();
  return 1 / std::max({1.0, back, out});
}

class StopGen : public SystemGen {
public:
  bool     mixed = false;            // everybody asks everybody
  bool     misses = false;           // the pair of the sick partition asks for lines that only memory has
  uint32_t sick = 1;

  StopGen(const System& s, uint64_t seed) : system_(s), w_(s.shape()), rng_(seed), fresh_(1000000 + (seed << 24)) {}

  bool finished() const override { return true; }

  bool next(uint32_t i, Packet& p) override {
    Node n = system_.node(i);
    const bool near = (n.part == sick || n.part == FlowGen::partner(sick));
    uint32_t to = n.part;
    if (mixed)
      to = rng_() % w_.parts;
    else if (w_.parts > 2 || n.part == sick)      // of two partitions the healthy one asks itself only
      to = rng_() % 2 ? FlowGen::partner(n.part) : n.part;
    auto& h = p.a.hdr;
    h.op = RD;
    h.rqst = {n.part, SM, uint32_t(rng_() % w_.part_sms)};
    h.home = {to, n.index};
    h.smask = 15;
    bool miss = misses && near && to == sick;
    h.addr = line_at(system_, to, n.index, miss ? ++fresh_ : 2000 + rng_() % 400);
    if (miss && rng_() % 4 == 0) {   // and stores, which have to be there afterwards
      h.op = WR;
      p.a.mask = byte_mask(15, BYTES_SECTORS, 0, 0);
      p.a.data = l2_ref::initial(rng_());
    }
    return true;
  }

private:
  const System& system_;
  Shape    w_;
  Rng      rng_;
  uint64_t fresh_;
};

// Request flits per cycle and slice of one partition.
inline double mean_of(const System& s, const std::vector<Counts>& now, const std::vector<Counts>& before, uint32_t part, uint64_t cycles) {
  double x = 0;
  for (uint32_t i = 0; i < s.shape().part_slices; ++i) {
    auto c = now[s.at(part, i)] - before[s.at(part, i)];
    x += double(c.flits[XBAR] + c.flits[LINK]) / cycles / s.shape().part_slices;
  }
  return x;
}

inline void run_stopped(System& s, Report& rep, uint64_t seed) {
  Shape w = s.shape();
  if (w.parts < 2)
    return;
  for (bool silent : {false, true}) {
    rep.where = silent ? "memory of partition 1 stops" : "SMs of partition 1 take no reply";
    PartBench b(s, rep, seed);
    b.env.mem_latency = 20;
    b.env.mem_rate = 64;
    StopGen g(s, seed);
    QueueGen warm(s);
    for (uint32_t i = 0; i < s.slices(); ++i) {
      for (uint32_t n = 0; n < 400; ++n)
        warm.add(s.node(i).part, RD, line_at(s, s.node(i).part, s.node(i).index, 2000 + n), 15);
    }
    b.run(warm);
    b.run(g, 2000);

    g.misses = silent;
    (silent ? b.silent : b.deaf) = g.sick;
    b.run(g, 3000);
    auto before = b.count;
    b.run(g, 10000);
    std::printf("%s:", rep.where.c_str());
    for (uint32_t p = 0; p < w.parts; ++p) {
      double x = mean_of(s, b.count, before, p, 10000);
      std::printf(" %.3f", x);
      // Partitions that ask nothing of it share no wire, buffer or slice with
      // it: they keep what they have without it.
      bool apart = w.parts == 2 ? p != g.sick : (p != g.sick && p != FlowGen::partner(g.sick));
      double allowed = lines_allowed(s, w.parts == 2 ? 0 : 0.5);
      if (apart)
        rep.check(x >= 0.95 * allowed, "partition " + std::to_string(p) + " has nothing to do with it and falls to " + std::to_string(x) + " of " + std::to_string(allowed));
    }
    g.mixed = true;                  // now everybody runs into it
    b.run(g, 5000);
    before = b.count;
    b.run(g, 5000);
    std::printf(" flits per cycle and slice of each partition; when all ask all:");
    for (uint32_t p = 0; p < w.parts; ++p)
      std::printf(" %.3f", mean_of(s, b.count, before, p, 5000));

    // It answers again: all goes on as before, and nothing was lost.
    b.silent = b.deaf = ~0u;
    g.mixed = g.misses = false;
    b.run(g, 5000);
    before = b.count;
    b.run(g, 10000);
    std::printf("; afterwards:");
    for (uint32_t p = 0; p < w.parts; ++p) {
      double x = mean_of(s, b.count, before, p, 10000);
      double allowed = lines_allowed(s, (w.parts > 2 || p == g.sick) ? 0.5 : 0);
      std::printf(" %.3f", x);
      if (allowed == 1)
        rep.check(x >= 0.95, "partition " + std::to_string(p) + " does not come back, " + std::to_string(x));
    }
    std::printf("\n");
    QueueGen end(s);
    if (b.run(end)) {
      b.check_counters();
      Pools none;
      flush_and_compare(s, b, none);
    }
  }
}

///////////////////////////////////////////////////////////////////////////////
// How the rate begins

// Lines that SMs get when half of all reads cross, from the first cycle on, in
// windows of 10000 cycles. Counted at the SMs, so nothing that waits in a queue
// is taken for work done.
inline void run_begin(System& s, Report& rep, uint64_t seed) {
  Shape w = s.shape();
  if (w.parts < 2)
    return;
  rep.where = "lines from the first cycle on";
  constexpr uint32_t WINDOW = 10000, WINDOWS = 6;
  std::vector<Flow> flows(w.parts);
  for (auto& f : flows)
    f.foreign = 0.5;
  PartBench b(s, rep, seed);
  b.env.mem_latency = 20;
  b.env.mem_rate = 64;
  FlowGen g(s, places_of(s), flows, 1024, seed);
  QueueGen warm(s);
  for (auto& pool : g.pools()) {
    for (uint64_t l : pool)
      warm.add(packet_ref::addr_map(s.shape(), l).part, RD, l, 15);
  }
  b.run(warm);
  const double allowed = lines_allowed(s, 0.5);
  double got[WINDOWS] = {}, all = 0;
  std::printf("lines per cycle and slice at the SMs, half from others, %.3f allowed; mean (least, most of a slice) per %u cycles:", allowed, WINDOW);
  for (uint32_t k = 0; k < WINDOWS; ++k) {
    auto before = b.count;
    b.run(g, WINDOW);
    double least = 9, most = 0;
    for (uint32_t i = 0; i < s.slices(); ++i) {
      auto c = b.count[i] - before[i];
      double x = double(c.rsp[XBAR] + c.rsp[LINK]) / WINDOW;
      got[k] += x / s.slices();
      least = std::min(least, x);
      most = std::max(most, x);
    }
    all += got[k] / WINDOWS;
    std::printf(" %.3f (%.3f %.3f)", got[k], least, most);
  }
  std::printf("\n");
  if (allowed == 1) {
    rep.check(all >= 0.95, "the SMs get " + std::to_string(all) + " lines");
  }
  double later = 0;
  for (uint32_t k = 1; k < WINDOWS; ++k)
    later += got[k] / (WINDOWS - 1);
  rep.check(got[0] >= 0.95 * later, "a slow start: " + std::to_string(got[0]) + " in the first window, " + std::to_string(later) + " later");
  QueueGen none(s);
  b.run(none);
  b.check_counters();
}

///////////////////////////////////////////////////////////////////////////////
// Pushes of a fill value between partitions

// The mix with many pushes, most of them of a fill value.
class FillGen : public SystemGen {
public:
  FillGen(const System& s, const std::vector<Place>& places, const l2_ref::Golden& golden, const Pools& pools, const Mix& mix, uint64_t packets, uint64_t seed)
    : mixed_(s, places, golden, pools, mix, packets, seed), rng_(seed) {}

  uint64_t fills = 0, across = 0;

  bool finished() const override { return mixed_.finished(); }

  bool next(uint32_t i, Packet& p) override {
    if (!mixed_.next(i, p))
      return false;
    if (p.a.hdr.op == RD_PUSH && rng_() % 4) {
      p.push.ux.fill = 1;
      p.push.ux.shift = rng_() % LINE_SIZE;
      p.a.hdr.smask = rng_() % 16;
      ++fills;
      across += p.push.group.part != p.a.hdr.home.part;
    }
    return true;
  }

private:
  MixedGen mixed_;
  Rng rng_;
};

// The SMs of one partition after the other stop, then all refuse half of their
// replies: a slice whose places for these pushes are all taken holds up its
// inputs, and so the links behind them. Everything must come to an end.
inline void run_fills(System& s, Report& rep, uint64_t seed) {
  rep.where = "pushes of a fill value between partitions";
  auto places = places_of(s);
  PartBench b(s, rep, seed);
  b.env.mem_latency = 60;
  b.env.rsp_stall[XBAR] = 0.5;
  Pools pools;
  for (uint32_t i = 0; i < s.slices(); ++i)
    pools.push_back(Lines(places[i], seed + i).in_sets(2, 12));
  Mix mix = random_cases()[0].mix;     // every operation
  mix.push = 12;
  uint64_t fills = 0, across = 0;
  for (uint32_t round = 0; round < 3; ++round) {
    FillGen g(s, places, b.ledger.golden, pools, mix, 1500, seed * 100 + round);
    for (uint32_t p = 0; p < s.shape().parts && round < 2; ++p) {
      b.deaf = p;
      b.run(g, 1500);
      b.deaf = ~0u;
      b.run(g, 20);
    }
    if (!b.run(g) || !flush_and_compare(s, b, pools))
      return;
    fills += g.fills;
    across += g.across;
  }
  b.check_counters();
  rep.check(fills > 100 && (across > 100 || s.shape().parts == 1), "too few pushes of a fill value");
  std::printf("%-20s %8llu cycles, %llu pushes of a fill value, %llu for another partition than the home's\n", "fills across",
              (unsigned long long)b.cycles, (unsigned long long)fills, (unsigned long long)across);
}

inline void run_blackbox(System& s, Report& rep, uint64_t seed) {
  run_counters(s, rep, seed);
  run_stopped(s, rep, seed);
  run_begin(s, rep, seed);
  run_fills(s, rep, seed);
}

} // namespace part_blackbox
