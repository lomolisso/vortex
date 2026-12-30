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

// The RTL slice under the cases of l2_cases.h, with SimX's slice beside it on
// the same inputs: every output of every cycle has to be the same, and all
// counters whenever nothing moves.
//
//   l2_slice [name=value ...] [cases ...]
//   l2_slice trace=FILE [from=RECORD] [records=N]
//
// Names: part, index, seed, window, percent, and simx=0 to run the RTL alone.
// Without a case all of them run.

#include "vl_simulator.h"
#include "VVX_l2_slice_top.h"

#include <mem/l2_slice.h>

#include <l2_blackbox.h>
#include <l2_cases.h>
#include <l2_set.h>

#include <functional>
#include <map>
#include <memory>

using namespace l2_bench;
using vortex::L2Config;
using vortex::L2Slice;

namespace {

constexpr uint32_t REQ_WORDS = 5;
constexpr uint32_t RSP_WORDS = 5;
constexpr uint32_t ALL = ~0u;         // setups of l2_blackbox.h

///////////////////////////////////////////////////////////////////////////////
// Ports

template <typename T, std::enable_if_t<std::is_integral<T>::value, int> = 0>
uint64_t get(const T& sig, uint32_t lo, uint32_t n) {
  return (uint64_t(sig) >> lo) & (n < 64 ? (uint64_t(1) << n) - 1 : ~uint64_t(0));
}

template <std::size_t N>
uint64_t get(const VlWide<N>& sig, uint32_t lo, uint32_t n) {
  uint64_t v = 0;
  for (uint32_t i = 0; i < n; ++i)
    v |= uint64_t((sig[(lo + i) / 32] >> ((lo + i) % 32)) & 1) << i;
  return v;
}

template <std::size_t N>
void put_bits(VlWide<N>& sig, uint32_t word, const Bits& bits) {
  for (uint32_t i = 0; i < bits.size(); ++i)
    sig[word + i] = bits[i];
}

template <std::size_t N>
void put_bytes(VlWide<N>& sig, uint32_t word, const uint8_t* bytes, uint32_t n) {
  std::memcpy(&sig[word], bytes, n);
}

template <std::size_t N>
void get_bytes(const VlWide<N>& sig, uint32_t word, uint8_t* bytes, uint32_t n) {
  std::memcpy(bytes, &sig[word], n);
}

template <std::size_t N>
Bits get_bits(const VlWide<N>& sig, uint32_t word, uint32_t n) {
  return Bits(&sig[word], &sig[word] + n);
}

///////////////////////////////////////////////////////////////////////////////

class RtlSlice {
public:
  RtlSlice(const Shape& shape, const Node& self) : t_(sim_.operator->()), shape_(shape), self_(self) {
    t_->self_part  = self.part;
    t_->self_index = self.index;
  }

  uint32_t info(uint32_t i) {
    t_->eval();
    return t_->info[i];
  }

  void reset() {
    this->drive(In{});
    ticks_ = sim_.reset(ticks_);
  }

  Out eval(const In& in) {
    this->drive(in);
    t_->eval();
    Out o;
    for (uint32_t i = 0; i < SIDES; ++i) {
      o.req_ready[i] = (t_->req_ready >> i) & 1;
      o.rsp_valid[i] = (t_->rsp_valid >> i) & 1;
      if (!o.rsp_valid[i])
        continue;
      auto& f = o.rsp[i];
      f.head  = (t_->rsp_head >> i) & 1;
      f.tail  = (t_->rsp_tail >> i) & 1;
      f.hdr   = unpack<RspHdr>(shape_, get_bits(t_->rsp_hdr, i * RSP_WORDS, RSP_WORDS));
      f.trace = get(t_->rsp_trace, i * 64, 64);
      get_bytes(t_->rsp_data, i * LINE_SIZE / 4, f.data.data(), LINE_SIZE);
    }
    o.fwd_valid = t_->fwd_valid;
    if (o.fwd_valid) {
      o.fwd.head  = t_->fwd_head;
      o.fwd.tail  = t_->fwd_tail;
      o.fwd.hdr   = unpack<ReqHdr>(shape_, get_bits(t_->fwd_hdr, 0, REQ_WORDS));
      o.fwd.trace = t_->fwd_trace;
      get_bytes(t_->fwd_data, 0, o.fwd.data.data(), SECTOR_SIZE);
    }
    o.lrsp_ready = t_->lrsp_ready;
    o.mem_req_valid = t_->mem_req_valid;
    if (o.mem_req_valid) {
      o.mem_req.head  = t_->mem_req_head;
      o.mem_req.tail  = t_->mem_req_tail;
      o.mem_req.hdr   = unpack<ReqHdr>(shape_, get_bits(t_->mem_req_hdr, 0, REQ_WORDS));
      o.mem_req.trace = t_->mem_req_trace;
      get_bytes(t_->mem_req_data, 0, o.mem_req.data.data(), LINE_SIZE);
      for (uint32_t b = 0; b < LINE_SIZE; ++b)
        o.mem_req.bytes[b] = get(t_->mem_req_bytes, b, 1);
    }
    o.mem_rsp_ready = t_->mem_rsp_ready;
    for (uint32_t l = 0; l < VX_CFG_L2_SLICE_LANES; ++l) {
      auto& c = o.commit[l];
      c.valid = get(t_->commit_valid, l, 1);
      if (!c.valid)
        continue;
      c.trace   = get(t_->commit_trace, l * 64, 64);
      c.smask   = get(t_->commit_smask, l * 8, 8);
      c.sc_fail = get(t_->commit_fail, l, 1);
    }
    return o;
  }

  void tick() { ticks_ = sim_.step(ticks_, 2); }

  uint64_t counter(uint32_t i) const { return get(t_->perf, i * 64, 64); }

private:
  void drive(const In& in) {
    t_->req_valid = in.req_valid[0] | (in.req_valid[1] << 1);
    t_->req_head  = in.req[0].head | (in.req[1].head << 1);
    t_->req_tail  = in.req[0].tail | (in.req[1].tail << 1);
    t_->rsp_ready = in.rsp_ready[0] | (in.rsp_ready[1] << 1);
    for (uint32_t i = 0; i < SIDES; ++i) {
      put_bits(t_->req_hdr, i * REQ_WORDS, pack(shape_, in.req[i].hdr));
      put_bytes(t_->req_data, i * SECTOR_SIZE / 4, in.req[i].data.data(), SECTOR_SIZE);
      t_->req_trace[2 * i]     = uint32_t(in.req[i].trace);
      t_->req_trace[2 * i + 1] = uint32_t(in.req[i].trace >> 32);
    }
    t_->fwd_ready  = in.fwd_ready;
    t_->lrsp_valid = in.lrsp_valid;
    t_->lrsp_head  = in.lrsp.head;
    t_->lrsp_tail  = in.lrsp.tail;
    t_->lrsp_trace = in.lrsp.trace;
    put_bits(t_->lrsp_hdr, 0, pack(shape_, in.lrsp.hdr));
    put_bytes(t_->lrsp_data, 0, in.lrsp.data.data(), LINE_SIZE);
    t_->mem_req_ready = in.mem_req_ready;
    t_->mem_rsp_valid = in.mem_rsp_valid;
    put_bits(t_->mem_rsp_hdr, 0, pack(shape_, in.mem_rsp.hdr));
    put_bytes(t_->mem_rsp_data, 0, in.mem_rsp.data.data(), LINE_SIZE);
  }

  vl_simulator<VVX_l2_slice_top> sim_;
  VVX_l2_slice_top* t_;
  Shape    shape_;
  Node     self_;
  uint64_t ticks_ = 0;
};

///////////////////////////////////////////////////////////////////////////////

using Named = std::vector<std::pair<std::string, uint64_t>>;

// The counters in the order of l2_perf_t.
Named list(const Perf& p, uint32_t lanes, uint32_t banks) {
  Named v;
  auto add = [&](const std::string& n, uint64_t x) { v.emplace_back(n, x); };
  auto memory = [&](const char* n, const Perf::Bank* b, uint32_t count) {
    for (uint32_t i = count; i--;) {
      add(n + std::to_string(i) + " reads", b[i].reads);
      add(n + std::to_string(i) + " writes", b[i].writes);
    }
  };
  auto classes = [&](const char* n, const uint64_t* rd, const uint64_t* wr, const uint64_t* at) {
    const uint64_t* all[] = {rd, wr, at};
    for (uint32_t k = 3; k--;) {
      for (uint32_t o = 2; o--;)
        add(std::string(n) + " of class " + std::to_string(k) + (o ? ", other partition" : ", own partition"), all[k][o]);
    }
  };
  add("cycles", p.cycles);
  for (uint32_t w = WAITS; w--;)
    add("waits " + std::to_string(w), p.wait[w]);
  memory("tags ", p.tags, lanes);
  memory("data ", p.data, banks);
  memory("operands ", p.operands, 2 * lanes);
  memory("records ", p.records, 2 * lanes);
  classes("requests", p.reads, p.writes, p.atomics);
  classes("bytes", p.read_bytes, p.write_bytes, p.atomic_bytes);
  add("forwarded flits", p.fwd_flits);
  add("hits", p.hits);
  add("misses", p.misses);
  add("memory reads", p.mem_reads);
  add("memory read bytes", p.mem_read_bytes);
  add("memory writes", p.mem_writes);
  add("memory write bytes", p.mem_write_bytes);
  return v;
}

class Lockstep : public Slice {
public:
  uint64_t compared = 0;             // cycles
  uint32_t counted = 0;              // comparisons of all counters

  Lockstep(const Shape& shape, const Node& self, Report& rep, bool simx)
    : rtl_(shape, self), shape_(shape), self_(self), rep_(rep), both_(simx) {
    uint32_t want[] = {shape.parts, shape.part_sms, shape.part_slices, shape.group, shape.smline_width(), config_.lanes,
                       config_.sets, config_.ways, config_.mem_bytes, width<ReqHdr>(shape), width<RspHdr>(shape)};
    for (uint32_t i = 0; i < 11; ++i)
      rep.check(rtl_.info(i) == want[i], "setting " + std::to_string(i) + " is " + std::to_string(rtl_.info(i)) + ", not " + std::to_string(want[i]));
  }

  Shape    shape() const override { return shape_; }
  Node     self() const override { return self_; }
  uint32_t mem_bytes() const override { return config_.mem_bytes; }
  uint32_t sets() const override { return config_.lanes * config_.sets; }
  uint32_t ways() const override { return config_.ways; }
  uint32_t set_of(uint64_t line) const override {
    return l2_ref::set_hash(line, clog2(config_.lanes)) * config_.sets + l2_ref::set_hash(line, clog2(config_.sets));
  }

  // The tags are cleared one set a cycle. Both slices go through it, so that
  // whatever takes turns stands at the same place.
  void reset() override {
    this->finish();
    rtl_.reset();
    simx_ = std::make_unique<L2Slice>(config_, shape_, self_);
    same_ = both_;
    cycle_ = moved_ = 0;
    rested_ = false;
    rest_ = {};
    for (uint32_t i = 0; i < config_.sets + 4; ++i) {
      this->eval(In{});
      this->tick();
    }
  }

  // Lets what is on its way inside settle, then looks at the counters.
  void finish() {
    if (!simx_ || !same_ || rested_)
      return;
    In in;
    in.rsp_ready[0] = in.rsp_ready[1] = in.fwd_ready = in.mem_req_ready = true;
    for (uint32_t i = 0; i < 20000 && same_ && !rested_; ++i) {
      this->eval(in);
      this->tick();
    }
    rep_.check(!same_ || rested_, "the slice does not come to rest");
  }

  Out eval(const In& in) override {
    Out r = rtl_.eval(in);
    if (same_) {
      Out s = simx_->eval(in);
      std::string what = this->differs(r, s);
      if (!what.empty()) {
        same_ = false;
        rep_.check(false, "RTL and SimX differ in cycle " + std::to_string(cycle_) + ": " + what);
      }
      ++compared;
    }
    for (uint32_t i = 0; i < SIDES; ++i) {
      if ((in.req_valid[i] && r.req_ready[i]) || (r.rsp_valid[i] && in.rsp_ready[i]))
        moved_ = cycle_;
    }
    if ((in.mem_rsp_valid && r.mem_rsp_ready) || (r.mem_req_valid && in.mem_req_ready) || (r.fwd_valid && in.fwd_ready))
      moved_ = cycle_;
    return r;
  }

  void tick() override {
    rtl_.tick();
    if (same_)
      simx_->tick();
    // SimX counts a bank's access when it starts, the RTL when it takes place:
    // they can be compared once neither has counted anything for a while.
    ++cycle_;
    if (same_ && cycle_ >= moved_ + QUIET && (cycle_ - moved_) % QUIET == 0) {
      std::pair<uint64_t, uint64_t> now = {this->sum_rtl(), sum(this->want())};
      if (now == rest_ && !rested_) {
        this->compare_counters();
        rested_ = true;
      }
      rest_ = now;
    } else if (cycle_ == moved_ + 1) {
      rested_ = false;
      rest_ = {};
    }
  }

  // Of the RTL, as far as the cases ask.
  Perf perf() const override {
    Perf p;
    uint32_t top = list(p, config_.lanes, config_.groups * SECTORS).size() - 1;
    p.cycles = rtl_.counter(top);
    for (uint32_t w = 0; w < WAITS; ++w)
      p.wait[w] = rtl_.counter(top - WAITS + w);
    auto names = list(p, config_.lanes, config_.groups * SECTORS);
    for (uint32_t i = 0; i <= top; ++i) {
      if (names[i].first == "hits")
        p.hits = rtl_.counter(top - i);
      if (names[i].first == "misses")
        p.misses = rtl_.counter(top - i);
    }
    return p;
  }

private:
  static constexpr uint64_t QUIET = 64;

  Named want() const { return list(simx_->perf(), config_.lanes, config_.groups * SECTORS); }

  // Of all that counts events: without the cycles and what is counted per cycle of waiting.
  static uint64_t sum(const Named& v) {
    uint64_t n = 0;
    for (uint32_t i = 1 + WAITS; i < v.size(); ++i)
      n += v[i].second;
    return n;
  }

  uint64_t sum_rtl() const {
    uint64_t n = 0;
    for (uint32_t i = this->want().size() - 1 - WAITS; i--;)
      n += rtl_.counter(i);
    return n;
  }

  void compare_counters() {
    auto want = this->want();
    for (uint32_t i = 0; i < want.size(); ++i) {
      uint64_t got = rtl_.counter(want.size() - 1 - i);
      if (got == want[i].second)
        continue;
      rep_.check(false, "counter \"" + want[i].first + "\" is " + std::to_string(got) + " in the RTL, " + std::to_string(want[i].second)
                          + " in SimX, cycle " + std::to_string(cycle_));
      same_ = false;
    }
    ++counted;
  }

  static std::string text(const std::vector<uint64_t>& v) {
    std::string s;
    char b[24];
    for (uint64_t x : v) {
      std::snprintf(b, sizeof(b), "%llx ", (unsigned long long)x);
      s += b;
    }
    return s;
  }

  template <typename H>
  bool header(const char* what, const H& r, const H& s, std::string& out) const {
    auto a = values(shape_, r), b = values(shape_, s);
    if (a == b)
      return true;
    out += std::string(what) + " header " + text(a) + "and " + text(b) + "; ";
    return false;
  }

  std::string differs(const Out& r, const Out& s) const {
    std::string d;
    auto bit = [&](const std::string& what, bool a, bool b) {
      if (a != b)
        d += what + " " + std::to_string(a) + " and " + std::to_string(b) + "; ";
      return a && b;
    };
    auto same = [&](const std::string& what, bool ok) {
      if (!ok)
        d += what + "; ";
    };
    auto number = [&](const std::string& what, uint64_t a, uint64_t b) {
      if (a != b)
        d += what + " " + std::to_string(a) + " and " + std::to_string(b) + "; ";
    };
    for (uint32_t l = 0; l < config_.lanes; ++l) {
      std::string lane = "commit of lane " + std::to_string(l);
      if (bit(lane, r.commit[l].valid, s.commit[l].valid)) {
        number(lane + ", request", r.commit[l].trace, s.commit[l].trace);
        number(lane + ", sectors", r.commit[l].smask, s.commit[l].smask);
        number(lane + ", failure", r.commit[l].sc_fail, s.commit[l].sc_fail);
      } else if (r.commit[l].valid || s.commit[l].valid) {
        d += "request " + std::to_string(r.commit[l].valid ? r.commit[l].trace : s.commit[l].trace) + "; ";
      }
    }
    for (uint32_t i = 0; i < SIDES; ++i) {
      std::string side = i == XBAR ? "crossbar" : "link";
      bit("ready to the " + side, r.req_ready[i], s.req_ready[i]);
      if (bit("reply to the " + side, r.rsp_valid[i], s.rsp_valid[i])) {
        const auto &a = r.rsp[i], &b = s.rsp[i];
        number("reply's request", a.trace, b.trace);
        same("reply's head or tail", a.head == b.head && a.tail == b.tail);
        header("reply", a.hdr, b.hdr, d);
        for (uint32_t k = 0; k < SECTORS; ++k) {
          if (b.hdr.op != ACK && ((b.hdr.smask >> k) & 1))
            same("data of reply " + std::to_string(b.trace) + " in sector " + std::to_string(k),
                 std::memcmp(&a.data[k * SECTOR_SIZE], &b.data[k * SECTOR_SIZE], SECTOR_SIZE) == 0);
        }
      }
    }
    if (bit("forwarded flit", r.fwd_valid, s.fwd_valid))
      same("forwarded flit differs", r.fwd == s.fwd);
    bit("ready for other partitions' replies", r.lrsp_ready, s.lrsp_ready);
    if (bit("memory request", r.mem_req_valid, s.mem_req_valid)) {
      const auto &a = r.mem_req, &b = s.mem_req;
      header("memory request", a.hdr, b.hdr, d);
      number("memory request's trace", a.trace, b.trace);
      same("memory request's head or tail", a.head == b.head && a.tail == b.tail);
      if (b.hdr.op == WR) {
        same("bytes enabled to memory", a.bytes == b.bytes);
        bool ok = true;
        for (uint32_t k = 0; k < LINE_SIZE; ++k)
          ok &= !b.bytes[k] || a.data[k] == b.data[k];
        same("data to memory", ok);
      }
    }
    bit("ready for memory", r.mem_rsp_ready, s.mem_rsp_ready);
    return d;
  }

  RtlSlice rtl_;
  std::unique_ptr<L2Slice> simx_;
  L2Config config_;                  // the RTL's, from the same configuration
  Shape    shape_;
  Node     self_;
  Report&  rep_;
  bool     both_, same_ = false;
  uint64_t cycle_ = 0, moved_ = 0;
  std::pair<uint64_t, uint64_t> rest_;
  bool     rested_ = false;
};

} // namespace

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Shape w;
  w.parts       = VX_CFG_NUM_PARTITIONS;
  w.group       = std::max(1, VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE) * VX_CFG_SOCKET_SIZE;
  w.part_sms    = VX_CFG_NUM_CLUSTERS * w.group / w.parts;
  w.part_slices = VX_CFG_NUM_SLICES / w.parts;
  w.lmem_log    = VX_CFG_LMEM_LOG_SIZE;
  w.tag_width   = 12;

  uint32_t part = 0, index = 0, seed = 1, window = 10000, percent = 100, simx = 1, from = 0, records = 60000, only = ALL;
  std::string trace;
  std::map<std::string, uint32_t*> names = {
    {"part", &part}, {"index", &index}, {"seed", &seed}, {"window", &window}, {"percent", &percent}, {"simx", &simx},
    {"from", &from}, {"records", &records}, {"only", &only},
  };
  std::vector<std::string> cases;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto at = a.find('=');
    if (at == std::string::npos) {
      cases.push_back(a);
    } else if (a.substr(0, at) == "trace") {
      trace = a.substr(at + 1);
      cases.push_back("trace");
    } else if (names.count(a.substr(0, at))) {
      *names[a.substr(0, at)] = std::stoul(a.substr(at + 1));
    } else {
      std::printf("unknown name in %s\n", argv[i]);
      return 2;
    }
  }

  Report rep;
  rep.where = "settings";
  double scale = percent / 100.0;
  Lockstep s(w, {part % w.parts, SLICE, index % w.part_slices}, rep, simx);
  std::printf("l2_slice: %u partition(s) of %u SMs and %u slices, %u lanes, memory port of %u B, tags %u/%u, data %u/%u cycles\n",
              w.parts, w.part_sms, w.part_slices, VX_CFG_L2_SLICE_LANES, s.mem_bytes(), VX_CFG_L2_SLICE_TAG_LATENCY,
              VX_CFG_L2_SLICE_TAG_INTERVAL, VX_CFG_L2_SLICE_DATA_LATENCY, VX_CFG_L2_SLICE_DATA_INTERVAL);
  std::vector<std::pair<std::string, std::function<void()>>> all = {
    {"latency", [&] { run_latency(s, rep); }},
    {"locks",   [&] { run_locks(s, rep, seed); }},
    {"link",    [&] { run_blocked_link(s, rep, seed); }},
    {"waiting", [&] { run_behind_waiting(s, rep, seed); run_behind_store(s, rep, seed); }},
    {"victim",  [&] { run_victim_again(s, rep, seed); }},
    {"reads",   [&] { run_few_reads(s, rep, seed); }},
    {"io",      [&] { run_many_io(s, rep, seed); }},
    {"random",  [&] { run_random(s, rep, seed, scale); }},
    {"outside", [&] { l2_blackbox::run(s, rep, seed, scale, only == ALL ? -1 : int(only)); }},
    {"lone",    [&] { l2_blackbox::run_lone(s, rep, seed, VX_CFG_L2_SLICE_RECORDS, VX_CFG_L2_SLICE_ENTRIES); l2_blackbox::run_link_stopped(s, rep, seed); l2_blackbox::run_flush_cost(s, rep, seed); }},
    {"loads",   [&] { l2_blackbox::run_loads(s, rep, seed, window); }},
    {"reads_beside_stores", [&] { l2_blackbox::run_loads(s, rep, seed, window, true); }},
    {"rates",   [&] { run_rates(s, rep, seed, window); }},
    {"trace",   [&] { run_trace(s, rep, seed, trace, from, records); }},
  };
  for (auto& name : cases) {
    if (std::none_of(all.begin(), all.end(), [&](auto& c) { return c.first == name; })) {
      std::printf("unknown case %s\n", name.c_str());
      return 2;
    }
  }
  for (auto& c : all) {
    if ((cases.empty() && c.first != "trace" && c.first != "reads_beside_stores") || std::count(cases.begin(), cases.end(), c.first))
      c.second();
  }
  s.finish();
  std::printf("%s: %llu checks, %u errors; %llu cycles equal to SimX, all counters %u times\n", rep.errors ? "FAILED" : "PASSED",
              (unsigned long long)rep.checks, rep.errors, (unsigned long long)s.compared, s.counted);
  return rep.errors != 0;
}
