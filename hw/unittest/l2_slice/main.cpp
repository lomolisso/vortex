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

#include "VVX_l2_slice_top.h"

#include <mem/l2_slice.h>

#include <l2_blackbox.h>
#include <l2_cases.h>
#include <l2_lockstep.h>

#include <functional>
#include <map>
#include <memory>

using namespace l2_bench;
using vortex::L2Config;
using vortex::L2Slice;

namespace {

constexpr uint32_t ALL = ~0u;         // setups of l2_blackbox.h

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
  uint32_t fetch_bytes() const override { return config_.fetch_bytes; }
  uint32_t sets() const override { return config_.lanes * config_.sets; }
  uint32_t ways() const override { return config_.ways; }
  uint32_t set_of(uint64_t line) const override {
    return config_.index_of(line, this->slices());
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
      std::string what = differs(shape_, config_.lanes, r, s);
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
    Perf p(shape_.parts);
    uint32_t top = list(p, config_.lanes, config_.groups * SECTORS, shape_.parts).size() - 1;
    p.cycles = rtl_.counter(top);
    for (uint32_t w = 0; w < WAITS; ++w)
      p.wait[w] = rtl_.counter(top - WAITS + w);
    auto names = list(p, config_.lanes, config_.groups * SECTORS, shape_.parts);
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

  Named want() const { return list(simx_->perf(), config_.lanes, config_.groups * SECTORS, shape_.parts); }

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

  RtlSlice<VVX_l2_slice_top> rtl_;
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
    {"locks",   [&] { run_locks(s, rep, seed); run_next_program(s, rep, seed); }},
    {"flush",   [&] { run_flush_again(s, rep, seed); }},
    {"link",    [&] { run_blocked_link(s, rep, seed); }},
    {"waiting", [&] { run_behind_waiting(s, rep, seed); run_behind_store(s, rep, seed); run_blocks(s, rep, seed); }},
    {"victim",  [&] { run_victim_again(s, rep, seed); }},
    {"reads",   [&] { run_few_reads(s, rep, seed); }},
    {"io",      [&] { run_many_io(s, rep, seed); }},
    {"blanks",  [&] { run_blanks(s, rep, seed); }},
    {"random",  [&] { run_random(s, rep, seed, scale); }},
    {"outside", [&] { l2_blackbox::run(s, rep, seed, scale, only == ALL ? -1 : int(only)); }},
    {"lone",    [&] { l2_blackbox::run_lone(s, rep, seed, VX_CFG_L2_SLICE_RECORDS, VX_CFG_L2_SLICE_ENTRIES); l2_blackbox::run_link_stopped(s, rep, seed); l2_blackbox::run_turns(s, rep, seed); l2_blackbox::run_flush_cost(s, rep, seed); }},
    {"halves",  [&] { l2_blackbox::run_halves(s, rep, seed); }},
    {"harts",   [&] { l2_blackbox::run_harts(s, rep, seed); }},
    {"loads",   [&] { l2_blackbox::run_loads(s, rep, seed, window); }},
    {"reads_beside_stores", [&] { l2_blackbox::run_loads(s, rep, seed, window, true); }},
    {"rates",   [&] { run_rates(s, rep, seed, window); }},
    {"blank_rates", [&] { run_blank_rates(s, rep, seed, window); }},
    {"trace",   [&] { run_trace(s, rep, seed, trace, from, records); }},
  };
  for (auto& name : cases) {
    if (std::none_of(all.begin(), all.end(), [&](auto& c) { return c.first == name; })) {
      std::printf("unknown case %s\n", name.c_str());
      return 2;
    }
  }
  for (auto& c : all) {
    if ((cases.empty() && c.first != "trace") || std::count(cases.begin(), cases.end(), c.first))
      c.second();
  }
  s.finish();
  std::printf("%s: %llu checks, %u errors; %llu cycles equal to SimX, all counters %u times\n", rep.errors ? "FAILED" : "PASSED",
              (unsigned long long)rep.checks, rep.errors, (unsigned long long)s.compared, s.counted);
  return rep.errors != 0;
}
