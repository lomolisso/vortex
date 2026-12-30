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

// The RTL slices and links under the cases of part_cases.h, with SimX's beside
// them on the same inputs: every output of every slice has to be the same in
// every cycle, and all counters whenever nothing moves. Slice and links of the
// RTL are one model, taken once per slice of the GPU.
//
//   part_link [name=value ...] [cases ...]
//
// Names: seed, window, percent, and simx=0 to run the RTL alone. The partitions
// and the links are those of the configuration. Without a case all of them run.

#include "VVX_part_slice_top.h"

#include <part_blackbox.h>
#include <l2_lockstep.h>

#include <functional>
#include <map>
#include <memory>

using namespace part_bench;

namespace {

// A slice with its ends of the links.
class Box : public RtlSlice<VVX_part_slice_top, true> {
public:
  Box(const Shape& shape, const Node& self) : RtlSlice(shape, self), words_((this->setting(8) + 31) / 32) {}

  uint32_t setting(uint32_t i) {
    t_->eval();
    return t_->setting[i];
  }

  void eval() { t_->eval(); }

  // What the other end sends; true if it was something else before.
  bool connect(uint32_t link, const Box& far, uint32_t far_link) {
    const uint32_t* from = &far.t_->link_out[far_link * words_];
    uint32_t* to = &t_->link_in[link * words_];
    if (std::equal(from, from + words_, to))
      return false;
    std::copy_n(from, words_, to);
    return true;
  }

  uint64_t part_counter(uint32_t i) const { return get(t_->part_perf, i * 64, 64); }

private:
  uint32_t words_;                   // of a link's wires in one direction
};

// The links' counters of one slice in the order of part_perf_t.
Named list(const std::vector<PartLinkPerf>& links, const std::vector<PartFlow>& flows, uint32_t parts) {
  Named v;
  for (uint32_t k = links.size(); k--;) {
    std::string n = "link " + std::to_string(k);
    for (auto way : {&links[k].req, &links[k].rsp}) {
      n += (way == &links[k].req) ? ", requests" : ", replies";
      v.emplace_back(n + ": flits", way->flits);
      v.emplace_back(n + ": bytes", way->bytes);
      v.emplace_back(n + ": waits", way->waits);
    }
  }
  for (uint32_t i = parts * parts; i--;) {
    std::string n = "partition " + std::to_string(i / parts) + " to " + std::to_string(i % parts) + ": ";
    v.emplace_back(n + "requests", flows[i].requests);
    v.emplace_back(n + "bytes of requests", flows[i].request_bytes);
    v.emplace_back(n + "replies", flows[i].replies);
    v.emplace_back(n + "bytes of replies", flows[i].reply_bytes);
  }
  return v;
}

class Lockstep : public System {
public:
  uint64_t compared = 0;             // cycles
  uint32_t counted = 0;              // comparisons of all counters

  Lockstep(const Shape& shape, Report& rep, bool simx)
    : shape_(shape), rep_(rep), both_(simx), simx_(shape, config_, link_config_), simx_out_(this->slices()) {
    for (uint32_t i = 0; i < this->slices(); ++i)
      boxes_.push_back(std::make_unique<Box>(shape, this->node(i)));
    this->settings();
  }

  Shape    shape() const override { return shape_; }
  L2Config slice() const override { return config_; }
  PartLinkConfig links() const override { return link_config_; }

  void reset() override {
    this->finish();
    for (auto& b : boxes_)
      b->reset();
    simx_.reset();
    same_ = both_;
    cycle_ = moved_ = 0;
    rested_ = false;
    rest_ = 0;
    std::vector<Out> out(this->slices());
    for (uint32_t i = 0; i < config_.sets + 4; ++i) {      // the tags are cleared one set a cycle
      std::vector<In> in(this->slices());
      this->eval(in, out);
      this->tick();
    }
  }

  void eval(std::vector<In>& in, std::vector<Out>& out) override {
    for (uint32_t i = 0; i < boxes_.size(); ++i)
      boxes_[i]->drive(in[i]);
    // A wire without flops passes a cycle's credits and flits on in that cycle.
    uint32_t passes = 0;
    for (bool changed = true; changed; ++passes) {
      for (auto& b : boxes_)
        b->eval();
      changed = false;
      for (uint32_t i = 0; i < boxes_.size(); ++i) {
        for (uint32_t k = 0; k < this->topology().links(); ++k) {
          auto end = this->topology().far(this->node(i).part, k);
          changed |= boxes_[i]->connect(k, *boxes_[this->at(end.part, this->node(i).index)], end.link);
        }
      }
      if (passes > 4) {
        rep_.check(false, "the links do not settle within a cycle");
        break;
      }
    }
    for (uint32_t i = 0; i < boxes_.size(); ++i)
      out[i] = boxes_[i]->read();
    if (same_) {
      simx_.eval(in, simx_out_);
      for (uint32_t i = 0; i < boxes_.size(); ++i) {
        std::string what = differs(shape_, config_.lanes, out[i], simx_out_[i]);
        if (!what.empty()) {
          same_ = false;
          rep_.check(false, "RTL and SimX differ in cycle " + std::to_string(cycle_) + " at " + this->name(i) + ": " + what);
        }
      }
      ++compared;
    }
    for (uint32_t i = 0; i < boxes_.size(); ++i) {
      const auto& o = out[i];
      if ((in[i].req_valid[XBAR] && o.req_ready[XBAR]) || o.rsp_valid[XBAR] || o.rsp_valid[LINK] || o.fwd_valid || o.mem_req_valid || in[i].mem_rsp_valid)
        moved_ = cycle_;
    }
  }

  void tick() override {
    for (auto& b : boxes_)
      b->tick();
    if (same_)
      simx_.tick();
    // SimX counts some events when they start, the RTL when they take place.
    ++cycle_;
    if (same_ && cycle_ >= moved_ + QUIET && (cycle_ - moved_) % QUIET == 0) {
      uint64_t now = this->sum();
      if (now == rest_ && !rested_) {
        this->compare_counters();
        rested_ = true;
      }
      rest_ = now;
    } else if (cycle_ == moved_ + 1) {
      rested_ = false;
      rest_ = 0;
    }
  }

  // Lets what is on its way settle, then looks at the counters.
  void finish() {
    if (!same_ || rested_ || cycle_ == 0)
      return;
    std::vector<Out> out(this->slices());
    for (uint32_t c = 0; c < 20000 && same_ && !rested_; ++c) {
      std::vector<In> in(this->slices());
      for (auto& i : in)
        i.rsp_ready[XBAR] = i.mem_req_ready = true;
      this->eval(in, out);
      this->tick();
    }
    rep_.check(!same_ || rested_, "the slices do not come to rest");
  }

  // Of the RTL.
  Perf perf(uint32_t i) const override {
    Perf p(shape_.parts);
    std::vector<uint64_t>* requests[] = {&p.reads, &p.writes, &p.atomics};
    std::vector<uint64_t>* bytes[] = {&p.read_bytes, &p.write_bytes, &p.atomic_bytes};
    auto names = this->slice_counters(i);
    for (uint32_t c = 0; c < names.size(); ++c) {
      uint32_t k, part;
      char what[16];
      if (std::sscanf(names[c].first.c_str(), "%15s of class %u from partition %u", what, &k, &part) == 3)
        (*(what[0] == 'r' ? requests : bytes)[k])[part] = boxes_[i]->counter(names.size() - 1 - c);
    }
    return p;
  }

  PartLinkPerf perf(uint32_t i, uint32_t link) const override {
    PartLinkPerf p;
    uint32_t at = this->top() - 6 * (this->topology().links() - 1 - link);
    for (auto way : {&p.req, &p.rsp}) {
      way->flits = boxes_[i]->part_counter(at--);
      way->bytes = boxes_[i]->part_counter(at--);
      way->waits = boxes_[i]->part_counter(at--);
    }
    return p;
  }

  PartFlow flow(uint32_t i, uint32_t requester, uint32_t home) const override {
    uint32_t at = 4 * (requester * shape_.parts + home);
    return {boxes_[i]->part_counter(at + 3), boxes_[i]->part_counter(at + 2), boxes_[i]->part_counter(at + 1), boxes_[i]->part_counter(at)};
  }

  bool reports() const override { return both_; }
  std::vector<PartPort::Foreign> foreign() override { return simx_.foreign(); }

private:
  static constexpr uint64_t QUIET = 64;

  uint32_t top() const { return 6 * this->topology().links() + 4 * shape_.parts * shape_.parts - 1; }

  std::string name(uint32_t i) const { return "slice " + std::to_string(this->node(i).index) + " of partition " + std::to_string(this->node(i).part); }

  void settings() {
    auto req = link_config_.req_link(this->topology()), rsp = link_config_.rsp_link(this->topology());
    uint32_t info[] = {shape_.parts, shape_.part_sms, shape_.part_slices, shape_.group, shape_.smline_width(), config_.lanes,
                       config_.sets, config_.ways, config_.mem_bytes, width<ReqHdr>(shape_), width<RspHdr>(shape_)};
    uint32_t want[] = {uint32_t(req.credits[0]), uint32_t(req.ser), uint32_t(req.stages), uint32_t(rsp.credits[0]), uint32_t(rsp.ser),
                       uint32_t(rsp.stages), link_config_.rsp_bytes, this->topology().links()};
    for (uint32_t i = 0; i < std::size(info); ++i)
      rep_.check(boxes_[0]->info(i) == info[i], "setting " + std::to_string(i) + " is " + std::to_string(boxes_[0]->info(i)) + ", not " + std::to_string(info[i]));
    for (uint32_t i = 0; i < std::size(want); ++i)
      rep_.check(boxes_[0]->setting(i) == want[i], "link setting " + std::to_string(i) + " is " + std::to_string(boxes_[0]->setting(i)) + ", not " + std::to_string(want[i]));
    std::printf("part_link: %u partitions of %u SMs and %u slices; requests %u credits, serialised %u, %u stages; replies %u B, %u credits, serialised %u, %u stages; "
                "%u bits per direction of a link in the simulation\n", shape_.parts, shape_.part_sms, shape_.part_slices, want[0], want[1], want[2], want[6], want[3], want[4], want[5],
                boxes_[0]->setting(8));
  }

  Named slice_counters(uint32_t i) const { return l2_bench::list(simx_.perf(i), config_.lanes, config_.groups * SECTORS, shape_.parts); }

  Named link_counters(uint32_t i) const {
    std::vector<PartLinkPerf> links;
    std::vector<PartFlow> flows;
    for (uint32_t k = 0; k < this->topology().links(); ++k)
      links.push_back(simx_.perf(i, k));
    for (uint32_t f = 0; f < shape_.parts * shape_.parts; ++f)
      flows.push_back(simx_.flow(i, f / shape_.parts, f % shape_.parts));
    return list(links, flows, shape_.parts);
  }

  // Of all that counts events, not cycles.
  uint64_t sum() const {
    uint64_t n = 0;
    for (uint32_t i = 0; i < boxes_.size(); ++i) {
      auto v = this->slice_counters(i);
      for (uint32_t c = 1 + WAITS; c < v.size(); ++c)
        n += v[c].second + boxes_[i]->counter(v.size() - 1 - c);
    }
    return n;
  }

  void compare_counters() {
    for (uint32_t i = 0; i < boxes_.size(); ++i) {
      for (bool of_links : {false, true}) {
        auto want = of_links ? this->link_counters(i) : this->slice_counters(i);
        for (uint32_t c = 0; c < want.size(); ++c) {
          uint32_t at = want.size() - 1 - c;
          uint64_t got = of_links ? boxes_[i]->part_counter(at) : boxes_[i]->counter(at);
          if (got == want[c].second)
            continue;
          rep_.check(false, this->name(i) + ": counter \"" + want[c].first + "\" is " + std::to_string(got) + " in the RTL, " + std::to_string(want[c].second)
                              + " in SimX, cycle " + std::to_string(cycle_));
          same_ = false;
        }
      }
    }
    ++counted;
  }

  Shape    shape_;
  Report&  rep_;
  bool     both_;
  L2Config config_;                  // the RTL's, from the same configuration
  PartLinkConfig link_config_;
  SimxSystem simx_;
  std::vector<Out> simx_out_;
  std::vector<std::unique_ptr<Box>> boxes_;
  bool     same_ = false, rested_ = false;
  uint64_t cycle_ = 0, moved_ = 0, rest_ = 0;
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

  uint32_t seed = 1, window = 10000, percent = 100, simx = 1;
  std::map<std::string, uint32_t*> names = {{"seed", &seed}, {"window", &window}, {"percent", &percent}, {"simx", &simx}};
  std::vector<std::string> cases;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto at = a.find('=');
    if (at == std::string::npos) {
      cases.push_back(a);
    } else if (names.count(a.substr(0, at))) {
      *names[a.substr(0, at)] = std::stoul(a.substr(at + 1));
    } else {
      std::printf("unknown name in %s\n", argv[i]);
      return 2;
    }
  }

  Report rep;
  rep.where = "settings";
  Lockstep s(w, rep, simx);
  std::vector<std::pair<std::string, std::function<void()>>> all = {
    {"latency", [&] { run_latency(s, rep); }},
    {"message", [&] { run_message(s, rep, seed); }},
    {"outside", [&] { part_blackbox::run_blackbox(s, rep, seed); }},
    {"random",  [&] { run_random(s, rep, seed, percent / 100.0); }},
    {"rates",   [&] { run_rates(s, rep, seed, window); }},
  };
  for (auto& name : cases) {
    if (std::none_of(all.begin(), all.end(), [&](auto& c) { return c.first == name; })) {
      std::printf("unknown case %s\n", name.c_str());
      return 2;
    }
  }
  for (auto& c : all) {
    if (cases.empty() || std::count(cases.begin(), cases.end(), c.first))
      c.second();
  }
  s.finish();
  std::printf("%s: %llu checks, %u errors; %llu cycles equal to SimX, all counters %u times\n", rep.errors ? "FAILED" : "PASSED",
              (unsigned long long)rep.checks, rep.errors, (unsigned long long)s.compared, s.counted);
  return rep.errors != 0;
}
