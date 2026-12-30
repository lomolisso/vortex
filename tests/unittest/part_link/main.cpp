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

// SimX twin of the partition link bench: the same cases (hw/unittest/part_link/
// part_cases.h) on the L2 slices and links of sim/simx/mem.
//
//   part_link [name=value ...] [cases ...]
//
// Without a case all of them run for two and four partitions, and the rates
// and the random case on other links.

#include <part_blackbox.h>

#include <functional>
#include <map>

using namespace part_bench;

namespace {

SimxSystem make(uint32_t parts, uint32_t slices, const PartLinkConfig& links, const L2Config& slice = {}) {
  return SimxSystem(Shape{parts, 16, slices, 8, 18, 12}, slice, links);
}

void run_all(System& s, Report& rep, uint64_t seed, double scale) {
  run_latency(s, rep);
  run_rates(s, rep, seed);
  run_message(s, rep, seed);
  part_blackbox::run_blackbox(s, rep, seed);
  run_random(s, rep, seed, scale);
}

// Links of other widths, clocks and lengths.
void others(Report& rep, uint64_t seed, uint32_t window, double scale) {
  using Way = PartLinkConfig::Way;
  // The rate of one slice varies with the homes it drew in the window. With
  // narrow replies between four partitions one sigma is 2.4 % in 10000 cycles, at
  // any time of a run, and 1.1 % in 40000, around a mean of 0.99 of the limit or
  // more: that row, where the least of 16 slices has to reach 0.95, is longer.
  struct { const char* name; uint32_t parts; Way req, rsp; uint32_t bytes, windows = 1; } runs[] = {
    // name                          parts  ser div mul stages credits
    {"no flops on the wires",          2,  {1, 1, 1, 0, 0}, {1, 1, 1, 0, 0}, 128},
    {"no flops on the wires",          4,  {1, 1, 1, 0, 0}, {1, 1, 1, 0, 0}, 128},
    {"one flop",                       2,  {1, 1, 1, 1, 0}, {1, 1, 1, 1, 0}, 128},
    {"seven flops",                    2,  {1, 1, 1, 7, 0}, {1, 1, 1, 7, 0}, 128},
    {"seven flops",                    4,  {1, 1, 1, 7, 0}, {1, 1, 1, 7, 0}, 128},
    {"half the wires",                 2,  {2, 1, 1, 3, 0}, {2, 1, 1, 3, 0}, 128},
    {"half the wires",                 4,  {2, 1, 1, 3, 0}, {2, 1, 1, 3, 0}, 128},
    {"a quarter of the wires",         2,  {4, 1, 1, 3, 0}, {4, 1, 1, 3, 0}, 128},
    {"half the clock",                 2,  {1, 2, 1, 1, 0}, {1, 2, 1, 1, 0}, 128},
    {"twice the clock, half as wide",  2,  {2, 1, 2, 6, 0}, {2, 1, 2, 6, 0}, 128},
    {"replies in blocks of 64 B",      2,  {1, 1, 1, 3, 0}, {1, 1, 1, 3, 0}, 64},
    {"replies in sectors",             4,  {1, 1, 1, 3, 0}, {1, 1, 1, 3, 0}, 32, 4},
    {"sectors on a quarter",           2,  {4, 1, 1, 3, 0}, {4, 1, 1, 1, 0}, 32},
    {"the least buffer",               2,  {1, 1, 1, 3, 8}, {1, 1, 1, 3, 1}, 128},
  };
  for (auto& r : runs) {
    PartLinkConfig c;
    c.req = r.req;
    c.rsp = r.rsp;
    c.rsp_bytes = r.bytes;
    auto s = make(r.parts, 4, c);
    uint32_t before = rep.errors;
    std::printf("---- %s, %u partitions\n", r.name, r.parts);
    run_latency(s, rep);
    bool full = (r.req.credits == 0 && r.rsp.credits == 0);
    if (full)                        // fewer credits than the round trip are slower by design
      run_rates(s, rep, seed, window * r.windows);
    run_message(s, rep, seed);
    if (full)
      part_blackbox::run_blackbox(s, rep, seed);
    else
      part_blackbox::run_counters(s, rep, seed);
    run_random(s, rep, seed, scale);
    std::printf("%s, %u partitions: %u errors%s\n", r.name, r.parts, rep.errors - before, full ? "" : ", rates not compared");
  }
}

} // namespace

int main(int argc, char** argv) {
  PartLinkConfig c;
  L2Config l2;
  uint32_t parts = 2, slices = 4, seed = 1, window = 10000, percent = 100;
  std::map<std::string, uint32_t*> names = {
    {"parts", &parts}, {"slices", &slices}, {"seed", &seed}, {"window", &window}, {"percent", &percent}, {"rsp_bytes", &c.rsp_bytes},
    {"req_ser", &c.req.ser}, {"req_div", &c.req.clk_div}, {"req_mul", &c.req.clk_mul}, {"req_stages", &c.req.stages}, {"req_credits", &c.req.credits},
    {"rsp_ser", &c.rsp.ser}, {"rsp_div", &c.rsp.clk_div}, {"rsp_mul", &c.rsp.clk_mul}, {"rsp_stages", &c.rsp.stages}, {"rsp_credits", &c.rsp.credits},
    {"forwards", &l2.forwards}, {"slots", &l2.slots},
  };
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
  for (auto l : {c.req_link(PartTopology{parts}), c.rsp_link(PartTopology{parts})}) {
    if (l.refused()) {
      std::printf("no such link: %s\n", l.refused());
      return 2;
    }
  }

  Report rep;
  double scale = percent / 100.0;
  auto s = make(parts, slices, c, l2);
  std::map<std::string, std::function<void()>> all = {
    {"latency", [&] { run_latency(s, rep); }},
    {"rates",   [&] { run_rates(s, rep, seed, window); }},
    {"message", [&] { run_message(s, rep, seed); }},
    {"outside", [&] { part_blackbox::run_blackbox(s, rep, seed); }},
    {"random",  [&] { run_random(s, rep, seed, scale); }},
    {"others",  [&] { others(rep, seed, window, 0.2 * scale); }},
  };
  if (cases.empty()) {
    for (uint32_t p : {2, 4}) {
      std::printf("---- %u partitions\n", p);
      auto t = make(p, slices, c);
      run_all(t, rep, seed, 0.5 * scale);
    }
    others(rep, seed, window, 0.1 * scale);
  }
  for (auto& name : cases) {
    if (!all.count(name)) {
      std::printf("unknown case %s\n", name.c_str());
      return 2;
    }
    all[name]();
  }
  std::printf("%s: %llu checks, %u errors\n", rep.errors ? "FAILED" : "PASSED", (unsigned long long)rep.checks, rep.errors);
  return rep.errors != 0;
}
