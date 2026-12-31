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

// SimX twin of the L2 slice bench: the same cases (hw/unittest/l2_slice/
// l2_cases.h) against sim/simx/mem/l2_slice.h.
//
//   l2_slice [name=value ...] [cases ...]
//   l2_slice trace=FILE [from=RECORD] [records=N]
//
// Names: those of L2Config, and parts, part, index, seed, scale. Without a case
// all of them run on the default slice, and the random one on other shapes.

#include <mem/l2_slice.h>

#include <l2_blackbox.h>
#include <l2_cases.h>

#include <functional>
#include <map>
#include <memory>

using namespace l2_bench;
using vortex::L2Config;
using vortex::L2Slice;

namespace {

class SimxSlice : public Slice {
public:
  SimxSlice(const L2Config& config, const Shape& shape, const Node& self)
    : config_(config), shape_(shape), self_(self) { this->reset(); }

  Shape    shape() const override { return shape_; }
  Node     self() const override { return self_; }
  uint32_t mem_bytes() const override { return config_.mem_bytes; }
  uint32_t fetch_bytes() const override { return config_.fetch_bytes; }
  uint32_t sets() const override { return config_.lanes * config_.sets; }
  uint32_t ways() const override { return config_.ways; }
  uint32_t set_of(uint64_t line) const override {
    return config_.index_of(line, this->slices());
  }

  Out  eval(const In& in) override { return slice_->eval(in); }
  void tick() override { slice_->tick(); }
  void reset() override { slice_ = std::make_unique<L2Slice>(config_, shape_, self_); }
  Perf perf() const override { return slice_->perf(); }

private:
  L2Config config_;
  Shape    shape_;
  Node     self_;
  std::unique_ptr<L2Slice> slice_;
};

constexpr uint32_t ALL = ~0u;         // setups of l2_blackbox.h

struct Place { uint32_t parts = 2, part = 0, index = 0; };

SimxSlice make(const L2Config& c, const Place& p) {
  Shape w{p.parts, 16, 16, 8, 18, 12};
  return SimxSlice(c, w, {p.part, SLICE, p.index});
}

uint32_t others(Report& rep, uint64_t seed, double scale) {
  struct { const char* name; Place place; std::function<void(L2Config&)> set; } runs[] = {
    {"one partition, port of 32 B",  {1, 0, 3},  [](L2Config& c) { c.mem_bytes = 32; }},
    {"four partitions, 128 B",       {4, 2, 5},  [](L2Config& c) { c.mem_bytes = c.fetch_bytes = 128; }},
    {"port of 32 B, whole lines",    {2, 0, 3},  [](L2Config& c) { c.mem_bytes = 32; c.fetch_bytes = 128; }},
    {"tags in one cycle, one sector", {2, 1, 0}, [](L2Config& c) { c.tag_latency = 1; c.fetch_bytes = 32; }},
    {"data in one cycle",            {2, 1, 0},  [](L2Config& c) { c.data_latency = 1; c.oper_latency = 1; }},
    {"tags in three",                {2, 0, 15}, [](L2Config& c) { c.tag_latency = 3; }},
    {"interval 2",                   {2, 0, 1},  [](L2Config& c) { c.tag_interval = c.data_interval = 2; }},
    {"interval 2, 8 lanes",          {2, 0, 1},  [](L2Config& c) { c.tag_interval = c.data_interval = 2; c.lanes = 8; c.groups = 4; c.sets = 64; }},
    {"half the entries",             {2, 0, 1},  [](L2Config& c) { c.entries = 32; }},
    {"256 records",                  {2, 0, 1},  [](L2Config& c) { c.records = 256; }},
    {"tables of the least size",     {4, 3, 0},  [](L2Config& c) { c.entries = 2; c.records = 4; c.lines = 2; c.fetches = 1; c.lane_queue = 1; c.bank_queue = 2; c.slots = 8; c.ios = 1; c.blanks = 1; c.beats = 1; c.writes = 1; }},
  };
  for (auto& r : runs) {
    L2Config c;
    r.set(c);
    auto s = make(c, r.place);
    uint32_t before = rep.errors;
    run_blocked_link(s, rep, seed);
    run_behind_waiting(s, rep, seed);
    run_behind_store(s, rep, seed);
    run_blocks(s, rep, seed);
    run_few_reads(s, rep, seed);
    run_blanks(s, rep, seed);
    run_random(s, rep, seed, scale);
    l2_blackbox::run_halves(s, rep, seed);
    l2_blackbox::run(s, rep, seed, scale);
    std::printf("%s: %u errors\n", r.name, rep.errors - before);
  }
  return rep.errors;
}

// Lane and set against a division by hand. The polynomials come from the usual
// tables of primitive ones, here with their exponents, and are tested for it.
void hash(Report& rep, uint64_t seed) {
  static const std::vector<uint32_t> terms[] = {{}, {1, 0}, {2, 1, 0}, {3, 1, 0}, {4, 1, 0}, {5, 2, 0}, {6, 1, 0}, {7, 1, 0}, {8, 4, 3, 2, 0},
                                                {9, 4, 0}, {10, 3, 0}, {11, 2, 0}, {12, 6, 4, 1, 0}};
  std::mt19937_64 rng(seed);
  const uint64_t all = (uint64_t(1) << ADDR_WIDTH) - 1;
  rep.where = "hash";
  for (uint32_t bits = 1; bits <= 12; ++bits) {
    uint64_t poly = 0, x = 1;
    for (uint32_t t : terms[bits])
      poly |= uint64_t(1) << t;
    auto divide = [&](uint64_t v) {
      for (uint32_t b = 64; b-- > bits;)
        v ^= ((v >> b) & 1) ? poly << (b - bits) : 0;
      return v;
    };
    uint32_t order = 0;
    do {
      x = divide(x << 1);
      ++order;
    } while (x != 1 && order < 5000);
    rep.check(order == (1u << bits) - 1, "not a primitive polynomial of degree " + std::to_string(bits));
    for (uint32_t lanes = 1; lanes <= 16 && lanes < (1u << bits); lanes *= 2) {
      const uint32_t sets = (1u << bits) / lanes;
      for (uint32_t slices : {1u, 16u, 32u, 64u}) {
        const uint32_t slice_bits = clog2(slices);
        bool ok = true;
        for (uint32_t i = 0; i < 2000; ++i) {
          uint64_t line = rng() & all, n = line / slices % (lanes * sets), m = divide(line);
          ok &= vx_hash_l2_set(line, bits, 0, slice_bits) == n && vx_hash_l2_set(line, bits, 1, slice_bits) == m;
        }
        rep.check(ok, "a wrong lane or set with " + std::to_string(lanes) + " lanes of " + std::to_string(sets) + " sets");
      }
      // Any stride of a power of two takes every set of every lane in turn.
      for (uint32_t s = 0; s + bits <= ADDR_WIDTH; ++s) {
        uint64_t base = rng() & all & ~(((uint64_t(1) << bits) - 1) << s);
        std::vector<uint32_t> seen(lanes * sets);
        for (uint64_t i = 0; i < seen.size(); ++i) {
          ++seen.at(vx_hash_l2_set(base | (i << s), bits, 1, 5));
        }
        rep.check(std::count(seen.begin(), seen.end(), 1u) == long(seen.size()), "a stride leaves sets empty");
      }
    }
  }
  std::printf("hash: %u errors\n", rep.errors);
}

} // namespace

int main(int argc, char** argv) {
  L2Config c;
  Place place;
  uint32_t seed = 1, window = 30000, percent = 100, from = 0, records = 60000, only = ALL;
  std::string trace;
  std::map<std::string, uint32_t*> names = {
    {"lanes", &c.lanes}, {"groups", &c.groups}, {"sets", &c.sets}, {"ways", &c.ways}, {"entries", &c.entries},
    {"records", &c.records}, {"operands", &c.operands}, {"lane_queue", &c.lane_queue}, {"bank_queue", &c.bank_queue},
    {"fetches", &c.fetches}, {"lines", &c.lines}, {"beats", &c.beats}, {"slots", &c.slots}, {"forwards", &c.forwards},
    {"ios", &c.ios}, {"fences", &c.fences}, {"blanks", &c.blanks}, {"mem_bytes", &c.mem_bytes}, {"fetch_bytes", &c.fetch_bytes}, {"tag_latency", &c.tag_latency},
    {"tag_interval", &c.tag_interval}, {"data_latency", &c.data_latency}, {"data_interval", &c.data_interval},
    {"oper_latency", &c.oper_latency}, {"float_latency", &c.float_latency}, {"set_hash", &c.set_hash},
    {"parts", &place.parts}, {"part", &place.part}, {"index", &place.index},
    {"seed", &seed}, {"window", &window}, {"percent", &percent}, {"from", &from}, {"records", &records}, {"only", &only},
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
  double scale = percent / 100.0;
  auto s = make(c, place);
  std::map<std::string, std::function<void()>> all = {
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
    {"lone",    [&] { l2_blackbox::run_lone(s, rep, seed, c.records, c.entries); l2_blackbox::run_link_stopped(s, rep, seed); l2_blackbox::run_turns(s, rep, seed); l2_blackbox::run_flush_cost(s, rep, seed); }},
    {"movement", [&] { l2_blackbox::run_movement(s, rep, seed); }},
    {"hash",    [&] { hash(rep, seed); }},
    {"halves",  [&] { l2_blackbox::run_halves(s, rep, seed); }},
    {"harts",   [&] { l2_blackbox::run_harts(s, rep, seed); }},
    {"loads",   [&] { l2_blackbox::run_loads(s, rep, seed, window); }},
    {"reads_beside_stores", [&] { l2_blackbox::run_loads(s, rep, seed, window, true); }},
    {"rates",   [&] { run_rates(s, rep, seed, window); }},
    {"blank_rates", [&] { run_blank_rates(s, rep, seed, window); }},
    {"trace",   [&] { run_trace(s, rep, seed, trace, from, records); }},
    {"others",  [&] { others(rep, seed, 0.3 * scale); }},
  };
  if (cases.empty()) {
    run_all(s, rep, seed);
    hash(rep, seed);
    l2_blackbox::run_movement(s, rep, seed);
    l2_blackbox::run_halves(s, rep, seed);
    l2_blackbox::run_harts(s, rep, seed);
    l2_blackbox::run(s, rep, seed, scale);
    l2_blackbox::run_loads(s, rep, seed, window, true);
    others(rep, seed, 0.3);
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
