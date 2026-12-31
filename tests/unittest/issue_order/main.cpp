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

// SimX twin of hw/unittest/issue_credit for the collectors: Operands, one per
// issue slice, takes instructions in issue order and hands them to the units.
// Nothing is lost, each warp keeps its order, a uop sequence is never
// interleaved at its unit, and a paused sequence holds no other unit's work.

#include "operands.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <vector>

using namespace vortex;

constexpr uint32_t UNITS = (uint32_t)FUType::Count;
constexpr uint32_t WARPS = PER_ISSUE_WARPS;

// Instructions a unit's dispatch queue holds.
static uint32_t queue_of(uint32_t unit) {
  if (unit == (uint32_t)FUType::SFU) return VX_CFG_SFU_DISPATCH_QUEUE_SIZE;
#ifdef VX_CFG_EXT_TCU_ENABLE
  if (unit == (uint32_t)FUType::TCU) return VX_CFG_TCU_DISPATCH_QUEUE_SIZE;
#endif
  return VX_CFG_DISPATCH_QUEUE_SIZE;
}

struct Op {
  uint32_t unit;
  bool first, last;
  bool conflict = false;  // all three operands from one register bank
  uint32_t pause = 0;     // cycles the warp waits before it offers the instruction
};

struct Accept {
  uint32_t warp;
  Op op;
  uint64_t issued, cycle;
};

static uint32_t errors = 0;
static uint64_t checks = 0;
static void check(bool ok, const char* what, uint64_t a = 0, uint64_t b = 0) {
  ++checks;
  if (!ok && ++errors <= 20)
    std::printf("ERROR: %s (%lu, %lu)\n", what, a, b);
}

using Streams = std::vector<std::vector<Op>>;

static std::size_t size_of(const Streams& s) {
  std::size_t n = 0;
  for (auto& w : s) n += w.size();
  return n;
}

static void sequence(std::vector<Op>& s, uint32_t unit, uint32_t len, bool conflict = false) {
  for (uint32_t i = 0; i < len; ++i)
    s.push_back({unit, i == 0, i == len - 1, conflict});
}

class Bench {
public:
  Bench() : operands_(Operands::Create("operands", nullptr)) {}

  // Issues one instruction per cycle from ready warps in turn, a started sequence
  // alone until its last uop. At most a queue of instructions is on the way to a unit,
  // a started sequence apart: those counted may wait for the sequence to end.
  std::vector<Accept> run(const Streams& streams, const std::function<bool(uint32_t, uint64_t)>& ready, uint64_t limit) {
    auto& platform = SimPlatform::instance();
    platform.reset();
    struct Sent { std::unique_ptr<instr_trace_t> trace; Op op; uint64_t cycle; };
    std::vector<std::deque<Sent>> sent(WARPS);
    std::vector<std::size_t> next(WARPS, 0);
    std::vector<uint64_t> resume(WARPS, 0);
    std::vector<uint32_t> pending(UNITS, 0);
    std::vector<int> owner(UNITS, -1);
    std::vector<Accept> out;
    int holder = -1;
    uint32_t turn = 0;
    const std::size_t total = size_of(streams);
    for (uint64_t cycle = 0; cycle < limit && out.size() < total; ++cycle) {
      if (!operands_->Output.empty()) {
        auto trace = operands_->Output.peek();
        uint32_t w = trace->wid / VX_CFG_ISSUE_WIDTH, e = (uint32_t)trace->fu_type;
        if (ready(e, cycle)) {
          operands_->Output.pop();
          check(!sent[w].empty() && sent[w].front().trace.get() == trace, "lost or out of order", w, trace->uuid);
          if (sent[w].empty()) break;
          Op op = sent[w].front().op;
          check(owner[e] < 0 ? op.first : (owner[e] == (int)w && !op.first), "a sequence was split at its unit", w, trace->uuid);
          owner[e] = op.last ? -1 : (int)w;
          out.push_back({w, op, sent[w].front().cycle, cycle});
          sent[w].pop_front();
          --pending[e];
        }
      }
      for (uint32_t i = 0; i < WARPS; ++i) {
        uint32_t w = (turn + i) % WARPS;
        if (w >= streams.size() || next[w] == streams[w].size() || cycle < resume[w]) continue;
        if (holder >= 0 && holder != (int)w) continue;
        auto& op = streams[w][next[w]];
        if (holder < 0 && pending[op.unit] >= queue_of(op.unit)) continue;
        auto trace = make(w, op);
        if (!operands_->Input.try_send(trace.get())) break;
        sent[w].push_back({std::move(trace), op, cycle});
        ++pending[op.unit];
        holder = op.last ? -1 : (int)w;
        turn = w + 1;
        if (++next[w] < streams[w].size()) resume[w] = cycle + 1 + streams[w][next[w]].pause;
        break;
      }
      platform.tick();
    }
    return out;
  }

private:
  std::unique_ptr<instr_trace_t> make(uint32_t w, const Op& op) {
    auto trace = std::make_unique<instr_trace_t>(++uuid_);
    auto instr = std::make_shared<Instr>(uuid_, (FUType)op.unit);
    instr->set_fu_lock(op.first);
    instr->set_fu_unlock(op.last);
    trace->instr_ptr = instr;
    trace->fu_type = (FUType)op.unit;
    trace->wid = w * VX_CFG_ISSUE_WIDTH;
    for (uint32_t i = 0; i < NUM_SRC_REGS; ++i)
      trace->src_regs[i] = {RegType::Integer, op.conflict ? 4 * (i + 1) : 4 + i};
    return trace;
  }

  Operands::Ptr operands_;
  uint64_t uuid_ = 0;
};

static bool always(uint32_t, uint64_t) { return true; }

// Another warp's single instructions and a sequence meet in front of one unit.
static void test_meeting(Bench& b, uint32_t other, uint32_t offset) {
  const uint32_t unit = UNITS - 1;
  Streams s(WARPS);
  for (uint32_t i = 0; i < 3; ++i) sequence(s[other], unit, 1, true);
  sequence(s[(other + 1) % WARPS], 0, 1, true);
  sequence(s[0], 1, 1); // the sequence follows its own warp's last instruction
  std::size_t first = s[0].size();
  sequence(s[0], unit, 8);
  s[0][first].pause = offset;
  s[0].back().pause = 300;
  auto a = b.run(s, always, 2000);
  check(a.size() == size_of(s), "a sequence and another warp's instructions stop each other", a.size(), size_of(s));
  for (auto& x : a)
    if (x.op.unit != unit)
      check(x.cycle < x.issued + 50, "a paused sequence holds an instruction for another unit", x.cycle, x.issued);
}

static void test_random(Bench& b, uint32_t seed, bool singles) {
  std::mt19937 rng(seed);
  auto pct = [&](uint32_t p) { return rng() % 100 < p; };
  Streams s(WARPS);
  for (uint32_t w = 0; w < WARPS; ++w)
    for (int i = 0; i < 200; ++i) {
      sequence(s[w], pct(50) ? UNITS - 1 : rng() % UNITS, (!singles || pct(30)) ? 2 + rng() % 40 : 1, pct(30));
      if (pct(5)) s[w].back().pause = rng() % 60;
    }
  std::vector<uint64_t> until(UNITS, 0);
  std::vector<char> open(UNITS, 0);
  auto a = b.run(s, [&](uint32_t e, uint64_t cycle) {
    if (cycle >= until[e]) {
      open[e] = pct(70);
      until[e] = cycle + 1 + rng() % (pct(20) ? 40 : 3);
    }
    return bool(open[e]);
  }, 100 * size_of(s));
  check(a.size() == size_of(s), "instructions lost", a.size(), size_of(s));
}

// The operands of an instruction take as many cycles as in the RTL
// (hw/unittest/issue_credit).
static void test_stages(Bench& b) {
  Streams s(WARPS);
  for (uint32_t w = 0; w < WARPS; ++w)
    for (uint32_t i = 0; i < 64; ++i) sequence(s[w], 0, 1);
  auto a = b.run(s, always, 4000);
  check(a.size() == size_of(s), "instructions lost", a.size(), size_of(s));
  uint64_t least = UINT64_MAX;
  for (auto& x : a) least = std::min(least, x.cycle - x.issued);
  check(least == (VX_CFG_NUM_OPCS > 1 ? 5 : 4), "cycles from the issue to the merged operands", least);
}

int main(int argc, char** argv) {
  uint32_t rounds = (argc > 1) ? atoi(argv[1]) : 20;
  std::printf("%u warps, %u units, %u collectors\n", WARPS, UNITS, (uint32_t)VX_CFG_NUM_OPCS);
  Bench b;
  test_stages(b);
  for (uint32_t other = 1; other < WARPS; ++other)
    for (uint32_t offset = 0; offset < 16; ++offset)
      test_meeting(b, other, offset);
  std::printf("meetings: %u errors\n", errors);
  for (uint32_t r = 0; r < rounds; ++r)
    test_random(b, r, true);
  std::printf("with single instructions: %u errors\n", errors);
  for (uint32_t r = 0; r < rounds; ++r)
    test_random(b, r, false);
  std::printf("%lu checks, %u errors\n", checks, errors);
  std::printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
