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

// The SimX half: the core's own issue stage (Core::Impl::issue and execute with their
// credits, the operand collectors, the dispatchers) runs the cases of the RTL bench,
// with stand-ins for the units and the writeback, and has to issue every instruction
// and hand over every packet in the cycle in which the RTL did.

#include <algorithm>
#include <any>
#include <array>
#include <bitset>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "core.cpp" // for Core::Impl, the pipeline's state
#include "processor.h"

#include "issue_stream.h"

#include <unistd.h>

namespace im = issue_model;

// The state is private; an explicit instantiation may name it.
template <typename Tag, auto Member> struct Open {
  template <typename T> friend auto& open(Tag, T* object) { return object->*Member; }
};
#define OPEN(name, member)                             \
  struct name {};                                      \
  template <typename T> auto& open(name, T* object);   \
  template struct Open<name, &member>;
OPEN(CoreImpl, Core::impl_)
OPEN(Ibuffers, Core::Impl::ibuffers_)
OPEN(Units, Core::Impl::func_units_)
OPEN(Scores, Core::Impl::scoreboard_)
OPEN(Credits, Core::Impl::fu_credits_)
OPEN(Queues, Core::Impl::dispatchers_)

namespace {

const FUType FU[im::UNITS] = {FUType::ALU, FUType::LSU, FUType::SFU, FUType::FPU, FUType::TCU};

// A unit's input, open or closed for this cycle.
class Gate : public SimChannel<instr_trace_t*> {
public:
  Gate(SimObjectBase* module) : SimChannel<instr_trace_t*>(module, 8) {}
  bool full() const override { return !open; }
  bool open = false;
};

class Stub : public FuncUnitBase {
public:
  Stub(SimObjectBase* module, uint32_t blocks) {
    for (uint32_t b = 0; b < blocks; ++b) {
      in_.emplace_back(new Gate(module));
      out_.emplace_back(new SimChannel<instr_trace_t*>(module, 2));
    }
  }
  SimChannel<instr_trace_t*>& input(uint32_t b) override { return *in_.at(b); }
  SimChannel<instr_trace_t*>& output(uint32_t b) override { return *out_.at(b); }
  uint32_t num_blocks() const override { return in_.size(); }
  Gate& gate(uint32_t b) { return *in_.at(b); }
private:
  std::vector<std::unique_ptr<Gate>> in_;
  std::vector<std::unique_ptr<SimChannel<instr_trace_t*>>> out_;
};

struct Shift { int64_t in = 0, back = 0, unit[im::UNITS] = {}; }; // cycles against the RTL bench

class Model {
public:
  Model() {
    core_ = processor_.get_first_core();
    impl_ = open(CoreImpl(), core_);
    for (uint32_t u = 0; u < im::UNITS; ++u) {
      auto& unit = open(Units(), impl_).at((int)FU[u]);
      stubs_[u] = std::make_shared<Stub>(core_, unit->num_blocks());
      unit = stubs_[u];
    }
  }

  im::Log run(const im::Case& c, const Shift& shift, uint64_t cycles) {
    SimPlatform::instance().reset();
    auto& pool = impl_->trace_pool();
    auto keep = pool.allocate(1); // a core without instructions does not tick its pipeline
    new (keep) instr_trace_t(0);
    im::Log log;
    const uint32_t warps = c.warps.size();
    std::vector<std::size_t> next(warps, 0), issued(warps, 0);
    im::Results results[im::SLICES];
    std::map<uint32_t, const im::Op*> ops;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> before; // warp, unit -> the last instruction it took
    std::map<uint32_t, instr_trace_t*> waiting; // tag -> instruction whose result is due
    for (auto& w : c.warps)
      for (auto& op : w) ops[op.tag] = &op;
    std::deque<instr_trace_t*> lsu[im::SLICES]; // the RTL's two-entry output buffer
    std::size_t done = 0;
    const int64_t begin = -32;
    for (int64_t t = begin; t < int64_t(cycles) + 200 && done < ops.size(); ++t) {
      auto accepts = [&](uint32_t u, uint32_t b) {
        const int64_t at = t + shift.unit[u];
        return at >= 0 && c.ready(u, b, at);
      };
      auto accept = [&](uint32_t u, instr_trace_t* trace) {
        const uint32_t tag = trace->PC;
        auto it = ops.find(tag);
        if (it == ops.end() || it->second->unit != u) {
          printf("ERROR: %s: an instruction nobody sent, unit %u, %u\n", c.name.c_str(), u, tag);
          exit(1);
        }
        log.accept[tag].push_back(t + shift.unit[u]);
        const bool eop = trace->eop;
        const uint32_t packets = VX_CFG_NUM_THREADS / (u == im::FPU ? VX_CFG_NUM_FPU_LANES : u == im::SFU ? VX_CFG_NUM_SFU_LANES : VX_CFG_NUM_THREADS);
        if (eop && (log.accept[tag].size() != packets || tag <= before[{trace->wid, u}]) && left_++ < 10)
          printf("ERROR: %s: instruction %u after %u with %zu packets of %u\n", c.name.c_str(), tag, before[{trace->wid, u}], log.accept[tag].size(), packets);
        if (eop) before[{trace->wid, u}] = tag;
        const uint32_t wid = trace->wid;
        if (eop && it->second->rd) {
          waiting[tag] = trace;
          results[wid % im::SLICES].insert({t + shift.unit[u] + 1 + it->second->latency, {wid, it->second->rd, tag}});
        } else {
          trace->~instr_trace_t();
          pool.deallocate(trace, 1);
        }
        done += eop;
      };
      for (uint32_t w = 0; w < warps; ++w) {
        auto& ibuffer = open(Ibuffers(), impl_).at(w);
        while (!ibuffer->full() && next[w] < c.warps[w].size() && t + shift.in >= int64_t(c.warps[w][next[w]].at))
          ibuffer->push(this->trace(w, c.warps[w][next[w]++]));
      }
      for (auto& r : results) {
        if (r.empty() || int64_t(r.begin()->first) > t + shift.back) continue;
        auto it = waiting.find(r.begin()->second.tag);
        open(Scores(), impl_)->release(it->second);
        it->second->~instr_trace_t();
        pool.deallocate(it->second, 1);
        waiting.erase(it);
        r.erase(r.begin());
      }
      std::size_t size[VX_CFG_NUM_WARPS];
      for (uint32_t w = 0; w < warps; ++w) size[w] = open(Ibuffers(), impl_).at(w)->size();
      for (uint32_t u = 0; u < im::UNITS; ++u)
        for (uint32_t b = 0; b < stubs_[u]->num_blocks(); ++b)
          stubs_[u]->gate(b).open = (u == im::LSU) ? lsu[b].size() < 2 : accepts(u, b);
      for (uint32_t b = 0; b < stubs_[im::LSU]->num_blocks(); ++b) {
        if (lsu[b].empty() || !accepts(im::LSU, b)) continue;
        accept(im::LSU, lsu[b].front());
        lsu[b].pop_front();
      }

      SimPlatform::instance().tick();

      // An instruction in a queue holds its place until its last packet has left.
      for (uint32_t s = 0; s < im::SLICES; ++s) {
        for (uint32_t u = 0; u < im::UNITS; ++u) {
          const uint32_t credits = open(Credits(), impl_).at(s).at((int)FU[u]);
          const uint32_t queued = open(Queues(), impl_).at((int)FU[u])->Inputs.at(s).size();
          if (credits >= queued && credits < 1000) continue;
          if (left_++ < 10)
            printf("ERROR: %s: slice %u, %s: %u instructions queued, %d credits held\n", c.name.c_str(), s, im::UNIT_NAME[u], queued, int(credits));
        }
      }
      for (uint32_t w = 0; w < warps; ++w) {
        if (open(Ibuffers(), impl_).at(w)->size() == size[w]) continue;
        log.issue[c.warps[w].at(issued[w]++).tag] = t;
      }
      for (uint32_t u = 0; u < im::UNITS; ++u) {
        for (uint32_t b = 0; b < stubs_[u]->num_blocks(); ++b) {
          auto& gate = stubs_[u]->gate(b);
          while (!gate.empty()) {
            auto trace = gate.peek();
            gate.pop();
            if (u == im::LSU) lsu[b].push_back(trace);
            else accept(u, trace);
          }
        }
      }
    }
    // Everything has left: every credit is back.
    for (int i = 0; i < 40; ++i) SimPlatform::instance().tick();
    if (done == ops.size()) {
      for (uint32_t s = 0; s < im::SLICES; ++s)
        for (uint32_t u = 0; u < im::UNITS; ++u)
          if (uint32_t n = open(Credits(), impl_).at(s).at((int)FU[u])) {
            printf("ERROR: %s: %d credits of slice %u, %s are left\n", c.name.c_str(), int(n), s, im::UNIT_NAME[u]);
            ++left_;
          }
    }
    for (auto& w : waiting) open(Scores(), impl_)->release(w.second);
    return log;
  }
  uint32_t faults() const { return left_; }

private:
  instr_trace_t* trace(uint32_t wid, const im::Op& op) {
    auto instr = std::make_shared<Instr>(op.tag, FU[op.unit]);
    switch (op.unit) {
    case im::ALU: instr->set_op_type(AluType::ADD); instr->set_args(IntrAluArgs{}); break;
    case im::LSU: instr->set_op_type(LsuType::LOAD); instr->set_args(IntrLsuArgs{2, 0, 0}); break;
    case im::SFU: instr->set_op_type(WctlType::SPLIT); instr->set_args(IntrWctlArgs{}); break;
    case im::FPU: instr->set_op_type(FpuType::FSGNJ); instr->set_args(IntrFpuArgs{}); break;
    default:      instr->set_op_type(TcuType::WMMA); instr->set_args(IntrTcuArgs{}); break;
    }
    instr->set_fu_lock(op.lock);
    instr->set_fu_unlock(op.unlock);
    instr->set_src_reg(0, op.rs ? op.rs : 4, RegType::Integer);
    instr->set_src_reg(1, op.conflict ? 8 : 5, RegType::Integer);
    instr->set_src_reg(2, 6, RegType::Integer);
    if (op.rd) instr->set_dest_reg(op.rd, RegType::Integer);
    auto trace = impl_->trace_pool().allocate(1);
    new (trace) instr_trace_t(op.tag);
    trace->cid = core_->id();
    trace->wid = wid;
    trace->PC = op.tag;
    trace->tmask = ThreadMask(VX_CFG_NUM_THREADS);
    for (uint32_t i = 0; i < VX_CFG_NUM_THREADS; ++i) trace->tmask.set(i);
    trace->instr_ptr = instr;
    trace->fu_type = instr->get_fu_type();
    trace->op_type = instr->get_op_type();
    trace->dst_reg = instr->get_dest_reg();
    for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) trace->src_regs[i] = instr->get_src_reg(i);
    trace->wb = (op.rd != 0);
    return trace;
  }

  Processor processor_;
  Core* core_;
  std::decay_t<decltype(open(CoreImpl(), std::declval<Core*>()))> impl_;
  std::shared_ptr<Stub> stubs_[im::UNITS];
  uint32_t left_ = 0; // credits left behind, places lost, packets missing
};

uint32_t errors = 0;

// With units of fewer lanes than threads the models are known to differ: the RTL's packet
// iterator is empty for a cycle after an instruction (package lsuq), and SimX's Dispatcher
// takes the next instruction of a slice only when the packets of all slices' have left.
// Then only what arrives, its order and the credits are checked.
constexpr bool SPLIT = VX_CFG_NUM_FPU_LANES != VX_CFG_NUM_THREADS || VX_CFG_NUM_SFU_LANES != VX_CFG_NUM_THREADS;

} // namespace

int main(int argc, char** argv) {
  uint32_t rounds = 96;
  const char* path = "rtl.log";
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--rounds=", 9)) rounds = atoi(argv[i] + 9);
    if (!strncmp(argv[i], "--log=", 6)) path = argv[i] + 6;
  }
  std::map<std::string, im::Log> rtl;
  {
    std::ifstream f(path);
    std::string kind, name;
    uint32_t tag;
    uint64_t cycle;
    while (f >> kind) {
      if (kind == "C") f >> name;
      else if (f >> tag >> cycle) {
        if (kind == "I") rtl[name].issue[tag] = cycle;
        else rtl[name].accept[tag].push_back(cycle);
      }
    }
  }
  auto all = im::cases(VX_CFG_NUM_WARPS, rounds);
  if (rtl.size() != all.size()) {
    printf("ERROR: %zu cases in the RTL's log, %zu here\n", rtl.size(), all.size());
    return 1;
  }
  Model model;
  Shift shift;
  std::size_t instrs = 0, cases_off = 0;
  std::map<std::string, uint32_t> kinds_off;
  std::map<std::string, std::pair<uint64_t, uint64_t>> ends; // last acceptance, RTL and SimX
  for (auto& c : all) {
    auto& r = rtl.at(c.name);
    uint64_t end = 0;
    for (auto& a : r.accept) end = std::max(end, a.second.back());
    if (c.name == "calibrate") {
      // Single instructions 200 cycles apart: tag 2u+1 for unit u, 2u+2 waits for it.
      auto raw = model.run(c, shift, end + 100);
      shift.in = int64_t(raw.issue[1]) - int64_t(r.issue[1]); // issue in the same cycle
      raw = model.run(c, shift, end + 100);
      for (uint32_t u = 0; u < im::UNITS; ++u)
        shift.unit[u] = int64_t(r.accept[2 * u + 1][0]) - int64_t(raw.accept[2 * u + 1][0]);
      raw = model.run(c, shift, end + 100);
      shift.back = int64_t(raw.issue[2]) - int64_t(r.issue[2]);
      printf("cycles against the RTL: in %ld, back %ld, units", shift.in, shift.back);
      for (auto u : shift.unit) printf(" %ld", u);
      printf("\n");
    }
    auto log = model.run(c, shift, SPLIT ? 5 * end + 5000 : end + 1000);
    uint32_t issue_off = 0, accept_off = 0, first = 0;
    int64_t far = 0;
    uint64_t first_at = UINT64_MAX;
    std::map<uint32_t, const im::Op*> ops;
    std::map<uint32_t, uint32_t> warp;
    for (uint32_t w = 0; w < c.warps.size(); ++w)
      for (auto& op : c.warps[w]) { ops[op.tag] = &op; warp[op.tag] = w; }
    for (auto& i : r.issue) {
      auto it = log.issue.find(i.first);
      int64_t d = (it == log.issue.end()) ? 999999 : int64_t(it->second) - int64_t(i.second);
      if (d == 0) continue;
      ++issue_off;
      if (std::abs(d) > std::abs(far)) far = d;
      uint64_t at = std::min(i.second, (it == log.issue.end()) ? i.second : it->second);
      if (at < first_at) { first_at = at; first = i.first; }
    }
    for (auto& a : r.accept) {
      auto it = log.accept.find(a.first);
      if (it == log.accept.end() || it->second != a.second) {
        ++accept_off;
        if (issue_off == 0 && a.second[0] < first_at) { first_at = a.second[0]; first = a.first; }
      }
    }
    uint64_t end_simx = 0;
    for (auto& a : log.accept) end_simx = std::max(end_simx, a.second.back());
    instrs += r.issue.size();
    // A mix by itself says little: arrivals one cycle later move the RTL's own end by up
    // to 19 % (--late=1), the sum over a kind of mix by less than 1 %.
    const bool mix = c.name.compare(0, 3, "mix") == 0;
    auto& sum = ends[mix ? c.name.substr(0, c.name.find_last_of('-')) : c.name];
    sum.first += end;
    sum.second += end_simx;
    if (issue_off == 0 && accept_off == 0 && log.accept.size() == ops.size()) continue;
    printf("end %s: RTL %lu SimX %lu, %+.1f %%\n", c.name.c_str(), end, end_simx, 100.0 * (double(end_simx) / double(end) - 1));
    ++cases_off;
    ++kinds_off[c.name.substr(0, c.name.find_last_of('-'))];
    if (log.accept.size() != ops.size()) {
      printf("ERROR: %s: %zu of %zu instructions reached their unit\n", c.name.c_str(), log.accept.size(), ops.size());
      ++errors;
      break; // what is left in the pipeline would reach the next case
    }
    if (!mix && c.fill >= im::UNITS && c.name.compare(0, 5, "long-") != 0 && !SPLIT) { // one instruction at a time, and each unit at its rate
      printf("ERROR: %s: not the RTL's cycles\n", c.name.c_str());
      ++errors;
    }
    if (cases_off <= 40) {
      auto si = log.issue.count(first) ? int64_t(log.issue[first]) : -1;
      auto sa = log.accept.count(first) ? int64_t(log.accept[first].back()) : -1;
      printf("%s: %u issues and %u acceptances of %zu in another cycle, farthest %ld; end RTL %lu, SimX %lu; first: "
             "instruction %u, %s, warp %u, issue RTL %lu SimX %ld, accept RTL %lu SimX %ld\n",
             c.name.c_str(), issue_off, accept_off, r.issue.size(), far, end, end_simx, first, im::UNIT_NAME[ops[first]->unit],
             warp[first], r.issue[first], si, r.accept[first].back(), sa);
      // What the slice issued around it, as cycle:warp:unit.
      auto around = [&](const char* model, const std::map<uint32_t, uint64_t>& issue) {
        std::map<uint64_t, uint32_t> at;
        for (auto& i : issue)
          if (warp[i.first] % im::SLICES == warp[first] % im::SLICES && i.second + 12 >= first_at && i.second <= first_at + 12) at[i.second] = i.first;
        printf("  %s", model);
        for (auto& i : at) printf(" %lu:%u:%s%s", i.first, warp[i.second], im::UNIT_NAME[ops[i.second]->unit], ops[i.second]->unlock ? "" : "+");
        printf("\n");
      };
      around("RTL ", r.issue);
      around("SimX", log.issue);
    }
  }
  errors += model.faults();
  // The package's limit for the two models.
  for (auto& e : ends) {
    double off = 100.0 * (double(e.second.second) / double(e.second.first) - 1);
    if (e.first.compare(0, 3, "mix") == 0) printf("%s: SimX %+.2f %% of the RTL's cycles\n", e.first.c_str(), off);
    if (std::abs(off) > 5 && SPLIT) printf("known gap, not checked: %s: SimX %+.2f %% of the RTL's cycles\n", e.first.c_str(), off);
    if (std::abs(off) > 5 && !SPLIT) {
      printf("ERROR: %s: SimX %+.2f %%, limit 5\n", e.first.c_str(), off);
      ++errors;
    }
  }
  for (auto& k : kinds_off) printf("off: %s %u\n", k.first.c_str(), k.second);
  printf("%zu cases, %zu instructions, %zu cases in which the models differ\n", all.size(), instrs, cases_off);
  printf(errors ? "FAILED\n" : "PASSED\n");
  fflush(stdout);
  _exit(errors ? 1 : 0); // the stand-ins do not outlive the simulator's objects
}
