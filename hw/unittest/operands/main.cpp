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

// The operand stage of one issue slice against a plain register file. The tensor
// unit reads and writes its accumulators beside the other instructions and comes
// first at a bank: operands and results that meet it wait, for no other reason,
// and none is lost, changed or delivered twice.

#include "VVX_operands_top.h"
#include <verilated.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <vector>

double sc_time_stamp() { return 0; } // each bench has a context with its own time

static constexpr uint32_t LANES = VX_CFG_SIMD_WIDTH;
static constexpr uint32_t F0 = 32; // number of f0

template <typename T> static void* raw(T& s) { return &s; }
template <std::size_t N> static void* raw(VlWide<N>& s) { return s.data(); }

static uint32_t errors = 0;
static uint64_t checks = 0;
static void check(bool ok, const char* what, uint64_t a = 0, uint64_t b = 0) {
  ++checks;
  if (!ok && ++errors <= 20)
    printf("ERROR: %s (%lx, %lx)\n", what, a, b);
}

struct Load {
  uint32_t instr, result, tensor_rd, tensor_wr; // percent of the cycles
  uint32_t ready;                               // percent of the cycles the output takes one
  uint32_t warps;                               // warps in use
  uint32_t regs;                                // registers in use of each file: few of them collide often
};

struct Instr {
  uint32_t tag, warp, used, rs[3];
};

struct Result {
  uint32_t warp, rd, mask;
  uint64_t data[LANES];
};

class Bench {
public:
  explicit Bench(uint32_t seed) : top_(&context_), rng_(seed) {
    top_.in_valid = top_.wb_valid = top_.acc_rd_valid = top_.acc_wr_valid = top_.out_ready = 0;
    top_.reset = 1;
    for (int i = 0; i < 4; ++i) edge();
    top_.reset = 0;
    edge();
    regs_.resize(top_.num_warps, std::vector<Reg>(top_.num_regs));
    fill();
  }

  void run(const Load& load, uint32_t cycles) {
    held_ = delivered_ = 0;
    for (uint32_t c = 0; c < cycles; ++c) step(load, true);
    uint64_t limit = 0;
    Load rest = load;
    rest.tensor_rd = rest.tensor_wr = 0;
    while ((!results_.empty() || !flying_.empty() || offered_) && ++limit < 1000) step(rest, false);
    check(results_.empty(), "results are stuck", results_.size());
    check(flying_.empty() && !offered_, "instructions are stuck", flying_.size());
    step(rest, false); // the last tensor read
    printf("%2u/%2u/%2u/%2u %% instr/result/tensor read/write, %u warps: %lu instructions, %lu cycles of results held\n",
           load.instr, load.result, load.tensor_rd, load.tensor_wr, load.warps, delivered_, held_);
  }

  uint64_t held() const { return held_; }
  uint32_t warps() const { return top_.num_warps; }
  void banner() const {
    printf("%u warps, %u collectors, %u banks, %u lanes, %u registers\n",
           top_.num_warps, top_.num_opcs, top_.num_banks, top_.num_lanes, top_.num_regs);
  }

private:
  struct Reg {
    uint64_t value[LANES] = {};
    uint32_t readers = 0;
    bool pending = false; // a result is under way
  };

  bool pct(uint32_t p) { return rng_() % 100 < p; }

  // Every register gets a value, so that nothing depends on the power-up state.
  void fill() {
    for (uint32_t w = 0; w < top_.num_warps; ++w)
      for (uint32_t r = 1; r < top_.num_regs; ++r) push_result(w, r, (1u << LANES) - 1);
    while (!results_.empty()) step({0, 0, 0, 0, 100, 1, 1}, false);
  }

  void push_result(uint32_t w, uint32_t rd, uint32_t mask) {
    Result x{w, rd, mask, {}};
    for (auto& d : x.data) d = (uint64_t(rng_()) << 32) | rng_();
    regs_[w][rd].pending = true;
    results_.push_back(x);
  }

  uint32_t pick(const Load& load) { // any register, or a floating-point one only
    return rng_() % load.regs + (pct(70) ? F0 : 0);
  }

  void step(const Load& load, bool more) {
    if (more && !offered_ && pct(load.instr)) {
      Instr x{next_tag_, uint32_t(rng_() % load.warps), uint32_t(rng_() % 8), {}};
      bool ok = true;
      for (uint32_t i = 0; i < 3; ++i) {
        x.rs[i] = pick(load);
        ok = ok && !((x.used >> i) & 1 && regs_[x.warp][x.rs[i]].pending);
      }
      if (ok) {
        ++next_tag_;
        offer_ = x;
        offered_ = true;
        for (uint32_t i = 0; i < 3; ++i)
          if ((x.used >> i) & 1) ++regs_[x.warp][x.rs[i]].readers;
      }
    }
    if (more && results_.size() < 8 && pct(load.result)) {
      uint32_t w = rng_() % load.warps, rd = pick(load);
      if (rd != 0 && !regs_[w][rd].pending && regs_[w][rd].readers == 0)
        push_result(w, rd, 1 + rng_() % ((1u << LANES) - 1));
    }

    top_.in_valid = offered_;
    if (offered_) {
      top_.in_tag = offer_.tag;
      top_.in_warp = offer_.warp;
      top_.in_used = offer_.used;
      uint32_t rs = 0;
      for (uint32_t i = 0; i < 3; ++i) rs |= offer_.rs[i] << (8 * i);
      top_.in_rs = rs;
    }
    top_.wb_valid = !results_.empty();
    if (!results_.empty()) {
      auto& x = results_.front();
      top_.wb_warp = x.warp;
      top_.wb_rd = x.rd;
      top_.wb_tmask = x.mask;
      memcpy(raw(top_.wb_data), x.data, sizeof(x.data));
    }

    bool rd = pct(load.tensor_rd), wr = pct(load.tensor_wr);
    uint32_t rd_warp = rng_() % load.warps, rd_reg = rng_() % load.regs;
    uint32_t wr_warp = rng_() % load.warps, wr_reg = rng_() % load.regs;
    rd = rd && !regs_[rd_warp][F0 + rd_reg].pending;
    Reg& target = regs_[wr_warp][F0 + wr_reg];
    wr = wr && !target.pending && target.readers == 0 && !(rd && rd_warp == wr_warp && rd_reg == wr_reg);
    uint32_t wr_mask = rng_() % (1u << LANES), wr_data[LANES];
    bool f16 = pct(50), high = pct(50);
    for (auto& d : wr_data) d = rng_();
    top_.acc_rd_valid = rd;
    top_.acc_rd_warp = rd_warp;
    top_.acc_rd_reg = rd_reg;
    top_.acc_wr_valid = wr;
    top_.acc_wr_warp = wr_warp;
    top_.acc_wr_reg = wr_reg;
    top_.acc_wr_tmask = wr_mask;
    top_.acc_wr_f16 = f16;
    top_.acc_wr_high = high;
    memcpy(raw(top_.acc_wr_data), wr_data, sizeof(wr_data));
    top_.out_ready = pct(load.ready);
    top_.eval();

    if (tensor_read_) {
      uint32_t got[LANES];
      memcpy(got, raw(top_.acc_rd_data), sizeof(got));
      for (uint32_t l = 0; l < LANES; ++l)
        check(got[l] == tensor_expect_[l], "the tensor unit reads a wrong accumulator", got[l], tensor_expect_[l]);
    }
    tensor_read_ = rd;
    for (uint32_t l = 0; l < LANES; ++l) tensor_expect_[l] = uint32_t(regs_[rd_warp][F0 + rd_reg].value[l]);

    if (top_.out_valid && top_.out_ready) deliver();
    if (top_.in_valid && top_.in_ready) {
      flying_[offer_.tag] = offer_;
      order_[offer_.warp].push_back(offer_.tag);
      offered_ = false;
    }
    if (top_.wb_valid) {
      auto& x = results_.front();
      bool meets = wr && x.warp % top_.num_opcs == wr_warp % top_.num_opcs
                && x.rd % top_.num_banks == (F0 + wr_reg) % top_.num_banks;
      check(top_.wb_ready == !meets, "a result waits without a tensor write at its bank, or is lost to one", x.warp, x.rd);
      held_ += meets;
      if (top_.wb_ready) {
        Reg& reg = regs_[x.warp][x.rd];
        for (uint32_t l = 0; l < LANES; ++l)
          if ((x.mask >> l) & 1) reg.value[l] = x.data[l];
        reg.pending = false;
        results_.pop_front();
      }
    }
    if (wr) {
      for (uint32_t l = 0; l < LANES; ++l) {
        if (!((wr_mask >> l) & 1)) continue;
        uint64_t half = uint64_t(0xffff) << (16 * high);
        target.value[l] = f16 ? (target.value[l] & ~half) | (wr_data[l] & half)
                              : (uint64_t(0xffffffff) << 32) | wr_data[l];
      }
    }
    edge();
  }

  void deliver() {
    auto it = flying_.find(top_.out_tag);
    if (it == flying_.end()) {
      check(false, "an instruction nobody sent", top_.out_tag);
      return;
    }
    Instr x = it->second;
    flying_.erase(it);
    check(order_[x.warp].front() == x.tag, "a warp's instructions change order", order_[x.warp].front(), x.tag);
    order_[x.warp].pop_front();
    uint64_t got[3][LANES];
    memcpy(got, raw(top_.out_data), sizeof(got));
    for (uint32_t i = 0; i < 3; ++i) {
      if (!((x.used >> i) & 1)) continue;
      Reg& reg = regs_[x.warp][x.rs[i]];
      for (uint32_t l = 0; l < LANES; ++l)
        check(got[i][l] == reg.value[l], "wrong operand", got[i][l], reg.value[l]);
      --reg.readers;
    }
    ++delivered_;
  }

  void edge() {
    for (int c = 0; c < 2; ++c) {
      top_.clk = !c;
      top_.eval();
      context_.timeInc(1);
    }
  }

  VerilatedContext context_;
  VVX_operands_top top_;
  std::mt19937 rng_;
  std::vector<std::vector<Reg>> regs_;
  std::deque<Result> results_;
  std::map<uint32_t, Instr> flying_;
  std::map<uint32_t, std::deque<uint32_t>> order_;
  Instr offer_{};
  bool offered_ = false, tensor_read_ = false;
  uint32_t tensor_expect_[LANES] = {};
  uint32_t next_tag_ = 1;
  uint64_t held_ = 0, delivered_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  uint32_t cycles = 20000;
  for (int i = 1; i < argc; ++i)
    if (!strncmp(argv[i], "--cycles=", 9)) cycles = atoi(argv[i] + 9);
  static_assert(VX_CFG_XLEN == 64, "the bench's registers have 64 bits");
  Bench b(1);
  b.banner();
  uint64_t held = 0;
  for (uint32_t warps : {1u, 2u, b.warps()}) {
    for (uint32_t regs : {8u, 32u}) {
      for (Load load : {Load{100, 60, 0, 0, 100, 0, 0}, Load{100, 60, 50, 50, 100, 0, 0}, Load{100, 100, 100, 100, 100, 0, 0},
                        Load{100, 100, 100, 100, 40, 0, 0}, Load{30, 30, 95, 95, 100, 0, 0}}) {
        load.warps = warps;
        load.regs = regs;
        b.run(load, cycles);
        if (load.tensor_wr) held += b.held();
        else check(b.held() == 0, "a result waits without a tensor unit", b.held());
      }
    }
  }
  check(held > 1000, "the cases hold too few results to say anything", held);
  printf("%lu checks, %u errors\n", checks, errors);
  printf(errors ? "FAILED\n" : "PASSED\n");
  return errors ? 1 : 0;
}
