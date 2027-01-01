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

// VX_sm_port testbench: synthetic sources, ideal sinks.
// - the egress: each cycle the port's admitted packets are fed to SmEgressRef
//   (sw/common/sm_port_ref.h), and every packet must leave the port a constant
//   number of cycles after the golden pops it (cycle for cycle); the
//   steady-state rate of each scenario must equal its structural formula
//   (sm_port_cases.h: one flit per cycle per FLIT bytes of link, a packet's
//   flits by the port's format);
// - the ingress: the sectors per cycle against SmIngressRef on the same offered
//   load;
// - back-pressure: a blocked L2 sink stops admission once the FIFO and the output register are
//   full, and every packet leaves in order once it is released.
// --csv=<file> writes each item's leave cycle per scenario.

#include "vl_simulator.h"
#include "VVX_sm_port_top.h"
#include "VX_config.h"

#include "sm_port_cases.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <type_traits>
#include <vector>

using namespace sm_port_cases;

constexpr uint32_t NSRC    = 2;

template <typename T>
static void set_bits(T& sig, uint32_t lsb, uint32_t width, uint64_t value) {
  if constexpr (std::is_integral_v<T>) {
    uint64_t mask = (width >= 64) ? ~0ull : ((1ull << width) - 1);
    uint64_t v = static_cast<uint64_t>(sig);
    v = (v & ~(mask << lsb)) | ((value & mask) << lsb);
    sig = static_cast<T>(v);
  } else {
    uint32_t i = 0;
    while (i < width) {
      uint32_t bit = lsb + i;
      uint32_t w = bit / 32;
      uint32_t o = bit % 32;
      uint32_t n = std::min(32 - o, width - i);
      uint32_t m = (n == 32) ? 0xffffffffu : ((1u << n) - 1);
      uint32_t chunk = static_cast<uint32_t>(value >> i) & m;
      sig[w] = (sig[w] & ~(m << o)) | (chunk << o);
      i += n;
    }
  }
}

template <typename T>
static uint64_t get_bits(const T& sig, uint32_t lsb, uint32_t width) {
  if constexpr (std::is_integral_v<T>) {
    uint64_t mask = (width >= 64) ? ~0ull : ((1ull << width) - 1);
    return (static_cast<uint64_t>(sig) >> lsb) & mask;
  } else {
    uint64_t value = 0;
    uint32_t i = 0;
    while (i < width) {
      uint32_t bit = lsb + i;
      uint32_t w = bit / 32;
      uint32_t o = bit % 32;
      uint32_t n = std::min(32 - o, width - i);
      uint32_t m = (n == 32) ? 0xffffffffu : ((1u << n) - 1);
      value |= static_cast<uint64_t>((sig[w] >> o) & m) << i;
      i += n;
    }
    return value;
  }
}

class Bench {
public:
  Bench(FILE* csv) : cfg_(knob_cfg()), csv_(csv) {}

  int run() {
    std::printf("sm_port: egress %u B/cycle, flit %u B, line %u B, ingress %u\n",
                cfg_.egress_bytes, cfg_.flit_bytes, LINE, cfg_.ingress_bytes);
    for (const auto& s : scenarios()) {
      auto r = this->scenario(s);
      for (const auto& e : expectations(s, r, cfg_, 0))
        this->expect(e.what, e.got, e.exp, e.tol_rel, e.tol_abs);
    }
    this->l2_back_pressure();
    std::printf("sm_port: %u checks, %u errors\n", checks_, errors_);
    return errors_ ? 1 : 0;
  }

private:
  void expect(const std::string& what, double got, double exp, double tol_rel, double tol_abs = 0) {
    double tol = std::max(std::fabs(exp) * tol_rel, tol_abs);
    bool ok = std::fabs(got - exp) <= tol + 1e-9;
    ++checks_;
    if (!ok) ++errors_;
    std::printf("  %-52s measured %9.4f expected %9.4f (+-%.4f) %s\n", what.c_str(), got, exp, tol, ok ? "ok" : "MISMATCH");
  }

  void check(bool ok, const std::string& what) {
    ++checks_;
    if (!ok) {
      ++errors_;
      std::printf("  MISMATCH %s\n", what.c_str());
    }
  }

  void reset(VVX_sm_port_top* t) {
    t->reset = 1;
    for (int i = 0; i < 8; ++i)
      tick_ = sim_.step(tick_, 2);
    t->reset = 0;
  }

  // Drives the scenario; returns its rates in the window. Every egress leave
  // is checked against the golden fed with the port's own admissions.
  Rates scenario(const Scenario& s) {
    auto* t = sim_.operator->();
    this->reset(t);
    std::printf("%s\n", s.name.c_str());
    SmEgressRef eg(cfg_);
    Rates r;
    size_t i1 = 0, i2 = 0;
    uint32_t tag = 0;
    std::deque<std::pair<uint64_t, uint64_t>> mem_rsp;  // (due, tag)
    std::vector<uint64_t> gold, rtl;                      // leave cycles
    for (uint64_t c = 0; c < WARM + WINDOW; ++c) {
      const LineReq l1 = s.l1.empty() ? LineReq{} : s.l1[i1 % s.l1.size()];
      const LineReq tm = s.tma.empty() ? LineReq{} : s.tma[i2 % s.tma.size()];
      set_bits(t->src_valid, 0, 1, !s.l1.empty());
      set_bits(t->src_valid, 1, 1, !s.tma.empty());
      set_bits(t->src_rw, 0, 1, l1.rw);
      set_bits(t->src_rw, 1, 1, tm.rw);
      set_bits(t->src_amo, 0, 1, l1.amo);
      set_bits(t->src_amo, 1, 1, tm.amo);
      for (uint32_t b = 0; b < LINE; ++b) {
        set_bits(t->src_byteen, b, 1, l1.be[b]);
        set_bits(t->src_byteen, LINE + b, 1, tm.be[b]);
      }
      set_bits(t->src_tag, 0, 8, tag);
      set_bits(t->src_tag, 8, 8, tag);
      set_bits(t->src_rsp_ready, 0, NSRC, 3);
      t->mem_req_ready = 1;
      const bool mv = !mem_rsp.empty() && mem_rsp.front().first <= c;
      t->mem_rsp_valid = mv;
      set_bits(t->mem_rsp_tag, 0, 64, mv ? mem_rsp.front().second : 0);
      t->eval();

      // Admissions this cycle, fed to the golden.
      int admitted = -1;
      for (uint32_t i = 0; i < NSRC; ++i) {
        if (get_bits(t->src_valid, i, 1) && get_bits(t->src_ready, i, 1)) {
          this->check(admitted < 0, s.name + ": two admissions in one cycle");
          SmEgressItem it = egress_item(i == 0 ? l1 : tm, cfg_);
          this->check(eg.can_push(), s.name + ": the port admitted an item the golden refuses at cycle " + std::to_string(c));
          eg.push(it);
          admitted = (int)i;
          if (i == 0) ++i1; else ++i2;
        }
      }
      SmEgressItem out;
      if (eg.tick(true, &out)) gold.push_back(c);

      // Leaves and sinks.
      const bool win = (c >= WARM);
      if (t->mem_req_valid) {
        rtl.push_back(c);
        this->check(t->mem_req_ok, s.name + ": an L2 request left with a wrong address or data byte at cycle " + std::to_string(c));
        uint32_t bytes = 0;
        for (uint32_t b = 0; b < LINE; ++b) bytes += (uint32_t)get_bits(t->mem_req_byteen, b, 1);
        if (win) {
          r.l2_reqs += 1;
          r.l2_lines += t->mem_req_rw ? 0 : 1;
          r.l2_bytes += t->mem_req_rw ? bytes : 0;
        }
        if (!t->mem_req_rw)
          mem_rsp.push_back({c + s.mem_delay, get_bits(t->mem_req_tag, 0, 64)});
      }
      if (mv && t->mem_rsp_ready)
        mem_rsp.pop_front();
      for (uint32_t i = 0; i < NSRC; ++i)
        if (get_bits(t->src_rsp_valid, i, 1) && win) r.fill_sectors += SECTORS;
      tick_ = sim_.step(tick_, 2);
      ++tag;
    }
    for (double* v : {&r.l2_bytes, &r.l2_lines, &r.l2_reqs, &r.fill_sectors})
      *v /= WINDOW;

    // Cycle for cycle: every leave a constant offset after its golden pop.
    size_t n = std::min(gold.size(), rtl.size());
    this->check(n != 0, s.name + ": no item left");
    if (n == 0)
      return r;
    this->check(std::max(gold.size(), rtl.size()) - n <= 4, s.name + ": the port and the golden left different numbers of items");
    int64_t off = (int64_t)rtl[0] - (int64_t)gold[0];
    uint32_t bad = 0;
    for (size_t i = 0; i < n; ++i)
      bad += ((int64_t)rtl[i] - (int64_t)gold[i]) != off;
    this->check(bad == 0, s.name + ": requests leave off the golden's cycles (" + std::to_string(bad) + " of " + std::to_string(n) + ")");
    if (csv_)
      for (size_t i = 0; i < n; ++i)
        std::fprintf(csv_, "%s,%zu,%lld\n", s.name.c_str(), i, (long long)(gold[i] - gold[0]));
    return r;
  }

  // An L2 sink that is not ready: admission stops once the request FIFO and
  // the output register are full; on release every packet leaves, in order.
  void l2_back_pressure() {
    auto* t = sim_.operator->();
    this->reset(t);
    std::printf("L2 back-pressure\n");
    const uint64_t BLOCK = 100, END = 300;
    const uint32_t cap = SM_REQ_FIFO_DEPTH + SM_PORT_REG_DEPTH;
    uint32_t admitted = 0, admitted_blocked = 0, left = 0, order_bad = 0;
    LineReq w = sectors_req(true, SECTORS, FLIT);
    for (uint64_t c = 0; c < END; ++c) {
      t->src_valid = 0;
      set_bits(t->src_valid, 0, 1, 1);
      set_bits(t->src_rw, 0, 1, 1);
      set_bits(t->src_amo, 0, 1, 0);
      for (uint32_t b = 0; b < LINE; ++b) set_bits(t->src_byteen, b, 1, w.be[b]);
      set_bits(t->src_tag, 0, 8, admitted & 0xff);
      set_bits(t->src_rsp_ready, 0, NSRC, 3);
      t->mem_req_ready = (c >= BLOCK);
      t->mem_rsp_valid = 0;
      t->eval();
      if (get_bits(t->src_ready, 0, 1)) {
        ++admitted;
        if (c < BLOCK) ++admitted_blocked;
      }
      if (t->mem_req_valid && t->mem_req_ready) {
        order_bad += (get_bits(t->mem_req_tag, 0, 8) != (left & 0xff));
        this->check(t->mem_req_ok, "L2 back-pressure: a held request left with a wrong address or data byte");
        ++left;
      }
      tick_ = sim_.step(tick_, 2);
    }
    this->check(admitted_blocked >= SM_REQ_FIFO_DEPTH && admitted_blocked <= cap,
                "L2 back-pressure: " + std::to_string(admitted_blocked) + " packets admitted while the L2 sink was blocked (FIFO "
                + std::to_string(SM_REQ_FIFO_DEPTH) + " + output register " + std::to_string(SM_PORT_REG_DEPTH) + ")");
    this->check(order_bad == 0, "L2 back-pressure: packets left out of order");
    this->check(left + cap >= admitted && left > admitted_blocked,
                "L2 back-pressure: packets lost or stuck after the release (" + std::to_string(left) + " of " + std::to_string(admitted) + ")");
    double rate = double(left) * SECTORS / double(END - BLOCK);
    std::printf("  admitted while blocked %u (bound %u), left after release %u of %u, %.3f flits/cycle\n", admitted_blocked, cap,
                left, admitted, rate);
  }

  SmPortCfg cfg_;
  FILE* csv_;
  vl_simulator<VVX_sm_port_top> sim_;
  uint64_t tick_ = 0;
  uint32_t checks_ = 0, errors_ = 0;
};

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const char* csv_path = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--csv=", 6)) csv_path = argv[i] + 6;
    else if (!strncmp(argv[i], "+", 1)) continue;
    else { std::printf("usage: %s [--csv=file]\n", argv[0]); return 2; }
  }
  Verilated::commandArgs(argc, argv);
  FILE* csv = csv_path ? std::fopen(csv_path, "w") : nullptr;
  Bench b(csv);
  int rc = b.run();
  if (csv)
    std::fclose(csv);
  std::printf(rc ? "FAILED!\n" : "PASSED!\n");
  return rc;
}
