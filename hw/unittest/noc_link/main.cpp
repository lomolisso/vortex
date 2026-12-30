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

// RTL bench of the credited link: every configuration of link_cases.h at once,
// every output of every cycle compared with link_ref::LinkRef.

#include "vl_simulator.h"
#include "VVX_noc_link_top.h"

#include "link_cases.h"

#include <algorithm>
#include <memory>

using namespace link_cases;

constexpr uint32_t SETTINGS = 14;

template <typename T>
static uint32_t nibble(const T& sig, uint32_t i) {
  return (sig[i / 8] >> (4 * (i % 8))) & 0xf;
}

template <typename T>
static void set_nibble(T& sig, uint32_t i, uint32_t v) {
  uint32_t sh = 4 * (i % 8);
  sig[i / 8] = (sig[i / 8] & ~(0xfu << sh)) | (v << sh);
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Report rep;
  hand_checks(rep);

  vl_simulator<VVX_noc_link_top> sim;
  auto* t = sim.operator->();
  uint64_t ticks = sim.reset(0);

  auto list = cases();
  std::printf("noc_link: %zu configurations\n", list.size());
  std::vector<std::unique_ptr<Run>> runs;
  for (uint32_t i = 0; i < list.size(); ++i) {
    const auto& c = list[i];
    uint32_t want[SETTINGS] = {c.cfg.classes, c.cfg.ser, c.cfg.clk_div, c.cfg.clk_mul, c.cfg.stages, c.dataw};
    for (uint32_t k = 0; k < MAX_CLASSES; ++k) {
      want[6 + k]  = c.cfg.credits[k];
      want[10 + k] = c.cfg.max_len[k];
    }
    for (uint32_t s = 0; s < SETTINGS; ++s) {
      uint32_t n = i * SETTINGS + s;
      uint32_t got = (t->settings[n / 2] >> (16 * (n % 2))) & 0xffff;
      rep.check(got == want[s], std::string(c.name) + ": the hardware has another setting " + std::to_string(s));
    }
    runs.push_back(std::make_unique<Run>(c, 1 + i, rep));
  }
  rep.check(sizeof(t->in_seed) == list.size() * MAX_CLASSES * 4, "number of configurations");
  if (rep.errors) {
    std::printf("noc_link: %u checks, %u errors\n", rep.checks, rep.errors);
    return 1;
  }

  std::vector<bool> live(list.size(), true);
  while (true) {
    bool any = false;
    for (uint32_t i = 0; i < list.size(); ++i) {
      Ref::In in;
      live[i] = live[i] && runs[i]->next(in);
      any |= live[i];
      if (!live[i])
        in = Ref::In{};
      uint32_t head = 0, tail = 0;
      for (uint32_t c = 0; c < MAX_CLASSES; ++c) {
        head |= uint32_t(in.flit[c].head) << c;
        tail |= uint32_t(in.flit[c].tail) << c;
        t->in_seed[i * MAX_CLASSES + c] = in.flit[c].data;
      }
      set_nibble(t->in_valid, i, in.valid);
      set_nibble(t->in_head, i, head);
      set_nibble(t->in_tail, i, tail);
      set_nibble(t->out_ready, i, in.out_ready);
    }
    if (!any)
      break;
    t->eval();
    for (uint32_t i = 0; i < list.size(); ++i) {
      if (!live[i])
        continue;
      Ref::Out out;
      out.empty = (t->empty >> i) & 1;
      out.in_ready = nibble(t->in_ready, i);
      out.valid = nibble(t->out_valid, i);
      for (uint32_t c = 0; c < MAX_CLASSES; ++c) {
        out.flit[c] = {t->out_seed[i * MAX_CLASSES + c], bool((nibble(t->out_head, i) >> c) & 1),
                       bool((nibble(t->out_tail, i) >> c) & 1)};
      }
      rep.check((out.valid & ~nibble(t->out_ok, i)) == 0, std::string(list[i].name) + ": payload damaged");
      runs[i]->observe(out);
    }
    ticks = sim.step(ticks, 2);
  }
  std::printf("noc_link: %u checks, %u errors\n", rep.checks, rep.errors);
  return rep.errors ? 1 : 0;
}
