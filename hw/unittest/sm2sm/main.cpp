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

// RTL bench of the network between the SMs of a GPC: the three level modules in
// their places, against sm2sm_ref::NetRef in every cycle (sm2sm_cases.h). The
// topology and its sizes are those of the build (CONFIGS).

#include "vl_simulator.h"
#include "VVX_sm2sm_top.h"

#include "sm2sm_cases.h"

using namespace sm2sm_cases;

class Rtl : public Dut {
public:
  Rtl() { ticks_ = sim_.reset(0); }

  std::array<uint32_t, CLASSES> key_bits() const override {
    auto* t = const_cast<vl_simulator<VVX_sm2sm_top>&>(sim_).operator->();
    return {{uint32_t(t->smline_width), uint32_t(t->tag_width)}};
  }

  uint32_t ends() { return sim_->num_sms; }

  // A byte per SM, a word per SM and class: the same place in any width.
  Net::Out tick(const Net::In& in, const Offers& offers) override {
    auto* t = sim_.operator->();
    uint32_t n = in.valid.size();
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t head = 0, tail = 0;
      for (uint32_t c = 0; c < CLASSES; ++c) {
        auto& o = offers[i][c];
        head |= uint32_t(o.flit.head) << c;
        tail |= uint32_t(o.flit.tail) << c;
        word(t->in_seed, i, c) = o.flit.data;
        word(t->in_sm, i, c)   = o.sm;
        word(t->in_line, i, c) = o.line;
      }
      byte(t->in_valid, i)  = in.valid[i];
      byte(t->in_head, i)   = head;
      byte(t->in_tail, i)   = tail;
      byte(t->out_ready, i) = in.out_ready[i];
    }
    t->eval();
    Net::Out out;
    out.in_ready.resize(n);
    out.valid.resize(n);
    out.flit.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      out.in_ready[i] = byte(t->in_ready, i);
      out.valid[i]    = byte(t->out_valid, i);
      damaged |= (out.valid[i] & ~byte(t->out_ok, i)) != 0;
      for (uint32_t c = 0; c < CLASSES; ++c) {
        auto& f = out.flit[i][c];
        f.data = word(t->out_seed, i, c);
        f.dst  = i;
        f.head = (byte(t->out_head, i) >> c) & 1;
        f.tail = (byte(t->out_tail, i) >> c) & 1;
      }
    }
    ticks_ = sim_.step(ticks_, 2);
    return out;
  }

  bool damaged = false;     // header or data

private:
  template <typename T> static uint8_t& byte(T& sig, uint32_t i) { return reinterpret_cast<uint8_t*>(&sig)[i]; }
  template <typename T> static uint32_t& word(T& sig, uint32_t i, uint32_t c) {
    return reinterpret_cast<uint32_t*>(&sig)[i * CLASSES + c];
  }

  vl_simulator<VVX_sm2sm_top> sim_;
  uint64_t ticks_;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Report rep;
  Rtl dut;
  std::printf("sm2sm\n");
  dut.tick(Net::In(0), Offers());
  rep.check(dut.ends() == sm2sm_ref::built().ends(), "number of SMs");
  if (rep.errors == 0)
    Bench(dut, rep).run();
  rep.check(!dut.damaged, "a header or its data was damaged");
  std::printf("sm2sm: %u checks, %u errors\n", rep.checks, rep.errors);
  return rep.errors ? 1 : 0;
}
