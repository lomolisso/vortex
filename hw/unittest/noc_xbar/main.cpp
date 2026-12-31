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

// RTL bench of the switches of a partition's CPCs and MPs (VX_cpc_noc, VX_mp_noc)
// and the lanes between them, in the shape of xbar_shape.h; traffic and checks in
// xbar_cases.h.

#include "vl_simulator.h"
#include "VVX_noc_xbar_top.h"

#include "xbar_cases.h"

using namespace xbar_cases;

template <typename T>
static uint64_t bits(const std::vector<uint8_t>& v, T& sig) {
  uint64_t b = 0;
  for (uint32_t i = 0; i < v.size(); ++i)
    b |= uint64_t(v[i] & 1) << i;
  sig = b;
  return b;
}

static void unbits(uint64_t b, uint32_t n, std::vector<uint8_t>& v) {
  v.resize(n);
  for (uint32_t i = 0; i < n; ++i)
    v[i] = (b >> i) & 1;
}

class RtlDut : public Dut {
public:
  void reset() override {
    sim_->req_in_valid  = 0;
    sim_->rsp_in_valid  = 0;
    sim_->req_out_ready = 0;
    sim_->rsp_out_ready = 0;
    ticks_ = sim_.reset(ticks_);
  }

  bool resets_full() const override { return true; }

  bool idle() override {
    sim_->eval();
    return sim_->busy == 0;
  }

  void cycle(const In& in, Out& out) override {
    auto* t = sim_.operator->();
    drive(in.req, t->req_in_valid, t->req_in_head, t->req_in_tail, t->req_in_tag, t->req_out_ready);
    drive(in.rsp, t->rsp_in_valid, t->rsp_in_head, t->rsp_in_tail, t->rsp_in_tag, t->rsp_out_ready);
    t->eval();
    sample(SMS, SLICES, out.req, out.req_ok, t->req_in_ready, t->req_out_valid, t->req_out_head, t->req_out_tail, t->req_out_tag, t->req_out_ok);
    sample(SLICES, SMS, out.rsp, out.rsp_ok, t->rsp_in_ready, t->rsp_out_valid, t->rsp_out_head, t->rsp_out_tail, t->rsp_out_tag, t->rsp_out_ok);
    ticks_ = sim_.step(ticks_, 2);
  }

  void meter(Meter& m) override {
    sim_->eval();
    const uint32_t lanes = XB_CPCS * XB_MPS * XB_LANES;
    count(sim_->req_sm_beats, SMS, m.req[0]);
    count(sim_->req_lane_beats, lanes, m.req[1]);
    count(sim_->req_slice_beats, SLICES, m.req[2]);
    count(sim_->rsp_slice_beats, SLICES, m.rsp[0]);
    count(sim_->rsp_lane_beats, lanes, m.rsp[1]);
    count(sim_->rsp_sm_beats, SMS, m.rsp[2]);
  }

private:
  static constexpr uint32_t SMS = XB_CPCS * XB_CPC_SMS, SLICES = XB_MPS * XB_MP_SLICES;

  template <typename W>
  static void count(const W& beats, uint32_t n, std::vector<uint64_t>& v) {
    v.resize(n);
    for (uint32_t i = 0; i < n; ++i)
      v[i] = beats[i];
  }

  template <typename B, typename W, typename A>
  static void drive(const Net::In& in, B& valid, B& head, B& tail, W& data, A& ready) {
    const uint32_t n = in.flit.size();
    std::vector<uint8_t> h(n), l(n);
    for (uint32_t i = 0; i < n; ++i) {
      h[i] = in.flit[i].head;
      l[i] = in.flit[i].tail;
      data[2 * i]     = uint32_t(in.flit[i].data);
      data[2 * i + 1] = uint32_t(in.flit[i].data >> 32);
    }
    bits(in.valid, valid);
    bits(h, head);
    bits(l, tail);
    bits(in.out_ready, ready);
  }

  template <typename A, typename B, typename W>
  static void sample(uint32_t srcs, uint32_t dsts, Net::Out& out, std::vector<uint8_t>& ok,
                     A in_ready, B valid, B head, B tail, const W& data, B okb) {
    unbits(in_ready, srcs, out.in_ready);
    unbits(valid, dsts, out.valid);
    unbits(okb, dsts, ok);
    out.flit.resize(dsts);
    for (uint32_t i = 0; i < dsts; ++i) {
      out.flit[i].head = (uint64_t(head) >> i) & 1;
      out.flit[i].tail = (uint64_t(tail) >> i) & 1;
      out.flit[i].data = data[2 * i] | (uint64_t(data[2 * i + 1]) << 32);
    }
  }

  vl_simulator<VVX_noc_xbar_top> sim_;
  uint64_t ticks_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  const char* only = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--only=", 7) == 0)
      only = argv[i] + 7;
  }
  RtlDut dut;
  return run_all(dut, only);
}
