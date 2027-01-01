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

// VX_tcu_fetch against SimX's TcuFetch: same inputs, same requests and same
// ready micro-ops in every cycle, and every operand word of both against the
// descriptor golden (tcu_fetch_cases.h).

#include "tcu_fetch_simx.h"

#include "VVX_tcu_fetch.h"
#include <verilated.h>
#ifdef VCD_OUTPUT
#include <verilated_vcd_c.h>
#endif

static uint64_t timestamp = 0;
double sc_time_stamp() { return double(timestamp); }

using namespace tcu_fetch_cases;

template <std::size_t N>
static uint32_t getf(const VlWide<N>& s, uint32_t lsb, uint32_t w) {
  uint32_t v = 0;
  for (uint32_t i = 0; i < w; ++i)
    v |= ((s[(lsb + i) / 32] >> ((lsb + i) % 32)) & 1u) << i;
  return v;
}

class RtlFetch : public Engine {
public:
  RtlFetch() {
  #ifdef VCD_OUTPUT
    Verilated::traceEverOn(true);
    top_.trace(&vcd_, 99);
    vcd_.open("trace.vcd");
  #endif
    top_.reset = 1;
    top_.op_fire = 0;
    top_.start_valid = 0;
    top_.mem_req_ready = 0;
    top_.mem_rsp_valid = 0;
    for (int i = 0; i < 4; ++i) { this->phase(0); this->phase(1); }
    top_.reset = 0;
  }
  ~RtlFetch() {
  #ifdef VCD_OUTPUT
    vcd_.close();
  #endif
    top_.final();
  }

  const char* name() const override { return "RTL"; }

  void eval(const Inputs& in, uint64_t rsp_tag, Outputs& out) override {
    constexpr uint32_t ROW_W = LMEM_LOG - 7;
    top_.op_fire = 0;
    top_.start_valid = 0;
    top_.start_desc_a = in.start.da;
    top_.start_desc_b = in.start.db;
    top_.start_base = in.start.base;
    top_.start_cd_nregs = in.start.lg_n - 3;
    top_.start_packed = in.start.packed;
    top_.start_esize16 = in.start.e16;
    top_.start_user = 0;
    top_.mem_req_ready = in.req_ready;
    top_.mem_rsp_valid = in.rsp_valid;
    top_.mem_rsp_tag = uint32_t(rsp_tag);
    for (uint32_t w = 0; w < ROW_BYTES / 4; ++w) {
      uint32_t v;
      std::memcpy(&v, in.rsp_data + 4 * w, 4);
      top_.mem_rsp_data[w] = v;
    }
    top_.clk = 0;
    top_.eval();

    auto& r = out.req;
    r.valid = top_.mem_req_valid;
    if (r.valid) {
      const uint32_t t = top_.mem_req_tag;
      r.tag   = t;
      r.slot  = t & 0xf;
      r.block = (t >> 4) & 3;
      r.is_b  = (t >> 30) & 1;
      for (uint32_t c = 0; c < COLS; ++c) {
        r.col[c] = (t >> (6 + 3 * c)) & 7;
        r.row[c] = getf(top_.mem_req_row, c * ROW_W, ROW_W);
      }
    }
    out.start_ready = top_.start_count != 2;
    out.ready = top_.op_ready;
    if (!out.ready) return;
    out.step = Step{top_.op_k, top_.op_j, top_.op_h, top_.op_e};
    out.last = top_.op_last;
    for (uint32_t b = 0; b < NB; ++b) {
      for (uint32_t w = 0; w < 32; ++w)
        out.a[b][w] = top_.op_a[32 * b + w];
      for (uint32_t w = 0; w < 16; ++w)
        out.b[b][w] = top_.op_b[w];
    }
  }

  void clock(bool fire, bool start) override {
    top_.op_fire = fire;
    top_.start_valid = start;
    this->phase(0);
    this->phase(1);
  }

private:
  void phase(int clk) {
    top_.clk = clk;
    top_.eval();
  #ifdef VCD_OUTPUT
    vcd_.dump(timestamp);
  #endif
    ++timestamp;
  }

  VVX_tcu_fetch top_;
#ifdef VCD_OUTPUT
  VerilatedVcdC vcd_;
#endif
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  RtlFetch rtl;
  auto simx = make_simx();
  return main_args(argc, argv, {&rtl, simx.get()});
}
