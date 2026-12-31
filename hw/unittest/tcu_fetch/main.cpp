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

template <typename T>
static void setf(T& s, uint32_t lsb, uint32_t w, uint64_t v) {
  const uint64_t m = ((w >= 64) ? ~0ull : ((1ull << w) - 1)) << lsb;
  s = T((uint64_t(s) & ~m) | ((v << lsb) & m));
}
template <std::size_t N>
static void setf(VlWide<N>& s, uint32_t lsb, uint32_t w, uint64_t v) {
  for (uint32_t i = 0; i < w; ++i) {
    const uint32_t p = lsb + i, bit = 1u << (p % 32);
    if ((v >> i) & 1) s[p / 32] |= bit; else s[p / 32] &= ~bit;
  }
}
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
    top_.op_valid = 0;
    top_.op_fire = 0;
    top_.start_valid = 0;
    top_.coming = 0;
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
    constexpr uint32_t WID_W = 31 - __builtin_clz(VX_CFG_NUM_WARPS);
    constexpr uint32_t ROW_W = LMEM_LOG - 7;
    for (uint32_t b = 0; b < NB; ++b) {
      const auto& o = in.op[b];
      setf(top_.op_valid, b, 1, o.valid);
      setf(top_.op_first, b, 1, o.first);
      setf(top_.op_wid, b * WID_W, WID_W, o.wid);
      setf(top_.op_step_m, b * 4, 4, o.m);
      setf(top_.op_step_n, b * 5, 5, o.n);
      setf(top_.op_step_k, b * 4, 4, o.k);
      setf(top_.op_cd_nregs, b * 2, 2, o.cd);
      setf(top_.op_packed, b, 1, o.packed);
      setf(top_.op_esize16, b, 1, o.esize16);
      setf(top_.op_desc_a, b * 64, 64, o.da);
      setf(top_.op_desc_b, b * 64, 64, o.db);
      setf(top_.op_slot_base, b * LMEM_LOG, LMEM_LOG, o.base);
    }
    top_.op_fire = 0;
    top_.start_valid = in.start_valid;
    top_.start_wid = in.start_wid;
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w)
      setf(top_.coming, w, 1, in.coming[w]);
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
    for (uint32_t b = 0; b < NB; ++b) {
      out.ready[b] = (top_.op_ready >> b) & 1;
      if (!out.ready[b]) continue;
      for (uint32_t w = 0; w < 32; ++w)
        out.a[b][w] = top_.op_a[32 * b + w];
      for (uint32_t w = 0; w < 16; ++w)
        out.b[b][w] = top_.op_b[32 * b + 16 * (in.op[b].n & 1) + w];
    }
  }

  void clock(const bool fire[NB]) override {
    for (uint32_t b = 0; b < NB; ++b)
      setf(top_.op_fire, b, 1, fire[b]);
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
