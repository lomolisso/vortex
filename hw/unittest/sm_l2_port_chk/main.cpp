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

// VX_sm_l2_port seen from outside; the checks and the cases are port_chk.h's.

#include "vl_simulator.h"
#include "VVX_sm_l2_port_top.h"
#include "port_chk.h"

using namespace port_chk;

// Element `i` of a packed port, `width` bits each.
template <typename T>
static void put(T& port, uint32_t i, uint32_t width, uint64_t value) {
  auto* p = reinterpret_cast<uint8_t*>(&port);
  for (uint32_t b = 0; b < width; ++b) {
    const uint32_t at = i * width + b;
    p[at / 8] = uint8_t((p[at / 8] & ~(1u << (at % 8))) | (((value >> b) & 1) << (at % 8)));
  }
}

template <typename T>
static uint8_t* raw(T& port) { return reinterpret_cast<uint8_t*>(&port); }

int main(int argc, char** argv) {
  static constexpr uint32_t CODE[] = {0, 2, 4, 5, 7};   // READ, WRITE, ADD, FENCE, FLUSH
  Verilated::commandArgs(argc, argv);
  vl_simulator<VVX_sm_l2_port_top> sim;
  auto* t = sim.operator->();
  Checker c(1);
  uint64_t ticks = 0;
  Bytes whole;
  whole.set();

  Cases(c).all([&]() {
    t->src_valid = 0;
    t->req_ready = 0;
    t->rsp_valid = 0;
    t->ans_ready = 0;
    ticks = sim.reset(ticks);
    for (bool on = true; on;) {
      c.begin();
      for (uint32_t s = 0; s < SRCS; ++s) {
        auto* a = c.offer(s);
        put(t->src_valid, s, 1, a != nullptr);
        put(t->ans_ready, s, 1, c.taker(s));
        if (!a)
          continue;
        put(t->src_op, s, 4, CODE[a->op]);
        put(t->src_aop, s, 8, (a->op == ADD) ? 2 : 0);
        put(t->src_tag, s, 16, a->tag);
        put(t->src_line, s, 64, a->line);
        put(t->src_hart, s, 32, (SM * VX_CFG_NUM_WARPS + a->warp) * VX_CFG_NUM_THREADS + a->thread);
        for (uint32_t b = 0; b < LINE; ++b)
          put(t->src_byteen, s * LINE + b, 1, a->bytes[b]);
        std::memcpy(raw(t->src_data) + s * LINE, a->data.data(), LINE);
      }
      t->src_unsigned = 0;
      t->src_io = 0;
      t->req_ready = c.lane();
      auto* r = c.reply();
      t->rsp_valid = (r != nullptr);
      if (r) {
        t->rsp_tag   = r->tag;
        t->rsp_smask = r->smask;
        std::memcpy(raw(t->rsp_data), r->data.data(), LINE);
      }
      t->eval();

      if (t->req_valid && t->req_ready) {
        Flit f;
        f.head  = t->req_head;     f.tail   = t->req_tail;
        f.op    = t->req_op;       f.tag    = t->req_tag;    f.addr  = t->req_addr;
        f.part  = t->req_rqst_part; f.index = t->req_rqst_index;
        f.smask = t->req_smask;    f.bytes  = t->req_bytes;
        f.first = t->req_first;    f.last   = t->req_last;
        f.aop   = t->req_aop;      f.esize  = t->req_esize;
        f.warp  = t->req_warp;     f.thread = t->req_thread;
        std::memcpy(f.data.data(), raw(t->req_data), SECTOR);
        c.flit(f);
      }
      for (uint32_t s = 0; s < SRCS; ++s) {
        if ((t->ans_valid >> s) & (t->ans_ready >> s) & 1) {
          Line data;
          uint16_t tag;
          std::memcpy(data.data(), raw(t->ans_data) + s * LINE, LINE);
          std::memcpy(&tag, raw(t->ans_tag) + s * 2, 2);
          c.answered(s, tag, data, whole);
        }
      }
      if (t->rsp_valid && t->rsp_ready)
        c.reply_taken();
      for (uint32_t s = 0; s < SRCS; ++s) {
        if ((t->src_valid >> s) & (t->src_ready >> s) & 1)
          c.accepted(s);
      }
      on = c.end(t->empty);
      ticks = sim.step(ticks, 2);
    }
  });
  return c.report("sm_l2_port_chk, RTL");
}
