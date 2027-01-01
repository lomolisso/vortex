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

// VX_sm_l2_port against sm_l2_port_ref.h in every cycle; the cases are
// port_cases.h's.

#include "vl_simulator.h"
#include "VVX_sm_l2_port_top.h"
#include "port_cases.h"

#include <cstring>

using namespace port_cases;

// Bits [at, at+width) of a port, however wide Verilator made it.
template <typename T>
static void put(T& port, uint32_t at, uint32_t width, uint64_t value) {
  for (uint32_t b = 0; b < width; ++b) {
    auto* words = reinterpret_cast<uint8_t*>(&port);
    const uint32_t i = at + b;
    words[i / 8] = (words[i / 8] & ~(1u << (i % 8))) | (((value >> b) & 1) << (i % 8));
  }
}

template <typename T>
static uint64_t get(const T& port, uint32_t at, uint32_t width) {
  uint64_t v = 0;
  auto* words = reinterpret_cast<const uint8_t*>(&port);
  for (uint32_t b = 0; b < width; ++b)
    v |= uint64_t((words[(at + b) / 8] >> ((at + b) % 8)) & 1) << b;
  return v;
}

template <typename T>
static uint8_t* bytes(T& port) {
  return reinterpret_cast<uint8_t*>(&port);
}

class Bench {
public:
  Bench() : t_(sim_.operator->()), w_(node(), 3) {}

  int all() {
    Cases(w_, [this]() { this->play(); }).all();
    std::printf("%s: %lu checks, %lu errors, %u entries\n", w_.errors ? "FAILED" : "PASSED",
                (unsigned long)w_.checks, (unsigned long)w_.errors, ENTRIES);
    return w_.errors != 0;
  }

private:
  static constexpr uint32_t SMS      = VX_CFG_NUM_SMS;
  static constexpr uint32_t PART_SMS = SMS / VX_CFG_NUM_PARTITIONS;

  static packet_ref::Node node() {
    return {(SMS - 1) / PART_SMS, packet_ref::SM, (SMS - 1) % PART_SMS};
  }

  void play() {
    t_->src_valid = 0;
    t_->req_ready = 0;
    t_->rsp_valid = 0;
    t_->ans_ready = 0;
    ticks_ = sim_.reset(ticks_);
    for (uint64_t cycles = 0; !w_.done() && w_.errors < 20; ++cycles) {
      if (cycles == 2000000) {
        w_.check(false, "the port stands still");
        break;
      }
      w_.begin();
      this->drive();
      t_->eval();
      this->compare();
      w_.end();
      ticks_ = sim_.step(ticks_, 2);
    }
  }

  void drive() {
    for (uint32_t s = 0; s < SRCS; ++s) {
      auto* a = w_.offered(s);
      put(t_->src_valid, s, 1, a != nullptr);
      put(t_->ans_ready, s, 1, w_.taker(s));
      if (!a)
        continue;
      put(t_->src_io, s, 1, a->io());
      put(t_->src_unsigned, s, 1, a->is_unsigned);
      put(t_->src_op, 4 * s, 4, a->ask.op);
      put(t_->src_aop, 8 * s, 8, a->ask.aop);
      put(t_->src_tag, 16 * s, 16, a->tag);
      put(t_->src_line, 64 * s, 64, a->ask.line);
      put(t_->src_hart, 32 * s, 32, (uint64_t(SMS - 1) * WARPS + a->ask.warp) * THREADS + a->ask.thread);
      for (uint32_t b = 0; b < pr::LINE_SIZE; ++b)
        put(t_->src_byteen, pr::LINE_SIZE * s + b, 1, a->fence() || a->ask.bytes[b]);
      std::memcpy(bytes(t_->src_data) + pr::LINE_SIZE * s, a->data.data(), pr::LINE_SIZE);
    }
    t_->req_ready = w_.lane();
    t_->rsp_valid = bool(w_.reply());
    if (auto& r = w_.reply()) {
      t_->rsp_tag   = r->tag;
      t_->rsp_smask = r->smask;
      std::memcpy(bytes(t_->rsp_data), r->data.data(), pr::LINE_SIZE);
    }
  }

  void compare() {
    auto& ref = w_.ref;
    const int src = w_.pushed();
    w_.compare(t_->src_ready, (src < 0) ? 0 : 1u << src, "the sources' ready");
    w_.compare(t_->acc_valid, src == 1, "the engine's event");
    if (src == 1) {
      w_.compare(t_->acc_tag, w_.offered(1)->tag, "the event's tag");
      w_.compare(t_->acc_amo, w_.offered(1)->ask.op == pr::AT_RET, "the event's atomic");
    }
    w_.compare(t_->rsp_ready, ref.rsp_ready(), "the reply lane's ready");
    w_.compare(t_->empty, ref.empty(), "empty");

    w_.compare(t_->req_valid, ref.req_valid(), "a flit");
    if (ref.req_valid()) {
      auto& h = ref.req().hdr;
      w_.compare(t_->req_head, ref.seq() == 0, "head");
      w_.compare(t_->req_tail, ref.seq() + 1 == ref.len(), "tail");
      w_.compare(t_->req_op, h.op, "op");
      w_.compare(t_->req_rqst_part, h.rqst.part, "rqst.part");
      w_.compare(t_->req_rqst_index, h.rqst.index, "rqst.index");
      w_.compare(t_->req_ret_self, 1, "ret");
      w_.compare(t_->req_no_dst, 1, "an empty dst and home");
      w_.compare(t_->req_tag, ref.tag(), "tag");
      w_.compare(t_->req_addr, h.addr, "addr");
      w_.compare(t_->req_smask, h.smask, "smask");
      w_.compare(t_->req_bytes, h.bytes, "bytes");
      w_.compare(t_->req_scope, h.scope, "scope");
      w_.compare(t_->req_rest, 0, "ackw and hint");
      w_.compare(t_->req_aop, h.aux.aop, "aop");
      w_.compare(t_->req_esize, h.aux.esize, "esize");
      w_.compare(t_->req_ekind, h.aux.ekind, "ekind");
      w_.compare(t_->req_warp, h.aux.warp, "warp");
      w_.compare(t_->req_thread, h.aux.thread, "thread");
      w_.compare(t_->req_first, h.aux.first, "first");
      w_.compare(t_->req_last, h.aux.last, "last");
      w_.compare(t_->req_trace, ref.req().req->uuid() & uuid_mask(), "trace");
      if (pr::has_payload(h.op)) {
        uint8_t want[pr::SECTOR_SIZE];
        w_.flit_data(want);
        w_.check(std::memcmp(bytes(t_->req_data), want, sizeof(want)) == 0, "another payload");
      }
    }

    auto& a = ref.answer();
    w_.compare(t_->ans_valid, a ? 1u << a->to.src : 0, "an answer");
    if (a) {
      const uint32_t s = a->to.src;
      w_.compare(get(t_->ans_tag, 16 * s, 16), a->to.req->tag, "the answer's tag");
      w_.compare(get(t_->ans_trace, 64 * s, 64), a->to.req->uuid() & uuid_mask(), "the answer's trace");
      w_.check(std::memcmp(bytes(t_->ans_data) + pr::LINE_SIZE * s, a->rsp->data.data(), pr::LINE_SIZE) == 0,
               "another answer");
    }
  }

  // A build without debug output carries one bit of the trace id.
  uint64_t uuid_mask() const { return (uint64_t(1) << t_->uuid_bits) - 1; }

  vl_simulator<VVX_sm_l2_port_top> sim_;
  VVX_sm_l2_port_top* t_;
  World w_;
  uint64_t ticks_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench bench;
  return bench.all();
}
