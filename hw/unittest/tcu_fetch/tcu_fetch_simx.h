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

#pragma once

// SimX's operand reader behind the bench's interface: its cycle is TcuTbuf's
// tick, then the tensor unit's.

#include "tcu/tcu_fetch.h"
#include "tcu_fetch_cases.h"

namespace tcu_fetch_cases {

class SimxFetch : public SimObject<SimxFetch>, public Engine {
public:
  // The request channel is TcuTbuf's; the reply channel holds one cycle's reply.
  SimChannel<SmSramRowRd>  req;
  SimChannel<SmSramRowRsp> rsp;

  SimxFetch(const SimContext& ctx) : SimObject<SimxFetch>(ctx, "tcu_fetch"), req(this), rsp(this) {}

  const char* name() const override { return "SimX"; }

  void eval(const Inputs& in, uint64_t rsp_tag, Outputs& out) override {
    in_ = &in;
    out_ = &out;
    if (in.rsp_valid) {
      SmSramRowRsp r;
      r.tag = rsp_tag;
      r.data.assign(in.rsp_data, in.rsp_data + ROW_BYTES);
      rsp.send(r, 0);
    }
    SimPlatform::instance().tick();
  }

  void clock(bool fire, bool start) override {
    if (fire) fetch_.fired();
    if (!start) return;
    const auto& i = in_->start;
    TcuOp op;
    op.esize = i.e16 ? 2 : 1;
    op.packed = i.packed;
    op.lg_n = i.lg_n;
    op.desc_a = i.da;
    op.desc_b = i.db;
    op.base = i.base;
    fetch_.start(op);
  }

protected:
  void on_reset() { fetch_.reset(); }

  void on_tick() {
    const uint64_t now = SimPlatform::instance().cycles();
    fetch_.tick(req, rsp, now);
    if (!req.empty()) {
      const auto& q = req.peek();
      auto& r = out_->req;
      r.valid = true;
      r.tag   = q.tag;
      r.is_b  = (q.tag >> 32) & 1;
      r.block = (q.tag >> 33) & 0x3f;
      r.slot  = (q.tag >> 40) & 0xff;
      for (uint32_t c = 0; c < COLS; ++c) {
        r.col[c] = (q.tag >> (4 * c)) & 0xf;
        r.row[c] = q.row.at(c);
      }
      if (in_->req_ready) req.pop();
    }
    out_->start_ready = !fetch_.full();
    out_->ready = fetch_.ready(now);
    if (!out_->ready) return;
    const auto s = fetch_.step();
    out_->step = Step{s.k, s.j, s.h, s.e};
    out_->last = fetch_.last();
    for (uint32_t b = 0; b < NB; ++b) {
      uint32_t aw[8][TcuFetch::KW], bw[4][TcuFetch::KW];
      fetch_.words(b, aw, bw);
      std::memcpy(out_->a[b], aw, sizeof(aw));
      std::memcpy(out_->b[b], bw, sizeof(bw));
    }
  }

private:
  TcuFetch      fetch_;
  const Inputs* in_ = nullptr;
  Outputs*      out_ = nullptr;

  friend class SimObject<SimxFetch>;
};

inline std::shared_ptr<SimxFetch> make_simx() {
  auto e = SimxFetch::Create();
  SimPlatform::instance().reset();
  return e;
}

} // namespace tcu_fetch_cases
