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

// SimX's fetch engine behind the bench's interface: its cycle is TcuTbuf's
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
    start_ = in.start_valid ? int32_t(in.start_wid) : -1;
  }

  void clock(const bool fire[NB]) override {
    for (uint32_t b = 0; b < NB; ++b) {
      if (fire[b]) fetch_.fired(b);
    }
    if (start_ >= 0)
      fetch_.warp_start(uint32_t(start_));
  }

protected:
  void on_reset() { fetch_.reset(); }

  void on_tick() {
    const uint64_t now = SimPlatform::instance().cycles();
    TcuFetch::Warps coming;
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w)
      coming.set(w, in_->coming[w]);
    fetch_.set_coming(coming);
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
    std::array<TcuH100Obs, NB> obs{};
    for (uint32_t b = 0; b < NB; ++b) {
      const auto& i = in_->op[b];
      auto& o = obs.at(b);
      o.valid = i.valid; o.first = i.first; o.a_smem = true; o.esize16 = i.esize16;
      o.step_m = i.m; o.step_n = i.n; o.step_k = i.k; o.cd_nregs = i.cd;
      o.wid = i.wid; o.packed = i.packed; o.desc_a = i.da; o.desc_b = i.db; o.slot_base = i.base;
    }
    const auto ready = fetch_.observe(obs, now);
    for (uint32_t b = 0; b < NB; ++b) {
      out_->ready[b] = ready.at(b);
      if (!ready.at(b)) continue;
      uint32_t aw[8][TcuFetch::KW], bw[4][TcuFetch::KW];
      fetch_.words(b, in_->op[b].n & 1, aw, bw);
      std::memcpy(out_->a[b], aw, sizeof(aw));
      std::memcpy(out_->b[b], bw, sizeof(bw));
    }
  }

private:
  TcuFetch      fetch_;
  const Inputs* in_ = nullptr;
  Outputs*      out_ = nullptr;
  int32_t       start_ = -1;

  friend class SimObject<SimxFetch>;
};

inline std::shared_ptr<SimxFetch> make_simx() {
  auto e = SimxFetch::Create();
  SimPlatform::instance().reset();
  return e;
}

} // namespace tcu_fetch_cases
