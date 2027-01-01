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

// SimX's SmL2Port seen from outside; the checks and the cases are port_chk.h's.

#include "mem/sm_l2_port.h"
#include "port_chk.h"

using namespace vortex;
using port_chk::Checker;

static constexpr uint32_t HALF = 64;   // SimX moves a line as two blocks

class Step : public SimObject<Step> {
public:
  Step(const SimContext& ctx, const char* name, std::function<void()> what)
    : SimObject<Step>(ctx, name)
    , what_(std::move(what)) {}

protected:
  void on_tick() { what_(); }

private:
  std::function<void()> what_;

  friend class SimObject<Step>;
};

struct Bench {
  Checker c{1};
  std::unique_ptr<SmL2Port> port;
  bool on = false;

  void sources() {
    if (!on)
      return;
    c.begin();
    for (uint32_t s = 0; s < port_chk::SRCS; ++s) {
      if (!c.offer(s) || !c.fresh(s))
        continue;
      auto& a = *c.offer(s);
      std::vector<MemReq> blocks;
      for (uint32_t half = 0; half < 2; ++half) {
        uint64_t mask = 0;
        for (uint32_t b = 0; b < HALF; ++b)
          mask |= uint64_t(a.bytes[half * HALF + b]) << b;
        if (mask == 0)
          continue;
        MemReq r(MemOp::LD, a.line * port_chk::LINE + half * HALF);
        r.byteen  = mask;
        r.tag     = a.tag * 2 + half;
        r.hart_id = (port_chk::SM * VX_CFG_NUM_WARPS + a.warp) * VX_CFG_NUM_THREADS + a.thread;
        switch (a.op) {
        case port_chk::WRITE: r.op = MemOp::ST; break;
        case port_chk::ADD:   r.op = MemOp::AMO_ADD; break;
        case port_chk::FLUSH: r.op = MemOp::FLUSH; break;
        case port_chk::FENCE: r.flags.fence = 1; break;
        default: break;
        }
        r.data = make_mem_block();
        std::copy_n(a.data.begin() + half * HALF, HALF, r.data->begin());
        blocks.push_back(r);
      }
      for (size_t i = 0; i + 1 < blocks.size(); ++i)
        sm_port_more(blocks[i]);
      for (auto& r : blocks)
        port->req()->In.at(s).send(r, 0);
    }
  }

  void l2() {
    if (!on)
      return;
    auto* r = c.reply();
    if (!r || !port->rsp()->ready())
      return;
    auto pkt = std::make_shared<NocRspPkt>();
    pkt->hdr.op    = packet_ref::DATA;
    pkt->hdr.dst   = NocPort::node(port_chk::SM);
    pkt->hdr.tag   = r->tag;
    pkt->hdr.smask = r->smask;
    std::copy(r->data.begin(), r->data.end(), pkt->data.begin());
    port->rsp()->In.send(LinkFlit<NocRspPkt>{pkt, 0, 1}, 0);
    c.reply_taken();
  }

  // A packet of SimX is one object: its flits are cut here as the format says,
  // a mask flit first, then the sectors that the header names.
  void flit() {
    auto& lane = port->req()->Out;
    if (lane.empty() || !c.lane())
      return;
    const auto cur = lane.peek();
    auto& h = cur.pkt->hdr;
    port_chk::Flit f;
    f.head  = (cur.seq == 0);  f.tail  = (cur.seq + 1 == cur.len);
    f.op    = h.op;            f.tag   = h.tag;    f.addr  = h.addr;
    f.part  = h.rqst.part;     f.index = h.rqst.index;
    f.smask = h.smask;         f.bytes = h.bytes;
    f.first = h.aux.first;     f.last  = h.aux.last;
    f.aop   = h.aux.aop;       f.esize = h.aux.esize;
    f.warp  = h.aux.warp;      f.thread = h.aux.thread;
    f.mask  = &cur.pkt->mask;
    if (h.bytes == 2 && cur.seq == 0) {
      for (uint32_t b = 0; b < port_chk::LINE; ++b)
        f.data[b / 8] |= uint8_t(cur.pkt->mask[b] << (b % 8));
    } else {
      uint32_t skip = cur.seq - (h.bytes == 2);
      for (uint32_t s = 0; s < 4; ++s) {
        if (((h.smask >> s) & 1) && skip-- == 0)
          std::copy_n(cur.pkt->data.begin() + s * port_chk::SECTOR, port_chk::SECTOR, f.data.begin());
      }
    }
    c.flit(f);
    lane.pop();
  }

  void takers() {
    if (!on)
      return;
    this->flit();
    for (uint32_t s = 0; s < port_chk::SRCS; ++s) {
      auto& out = port->rsp()->Out.at(s);
      if (!c.taker(s))
        continue;
      while (!out.empty()) {
        const uint32_t tag = out.peek().tag / 2;
        port_chk::Line data{};
        port_chk::Bytes have;
        while (!out.empty() && out.peek().tag / 2 == tag) {
          const auto& b = out.peek();
          const uint32_t at = (b.tag % 2) * HALF;
          c.check(!have[at], "a block twice");
          std::copy_n(b.data->begin(), HALF, data.begin() + at);
          for (uint32_t i = 0; i < HALF; ++i)
            have[at + i] = true;
          out.pop();
        }
        c.answered(s, tag, data, have);
      }
    }
    for (uint32_t s = 0; s < port_chk::SRCS; ++s) {
      if (c.offer(s) && port->req()->ready(s))
        c.accepted(s);
    }
    on = c.end(port->empty());
  }
};

int main() {
  auto& platform = SimPlatform::instance();
  Bench b;
  Step::Create("sources", [&]() { b.sources(); });
  b.port = std::make_unique<SmL2Port>("port", port_chk::SRCS, 1, port_chk::SM, nullptr);
  Step::Create("l2", [&]() { b.l2(); });
  b.port->create_reply();
  Step::Create("takers", [&]() { b.takers(); });

  port_chk::Cases(b.c).all([&]() {
    platform.reset();
    b.on = true;
    while (b.on)
      platform.tick();
    platform.tick();
  });
  return b.c.report("sm_l2_port_chk, SimX");
}
