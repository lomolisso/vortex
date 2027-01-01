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

// SimX twin of the bench of an SM's port (hw/unittest/sm_l2_port): the same
// cases, compared in the same cycles.

#include "mem/sm_l2_port.h"
#include "port_cases.h"

#include <cstring>

using namespace vortex;
using namespace port_cases;

static constexpr uint32_t CID = VX_CFG_NUM_SMS - 1;

// A cycle passes in these steps: the sources show their requests, the port
// answers, the L2 replies, the port answers, and the takers end the cycle.
struct Bench {
  World w{NocPort::node(CID), 3};
  std::unique_ptr<SmL2Port> port;
  bool playing = false;

  static uint32_t tag(const Asked& a, uint32_t half) { return a.tag * 2 + half; }

  std::vector<MemReq> blocks(const Asked& a) const {
    std::vector<MemReq> out;
    const uint64_t hart = (uint64_t(CID) * WARPS + a.ask.warp) * THREADS + a.ask.thread;
    for (uint32_t half = 0; half < 2; ++half) {
      uint64_t mask = 0;
      for (uint32_t b = 0; b < NOC_HALF; ++b)
        mask |= uint64_t(a.fence() || a.ask.bytes[half * NOC_HALF + b]) << b;
      if (mask == 0)
        continue;
      MemReq req(MemOp::LD, a.ask.line * pr::LINE_SIZE + half * NOC_HALF);
      req.byteen  = mask;
      req.tag     = tag(a, half);
      req.hart_id = hart;
      req.uuid    = a.uuid();
      req.flags.io = a.io();
      switch (a.ask.op) {
      case pr::WR:     req.op = MemOp::ST; break;
      case pr::FLUSH:  req.op = MemOp::FLUSH; break;
      case pr::FENCE:  req.flags.fence = 1; break;
      case pr::AT_RET: req.op = noc_amo_op(a.ask.aop); req.flags.amo_unsigned = a.is_unsigned; break;
      default: break;
      }
      req.data = make_mem_block();
      std::copy_n(a.data.begin() + half * NOC_HALF, NOC_HALF, req.data->begin());
      out.push_back(req);
    }
    for (uint32_t i = 0; i + 1 < out.size(); ++i)
      sm_port_more(out.at(i));
    return out;
  }

  void sources() {
    if (!playing)
      return;
    w.begin();
    for (uint32_t s = 0; s < SRCS; ++s) {
      w.compare(port->req()->ready(s), !w.offered(s) || w.fresh(s), "a source's room");
      if (w.fresh(s)) {
        for (auto& b : this->blocks(*w.offered(s)))
          port->req()->In.at(s).send(b, 0);
      }
    }
  }

  void l2() {
    if (!playing)
      return;
    const bool ready = port->rsp()->ready();
    w.compare(ready, w.ref.rsp_ready(), "the reply lane's ready");
    auto& r = w.reply();
    if (r && ready) {
      auto pkt = std::make_shared<NocRspPkt>();
      pkt->hdr.op    = pr::DATA;
      pkt->hdr.dst   = w.self;
      pkt->hdr.tag   = r->tag;
      pkt->hdr.smask = r->smask;
      pkt->data      = r->data;
      port->rsp()->In.send(LinkFlit<NocRspPkt>{pkt, 0, 1}, 0);
    }
  }

  void takers() {
    if (!playing)
      return;
    auto& ref = w.ref;
    for (uint32_t s = 0; s < SRCS; ++s)
      w.compare(port->req()->ready(s), !w.offered(s) || w.pushed() == int(s), "the sources' ready");

    auto& flits = port->req()->Out;
    w.compare(flits.size(), ref.req_valid(), "a flit");
    if (ref.req_valid() && !flits.empty()) {
      auto& f = flits.peek();
      auto want = ref.req().hdr;
      want.tag = ref.tag();
      w.compare(f.seq, ref.seq(), "the flit's place");
      w.compare(f.len, ref.len(), "the packet's length");
      w.check(pr::values(noc_shape(), f.pkt->hdr) == pr::values(noc_shape(), want), "another header");
      w.compare(f.pkt->trace, ref.req().req->uuid(), "trace");
      if (pr::has_payload(want.op)) {
        w.check(f.pkt->mask == ref.req().req->ask.bytes, "another byte mask");
        for (uint32_t k = 0; k < pr::SECTORS; ++k) {
          const uint32_t at = k * pr::SECTOR_SIZE;
          w.check(!((want.smask >> k) & 1)
               || std::memcmp(&f.pkt->data.at(at), &ref.req().req->data.at(at), pr::SECTOR_SIZE) == 0, "another payload");
        }
      }
      if (w.lane())
        flits.pop();
    }

    auto& a = ref.answer();
    for (uint32_t s = 0; s < SRCS; ++s) {
      auto& out = port->rsp()->Out.at(s);
      auto want = (a && a->to.src == s) ? this->blocks(*a->to.req) : std::vector<MemReq>();
      w.compare(out.size(), want.size(), "an answer");
      if (want.empty() || out.size() != want.size() || !w.taker(s))
        continue;
      for (auto& b : want) {
        auto& got = out.peek();
        const uint32_t at = b.addr % pr::LINE_SIZE;
        w.compare(got.tag, b.tag, "the answer's tag");
        w.compare(got.uuid, b.uuid, "the answer's trace");
        w.check(std::memcmp(got.data->data(), &a->rsp->data.at(at), NOC_HALF) == 0, "another answer");
        out.pop();
      }
    }
    w.end();
    playing = !w.done() && w.errors < 20;
  }
};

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

int main() {
  auto& platform = SimPlatform::instance();
  Bench b;
  Step::Create("sources", [&]() { b.sources(); });
  b.port = std::make_unique<SmL2Port>("port", SRCS, 1, CID, nullptr);
  Step::Create("l2", [&]() { b.l2(); });
  b.port->create_reply();
  Step::Create("takers", [&]() { b.takers(); });

  Cases(b.w, [&]() {
    platform.reset();
    b.playing = true;
    for (uint64_t cycles = 0; b.playing; ++cycles) {
      if (cycles == 2000000) {
        b.w.check(false, "the port stands still");
        break;
      }
      platform.tick();
    }
    b.playing = false;
    platform.tick();
    b.w.check(b.port->empty(), "the port keeps something");
  }).all();
  std::printf("%s: %lu checks, %lu errors, %u entries\n", b.w.errors ? "FAILED" : "PASSED",
              (unsigned long)b.w.checks, (unsigned long)b.w.errors, ENTRIES);
  return b.w.errors != 0;
}
