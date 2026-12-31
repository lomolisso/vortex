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

// An L2 slice of the GPU as a simulation object: LtcLane between the channels
// of the crossbars, the memory controller, the hub and the partition links.

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <vx_hash.h>
#include "cache.h"
#include "ltc_lane.h"
#include "noc_adapter.h"

namespace vortex {

class L2SliceUnit : public SimObject<L2SliceUnit> {
public:
  SimChannel<LinkFlit<NocReqPkt>> ReqIn;       // the crossbar's buffer
  SimChannel<LinkFlit<NocRspPkt>> RspOut;
  SimChannel<MemReq> MemReqOut;                // DRAM; answers are for reads only
  SimChannel<MemRsp> MemRspIn;
  SimChannel<l2_ports::MemReq> HubReqOut;      // the rest, every packet is answered
  SimChannel<l2_ports::MemRsp> HubRspIn;
  // By link, to PartPort::topology().far().
  std::vector<SimChannel<PartPort::Beat>> LinkOut;
  std::vector<SimChannel<PartPort::Beat>> LinkIn;

  // See PartPort. Kept over resets.
  std::function<void(const PartPort::Foreign&)> on_foreign;

  // `index` counts in the partition; `credits`: request flits that wait here.
  L2SliceUnit(const SimContext& ctx, const char* name, uint32_t part, uint32_t index, uint32_t credits)
    : SimObject<L2SliceUnit>(ctx, name)
    , ReqIn(this, credits)
    , RspOut(this)
    , MemReqOut(this)
    , MemRspIn(this)
    , HubReqOut(this)
    , HubRspIn(this)
    , LinkOut(PartTopology{noc_shape().parts}.links(), SimChannel<PartPort::Beat>(this))
    , LinkIn(PartTopology{noc_shape().parts}.links(), SimChannel<PartPort::Beat>(this, beats_on_wires()))
    , shape_(noc_shape())
    , self_{part, packet_ref::SLICE, index} {
    static_assert(VX_CFG_L2_SLICE_MEM_BYTES == VX_CFG_MEM_BLOCK_SIZE, "the slices use the memory bus at its full width");
    this->on_reset();
  }

  // Something is on its way through the slice. What only waits in a channel is
  // the platform's to know.
  bool busy() const { return !asleep_; }

  const LtcLane& lane() const { return *lane_; }

  // Writes all that memory does not have. The slice has to be at rest.
  void flush_begin() {
    __assert(flush_ == NONE, "one flush at a time");
    flush_ = ASKED;
    this->tick_wake();
  }
  bool flush_done() const { return flush_ == NONE; }

  // The counters that today's caches share. A slice counts its misses for
  // reads, atomics and partial stores together, and nothing of the time that
  // memory takes.
  Cache::PerfStats perf_stats() const {
    const auto& p = lane_->perf();
    Cache::PerfStats s;
    for (uint32_t i = 0; i < shape_.parts; ++i) {
      s.reads  += p.reads[i] + p.atomics[i];
      s.writes += p.writes[i];
    }
    s.read_misses = p.misses;
    s.evictions   = p.mem_writes;
    s.bank_stalls = p.wait[l2_ports::NO_LINE] + p.wait[l2_ports::NO_WAY];
    s.mshr_stalls = p.wait[l2_ports::NO_ENTRY] + p.wait[l2_ports::NO_RECORD];
    return s;
  }

protected:
  void on_reset() {
    lane_ = std::make_unique<LtcLane>(L2Config{}, PartLinkConfig{}, shape_, self_);
    lane_->port().on_foreign = [this](const PartPort::Foreign& f) {
      if (on_foreign)
        on_foreign(f);
    };
    ticked_ = 0;
    flush_ = NONE;
    asleep_ = false;
  }

  void on_tick() {
    const uint64_t now = SimPlatform::instance().cycles();
    if (now > ticked_)
      lane_->skip(now - ticked_);
    ticked_ = now + 1;

    for (uint32_t k = 0; k < LinkIn.size(); ++k) {
      for (; !LinkIn.at(k).empty(); LinkIn.at(k).pop())
        lane_->arrive(k, LinkIn.at(k).peek());
    }

    LtcLane::In in;
    const bool open = this->open(now);
    if (flush_ == ASKED && ReqIn.empty()) {
      in.req_valid = true;
      in.req = this->flush();
    } else if (!ReqIn.empty() && open) {
      in.req_valid = true;
      in.req = this->flit(ReqIn.peek());
    }
    in.rsp_ready      = (flush_ == SENT) || !RspOut.full();
    in.dram_req_ready = !MemReqOut.full();
    in.dram_rsp_valid = !MemRspIn.empty();
    if (in.dram_rsp_valid) {
      const auto& r = MemRspIn.peek();
      in.dram_rsp.tag = r.tag;
      std::copy(r.data->begin(), r.data->end(), in.dram_rsp.data.begin());
    }
    in.hub_req_ready = !HubReqOut.full();
    in.hub_rsp_valid = !HubRspIn.empty();
    if (in.hub_rsp_valid)
      in.hub_rsp = HubRspIn.peek();

    auto out = lane_->eval(in);

    if (in.req_valid && out.req_ready) {
      if (flush_ == ASKED && ReqIn.empty())
        flush_ = SENT;
      else
        ReqIn.pop();
    }
    if (out.rsp_valid && in.rsp_ready) {
      if (flush_ == SENT) {
        __assert(out.rsp.hdr.op == packet_ref::ACK && out.rsp.trace == FLUSH_TRACE, "a reply behind the last flush");
        flush_ = NONE;
      } else {
        auto pkt = std::make_shared<NocRspPkt>();
        pkt->hdr   = out.rsp.hdr;
        pkt->trace = out.rsp.trace;
        pkt->data  = out.rsp.data;
        RspOut.send(LinkFlit<NocRspPkt>{pkt, 0, 1}, 0);
      }
    }
    if (out.dram_req_valid && in.dram_req_ready)
      MemReqOut.send(this->mem_req(out.dram_req), 0);
    if (out.dram_rsp_ready)
      MemRspIn.pop();
    if (out.hub_req_valid && in.hub_req_ready)
      HubReqOut.send(out.hub_req, 0);
    if (out.hub_rsp_ready)
      HubRspIn.pop();

    lane_->tick([this](uint32_t link, const PartPort::Beat& b, uint32_t cycles) { LinkOut.at(link).send(b, cycles); });

    asleep_ = (flush_ != ASKED) && ReqIn.size() == 0 && MemRspIn.size() == 0 && HubRspIn.size() == 0
           && std::all_of(LinkIn.begin(), LinkIn.end(), [](const auto& c) { return c.size() == 0; })
           && lane_->idle();
    if (asleep_)
      this->tick_sleep();
  }

private:
  enum Flush { NONE, ASKED, SENT };

  static constexpr uint64_t FLUSH_TRACE = ~uint64_t(0);

  // Each cycle brings at most one beat of each kind.
  static uint32_t beats_on_wires() {
    PartTopology t{noc_shape().parts};
    PartLinkConfig c;
    uint32_t cycles = 1;
    for (const auto& l : {c.req_link(t), c.rsp_link(t)})
      cycles = std::max<uint32_t>(cycles, l.flit_cycles() + l.wire_cycles());
    return 4 * (cycles + 1);
  }

  // For the tests of the order between slices: the last one takes a request
  // each NOC_TEST_SLOW_SLICE cycles, as in VX_ltc.sv.
  bool open(uint64_t cycle) const {
  #ifdef NOC_TEST_SLOW_SLICE
    return self_.index != shape_.part_slices - 1 || cycle % NOC_TEST_SLOW_SLICE == 0;
  #else
    __unused(cycle);
    return true;
  #endif
  }

  static l2_ports::ReqFlit flit(const LinkFlit<NocReqPkt>& in) {
    using namespace packet_ref;
    const auto& pkt = *in.pkt;
    const auto& h = pkt.hdr;
    __assert(h.op != RD_PUSH, "nobody packs a push's receivers yet");
    l2_ports::ReqFlit f;
    f.hdr   = h;
    f.head  = in.head();
    f.tail  = in.tail();
    f.trace = pkt.trace;
    if (has_payload(h.op) && h.smask != 0) {
      const uint32_t mask = has_mask_flit(h.op, h.bytes);
      if (in.seq < mask) {
        for (uint32_t b = 0; b < LINE_SIZE; ++b)
          f.data[b / 8] |= uint8_t(pkt.mask[b]) << (b % 8);
      } else {
        std::copy_n(&pkt.data[kth_sector(h.smask, in.seq - mask) * SECTOR_SIZE], SECTOR_SIZE, f.data.begin());
      }
    }
    return f;
  }

  l2_ports::ReqFlit flush() const {
    l2_ports::ReqFlit f;
    f.hdr.op    = packet_ref::FLUSH;
    f.hdr.scope = packet_ref::SCOPE_GPU;
    f.hdr.rqst  = packet_ref::Node{self_.part, packet_ref::SM, 0};
    f.hdr.ret   = f.hdr.rqst;
    f.hdr.home  = {self_.part, self_.index};
    f.hdr.dst   = self_;
    f.head = f.tail = true;
    f.trace = FLUSH_TRACE;
    return f;
  }

  // The memory below the L2 works on places, the slice and the hub on addresses.
  static MemReq mem_req(const MemBusReq& r) {
    MemReq req(r.write ? MemOp::ST : MemOp::LD, vx_hash_place(r.addr));
    req.tag      = r.tag;
    req.uuid     = r.trace;
    req.flags.io = r.io;
    if (r.write) {
      req.data = make_mem_block();
      std::copy_n(r.data.begin(), VX_CFG_MEM_BLOCK_SIZE, req.data->begin());
      for (uint32_t b = 0; b < VX_CFG_MEM_BLOCK_SIZE; ++b)
        req.byteen |= uint64_t(r.bytes[b]) << b;
    }
    return req;
  }

  packet_ref::Shape shape_;
  packet_ref::Node  self_;
  std::unique_ptr<LtcLane> lane_;
  uint64_t ticked_ = 0;                // cycles that the lane has done
  Flush    flush_ = NONE;
  bool     asleep_ = false;

  friend class SimObject<L2SliceUnit>;
};

} // namespace vortex
