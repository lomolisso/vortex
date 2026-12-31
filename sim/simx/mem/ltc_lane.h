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

// What VX_ltc.sv holds for each of its slices, cycle by cycle: the slice, its
// ends of the partition links, its channel to DRAM and its lane to the hub.

#include "l2_slice.h"
#include "noc_mem_bus.h"
#include "part_link.h"

namespace vortex {

class LtcLane {
public:
  struct In {
    bool req_valid = false;               // from the crossbars
    l2_ports::ReqFlit req;
    bool rsp_ready = false;
    bool dram_req_ready = false;
    bool dram_rsp_valid = false;
    MemBusRsp dram_rsp;
    bool hub_req_ready = false;
    bool hub_rsp_valid = false;
    l2_ports::MemRsp hub_rsp;
  };

  struct Out {
    bool req_ready = false;
    bool rsp_valid = false;
    l2_ports::RspFlit rsp;
    bool dram_req_valid = false;
    MemBusReq dram_req;
    bool dram_rsp_ready = false;          // both answers: only if there is one
    bool hub_req_valid = false;
    l2_ports::MemReq hub_req;             // packets of the slice's memory side
    bool hub_rsp_ready = false;
    l2_ports::Commit commit[l2_ports::MAX_LANES];
  };

  LtcLane(const L2Config& config, const PartLinkConfig& links, const packet_ref::Shape& shape, const packet_ref::Node& self)
    : slice_(config, shape, self), port_(links, shape, self.part, self.index), bus_(config.mem_bytes), answers_(ANSWERS) {}

  // Once per cycle, between the arrive()s of this cycle and tick().
  Out eval(const In& in) {
    using namespace l2_ports;
    l2_ports::In s;
    s.req_valid[XBAR] = in.req_valid;
    s.req[XBAR]       = in.req;
    s.rsp_ready[XBAR] = in.rsp_ready;
    port_.show(s);
    l2_ports::MemRsp dram_rsp;
    bool dram = bus_.answer(in.dram_rsp_valid ? &in.dram_rsp : nullptr, dram_rsp);
    int  from = answers_.pick((uint32_t(dram) << DRAM) | (uint32_t(in.hub_rsp_valid) << HUB));
    s.mem_rsp_valid = (from >= 0);
    if (s.mem_rsp_valid)
      s.mem_rsp = (from == HUB) ? in.hub_rsp : dram_rsp;

    Out out;
    auto o = slice_.eval(s);
    port_.offer(o, s);
    if (o.mem_req_valid) {
      // The slice marks its requests in the lowest bits of their tag. They stay
      // in order, so one that waits for the hub holds up those behind it.
      if ((o.mem_req.hdr.tag & 3) == L2Slice::IO) {
        out.hub_req_valid = true;
        out.hub_req       = o.mem_req;
        s.mem_req_ready   = in.hub_req_ready;
      } else {
        out.dram_req_valid = bus_.request(o.mem_req, out.dram_req);
        s.mem_req_ready    = out.dram_req_valid && in.dram_req_ready && bus_.took(o.mem_req);
      }
    }
    o = slice_.eval(s);
    port_.taken(o);
    if (s.mem_rsp_valid && o.mem_rsp_ready) {
      out.dram_rsp_ready = (from == DRAM) && bus_.answered();
      out.hub_rsp_ready  = (from == HUB);
      answers_.taken(true);
    }
    out.req_ready = o.req_ready[XBAR];
    out.rsp_valid = o.rsp_valid[XBAR];
    out.rsp       = o.rsp[XBAR];
    std::copy(std::begin(o.commit), std::end(o.commit), std::begin(out.commit));
    return out;
  }

  // The clock edge; `leave` as for PartPort::tick().
  template <typename Leave>
  void tick(Leave&& leave) {
    slice_.tick();
    bus_.tick();
    port_.tick(leave);
  }

  void arrive(uint32_t link, const PartPort::Beat& b) { port_.arrive(link, b); }

  // As L2Slice's.
  bool idle() const { return slice_.idle() && port_.idle() && bus_.idle(); }
  void skip(uint64_t cycles) {
    slice_.skip(cycles);
    port_.skip(cycles);
  }

  const l2_ports::Perf& perf() const { return slice_.perf(); }
  const PartPort& port() const { return port_; }
  PartPort& port() { return port_; }

private:
  enum Answer : int { DRAM = 0, HUB = 1, ANSWERS = 2 };

  L2Slice   slice_;
  PartPort  port_;
  NocMemBus bus_;
  PartMerge answers_;
};

} // namespace vortex
