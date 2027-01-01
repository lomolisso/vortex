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

#include <memory>
#include <string>
#include "traffic_stats.h"
#include "types.h"
#include "simobject.h"
#include "dlmem/dlmem_types.h"
#ifdef VX_CFG_NOC_ADAPTER_ENABLE
#include "mem/noc_adapter.h"
#endif

namespace vortex {

// Counts what crosses a channel, for sim/common/traffic_stats.h. A callback sees a
// packet as it is delivered and changes nothing.
namespace traffic {

inline TrafficClass class_of(MemOp op, const MemFlags& flags) {
  if (flags.fence || flags.inval || op == MemOp::FLUSH)
    return TrafficClass::Other;
  if (memop_is_atomic(op) || memop_is_mbar(op))
    return TrafficClass::Atomic;
  return (op == MemOp::ST) ? TrafficClass::Write : TrafficClass::Read;
}

// Lanes of the shared memory or the L1.
inline void tap(SimChannel<LsuReq>& ch, const char* level, const char* client, const std::string& place) {
  uint32_t unit = TrafficStats::open(level, client, place);
  ch.tx_callback([unit](const LsuReq& req, uint64_t cycle) {
    uint32_t bytes = 0;
    for (uint32_t i = 0; i < req.mask.size(); ++i) {
      if (req.mask.test(i)) {
        bytes += __builtin_popcountll(req.byteen.at(i));
      }
    }
    auto cls = class_of(req.op, req.flags);
    TrafficStats::add_bytes(unit, cycle, cls, (cls == TrafficClass::Other) ? 0 : bytes);
  });
}

// Messages of one SM to others.
inline void tap(SimChannel<DlmemReqPkt>& ch, const char* level, const char* client, const std::string& place) {
  uint32_t unit = TrafficStats::open(level, client, place);
  ch.tx_callback([unit](const DlmemReqPkt& req, uint64_t cycle) {
    uint32_t bytes = __builtin_popcountll(req.byteen);
  #ifdef VX_CFG_EXT_DXA_ENABLE
    if (req.line) {
      bytes = uint32_t(req.line->mask.count());
    }
  #endif
    TrafficStats::add_bytes(unit, cycle, class_of(req.op, req.flags), bytes);
  });
}

// One memory block of the L2 or the DRAM; returns its counted bytes.
inline uint32_t add_block(uint32_t unit, uint64_t cycle, const MemReq& req) {
  uint32_t byteen[2] = {uint32_t(req.byteen), uint32_t(req.byteen >> 32)};
  return TrafficStats::add_line(unit, cycle, class_of(req.op, req.flags), req.addr, byteen, VX_CFG_MEM_BLOCK_SIZE);
}

// A line of the SM's port arrives as its touched blocks; `more` says that one follows.
template <typename More>
inline void tap_line(SimChannel<MemReq>& ch, const char* level, const char* client, const std::string& place, More more) {
  struct Line {
    uint32_t unit;
    uint32_t byteen[VX_CFG_DCACHE_LINE_SIZE / 32] = {};
  };
  auto line = std::make_shared<Line>();
  line->unit = TrafficStats::open(level, client, place);
  ch.tx_callback([line, more](const MemReq& req, uint64_t cycle) {
    // the enables belong to the block, whatever word of it the address names; a read without any takes it whole
    uint32_t w = (req.addr % VX_CFG_DCACHE_LINE_SIZE) / VX_CFG_MEM_BLOCK_SIZE * (VX_CFG_MEM_BLOCK_SIZE / 32);
    auto cls = class_of(req.op, req.flags);
    uint64_t byteen = (cls == TrafficClass::Read && req.byteen == 0) ? ~uint64_t(0) : req.byteen;
    line->byteen[w]     |= uint32_t(byteen);
    line->byteen[w + 1] |= uint32_t(byteen >> 32);
    if (!more(req)) {
      TrafficStats::add_line(line->unit, cycle, cls,
                             req.addr & ~uint64_t(VX_CFG_DCACHE_LINE_SIZE - 1), line->byteen, VX_CFG_DCACHE_LINE_SIZE);
      std::fill(std::begin(line->byteen), std::end(line->byteen), 0);
    }
  });
}

#ifdef VX_CFG_NOC_ADAPTER_ENABLE
// The request packets that an L2 slice takes (hw/rtl/noc/VX_traffic_packet.sv); `slice` counts
// over the GPU. A packet that only passes on its way to another partition counts there.
inline void tap_packets(SimChannel<LinkFlit<NocReqPkt>>& ch, const char* level, const char* client,
                        const std::string& place, uint32_t slice) {
  uint32_t unit = TrafficStats::open(level, client, place);
  ch.tx_callback([unit, slice](const LinkFlit<NocReqPkt>& flit, uint64_t cycle) {
    auto& h = flit.pkt->hdr;
    if (!flit.tail() || h.home.part != slice / (VX_CFG_NUM_SLICES / VX_CFG_NUM_PARTITIONS))
      return;
    TrafficClass cls = TrafficClass::Other;
    switch (h.op) {
    case packet_ref::RD: case packet_ref::RD_PUSH: cls = TrafficClass::Read;   break;
    case packet_ref::WR:                           cls = TrafficClass::Write;  break;
    case packet_ref::AT: case packet_ref::AT_RET:  cls = TrafficClass::Atomic; break;
    default: break;
    }
    auto mask = packet_ref::has_mask_flit(h.op, h.bytes) ? flit.pkt->mask
              : packet_ref::byte_mask(h.smask, packet_ref::has_payload(h.op) ? uint32_t(h.bytes) : uint32_t(packet_ref::BYTES_SECTORS),
                                      h.aux.first, h.aux.last);
    uint32_t byteen[packet_ref::LINE_SIZE / 32] = {};
    for (uint32_t b = 0; b < packet_ref::LINE_SIZE; ++b) {
      byteen[b / 32] |= uint32_t(mask[b]) << (b % 32);
    }
    TrafficStats::add_packet(unit, cycle, cls, byteen, packet_ref::LINE_SIZE, slice, h.rqst.part != h.home.part);
  });
}
#endif

} // namespace traffic
} // namespace vortex
