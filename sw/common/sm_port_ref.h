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

// Golden model of an H100-shaped SM's port to the L2: the egress link sends
// one flit (one sector) per cycle per EGRESS_BYTES / FLIT, each request a
// packet of flits by the SM port's format; the ingress link takes the replies.
// Messages between SMs have a port of their own (sm2sm_port). SimX, the RTL
// testbench and the host test run this one model; shapes come from SmPortCfg,
// never VX_config.h.
//
// One cycle of either model: pushes test their admission against the state
// at the start of the cycle and become visible to the next cycle's tick; a
// tick sends the cycle's flits of the head present at its start, then lets it
// leave if its last flit is sent and its sink is ready.

#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>

namespace vortex {
namespace sm_port_ref {

// The port's output register toward the L2 and its input register from it
// (VX_sm_port out_buf / in_buf, two entries each): one stage each way on every
// L2 access.
constexpr uint32_t SM_PORT_OUT_STAGES = 1;
constexpr uint32_t SM_PORT_IN_STAGES  = 1;
constexpr uint32_t SM_PORT_REG_DEPTH  = 2;

// The request FIFO is the serialiser's skid: the packet on the link and the
// next one, so the link never idles on its own ready loop. A backlog waits
// where it is made (the L1's egress queue and MSHRs, the LSU queue).
constexpr uint32_t SM_REQ_FIFO_DEPTH = 2;

enum class SmItem {
  WriteLine,  // global write of one line (L1 write-through, TMA bulk store)
  ReadLine,   // global read or L2 prefetch of one line (any sectors)
  Atomic,     // global atomic, one lane with its operands
  Fence       // fence toward the L2
};

struct SmPortCfg {
  uint32_t egress_bytes;   // egress link bytes per cycle
  uint32_t flit_bytes;     // one flit = one sector
  uint32_t ingress_bytes;  // ingress port bytes per cycle
};

// Sectors of a line with any / every byte enabled.
inline uint32_t touched_sectors(const uint8_t* byteen, uint32_t line_bytes, uint32_t sector_bytes) {
  uint32_t n = 0;
  for (uint32_t s = 0; s < line_bytes / sector_bytes; ++s) {
    bool any = false;
    for (uint32_t b = 0; b < sector_bytes; ++b)
      any |= (byteen[s * sector_bytes + b] != 0);
    n += any;
  }
  return n;
}

inline uint32_t full_sectors(const uint8_t* byteen, uint32_t line_bytes, uint32_t sector_bytes) {
  uint32_t n = 0;
  for (uint32_t s = 0; s < line_bytes / sector_bytes; ++s) {
    bool all = true;
    for (uint32_t b = 0; b < sector_bytes; ++b)
      all &= (byteen[s * sector_bytes + b] != 0);
    n += all;
  }
  return n;
}

// A packet's flits; the header rides in the link's side field. A write sends
// its touched sectors, then the line's byte mask as one more flit when a
// touched sector is partial; any other packet is one flit (a read's or a
// fence's header, an atomic's operand sector).
inline uint32_t sm_packet_flits(SmItem kind, const uint8_t* byteen, uint32_t line_bytes, const SmPortCfg& cfg) {
  if (kind != SmItem::WriteLine)
    return 1;
  uint32_t t = touched_sectors(byteen, line_bytes, cfg.flit_bytes);
  uint32_t f = full_sectors(byteen, line_bytes, cfg.flit_bytes);
  return std::max<uint32_t>(t + (t != f ? 1 : 0), 1);
}

struct SmEgressItem {
  uint32_t flits = 0;   // packet length on the link
  uint64_t id = 0;
};

class SmEgressRef {
public:
  explicit SmEgressRef(const SmPortCfg& cfg)
    : units_(cfg.egress_bytes / cfg.flit_bytes) {
    this->reset();
  }

  void reset() {
    q_.clear();
    staged_.clear();
    sent_ = 0;
  }

  uint32_t units() const { return units_; }
  uint32_t cap() const { return SM_REQ_FIFO_DEPTH; }

  bool can_push() const { return staged_.empty() && q_.size() < SM_REQ_FIFO_DEPTH; }
  void push(const SmEgressItem& it) { staged_.push_back(it); }

  bool empty() const { return q_.empty() && staged_.empty(); }

  // True when a packet leaves this cycle, *out being that packet.
  bool tick(bool ready, SmEgressItem* out) {
    bool pop = false;
    if (!q_.empty()) {
      sent_ = std::min(sent_ + units_, q_.front().flits);
      if (sent_ == q_.front().flits && ready) {
        pop = true;
        *out = q_.front();
        sent_ = 0;
        q_.pop_front();
      }
    }
    q_.insert(q_.end(), staged_.begin(), staged_.end());
    staged_.clear();
    return pop;
  }

private:
  uint32_t units_;
  std::deque<SmEgressItem> q_;
  std::vector<SmEgressItem> staged_;
  uint32_t sent_;
};

// The ingress link: each cycle's sectors pay for the reply at the head, which
// leaves once paid and accepted. What a cycle has left over prepays the next
// reply; an idle link keeps nothing.
class SmIngressRef {
public:
  explicit SmIngressRef(const SmPortCfg& cfg)
    : units_(cfg.ingress_bytes / cfg.flit_bytes) {
    this->reset();
  }

  void reset() { bank_ = 0; }

  uint32_t units() const { return units_; }

  // valid/sectors: the head at the start of the cycle (0 sectors: a reply
  // without data); ready: its sink. True when the head leaves this cycle.
  bool tick(bool valid, uint32_t sectors, bool ready) {
    if (!valid) {
      bank_ = 0;
      return false;
    }
    if (sectors != 0)
      bank_ = std::min(bank_ + units_, sectors + units_ - 1);
    if (bank_ < sectors || !ready)
      return false;
    bank_ -= sectors;
    return true;
  }

private:
  uint32_t units_;
  uint32_t bank_;
};

} // namespace sm_port_ref
} // namespace vortex
