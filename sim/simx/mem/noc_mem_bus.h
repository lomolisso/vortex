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

// From the memory packets of an L2 slice to a memory bus of the same width,
// cycle by cycle as hw/rtl/noc/VX_noc_mem_bus.sv. The bus answers reads only,
// in any order; a write packet gets its ACK here once the bus has taken all of it.

#include <l2_ports.h>

#include <algorithm>
#include <cassert>
#include <deque>

namespace vortex {

struct MemBusReq {
  bool     write = false, io = false;
  uint64_t addr = 0;                     // of the block's first byte
  uint32_t tag = 0;
  uint64_t trace = 0;
  packet_ref::Line     data{};           // the block's at the bottom, its byte enables too
  packet_ref::ByteMask bytes;
};

struct MemBusRsp {
  uint32_t tag = 0;
  packet_ref::Line data{};
};

class NocMemBus {
public:
  explicit NocMemBus(uint32_t bytes, uint32_t acks = 4)
    : bytes_(bytes), sectors_(bytes / packet_ref::SECTOR_SIZE), blocks_(packet_ref::LINE_SIZE / bytes)
    , block_bits_(std::max(1u, packet_ref::clog2(blocks_))), acks_max_(acks) {}

  // What the bus is asked for the flit that the slice shows; false if nothing.
  bool request(const l2_ports::MemReq& f, MemBusReq& r) const {
    const auto& h = f.hdr;
    assert((h.op == packet_ref::RD || h.op == packet_ref::WR) && h.smask != 0 && "a packet that memory does not know");
    uint32_t todo = this->todo(h.smask), b = packet_ref::kth_sector(todo, 0);
    r.write = (h.op == packet_ref::WR);
    if (r.write && (todo & (todo - 1)) == 0 && acks_.size() == acks_max_)
      return false;
    assert(h.tag >> TAG_BITS == 0 && "a packet's tag has fewer bits");
    r.addr  = h.addr * packet_ref::LINE_SIZE + b * bytes_;
    r.io    = l2_ref::is_io(h.addr, ((1u << sectors_) - 1) << (b * sectors_));
    r.tag   = (((h.smask >> (b * sectors_)) & ((1u << sectors_) - 1)) << (TAG_BITS + block_bits_)) | (b << TAG_BITS) | h.tag;
    r.trace = f.trace;
    if (r.write) {
      r.data  = f.data;
      r.bytes = f.bytes;
    }
    return true;
  }

  // The bus took it. True if the slice's flit is done with: a read waits for
  // all its blocks.
  bool took(const l2_ports::MemReq& f) {
    uint32_t todo = this->todo(f.hdr.smask), rest = todo & (todo - 1);
    done_ = rest ? (done_ | (todo ^ rest)) : 0;
    bool write = (f.hdr.op == packet_ref::WR);
    if (write && rest == 0) {
      new_ack_ = true;
      ack_tag_ = f.hdr.tag;
    }
    return write || rest == 0;
  }

  // An answer for the slice, from the bus or an ACK, in turns.
  bool answer(const MemBusRsp* back, l2_ports::MemRsp& r) {
    pick_ = NONE;
    if (back && (acks_.empty() || !ack_turn_))
      pick_ = BUS;
    else if (!acks_.empty())
      pick_ = AN_ACK;
    if (pick_ == NONE)
      return false;
    r = l2_ports::MemRsp();
    if (pick_ == AN_ACK) {
      r.hdr.op  = packet_ref::ACK;
      r.hdr.tag = acks_.front();
      return true;
    }
    uint32_t tag = back->tag, b = (tag >> TAG_BITS) & (blocks_ - 1);
    r.hdr.op    = packet_ref::DATA;
    r.hdr.tag   = tag & ((1u << TAG_BITS) - 1);
    r.hdr.smask = (tag >> (TAG_BITS + block_bits_)) << (b * sectors_);
    r.data      = back->data;
    return true;
  }

  // The slice took it. True if it was the bus's.
  bool answered() {
    assert(pick_ != NONE);
    ack_turn_ = (pick_ == BUS);
    old_ack_  = (pick_ == AN_ACK);
    return pick_ == BUS;
  }

  void tick() {
    if (old_ack_)
      acks_.pop_front();
    if (new_ack_)
      acks_.push_back(ack_tag_);
    new_ack_ = old_ack_ = false;
  }

  bool idle() const { return acks_.empty() && done_ == 0 && !new_ack_ && !old_ack_; }

private:
  static constexpr uint32_t TAG_BITS = 12;    // of a packet's tag

  enum Pick : uint32_t { NONE, BUS, AN_ACK };

  // Blocks of a packet that the bus has not taken.
  uint32_t todo(uint32_t smask) const {
    uint32_t out = 0;
    for (uint32_t s = 0; s < packet_ref::SECTORS; ++s)
      out |= ((smask >> s) & 1) << (s / sectors_);
    return out & ~done_;
  }

  uint32_t bytes_, sectors_, blocks_, block_bits_, acks_max_;
  uint32_t done_ = 0;
  std::deque<uint32_t> acks_;
  bool     new_ack_ = false, old_ack_ = false, ack_turn_ = false;
  uint32_t ack_tag_ = 0;
  Pick     pick_ = NONE;
};

} // namespace vortex
