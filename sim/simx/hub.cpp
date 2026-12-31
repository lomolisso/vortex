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
#include "hub.h"
#include "constants.h"
#include "hier_table.h"
#include "mem_packet.h"

using namespace vortex;

#ifdef VX_CFG_NOC_XBAR_ENABLE

namespace {

uint32_t blocks_of(uint32_t smask) {
  constexpr uint32_t sectors = packet_ref::SECTORS / HubLane::BLOCKS;
  uint32_t n = 0;
  for (uint32_t b = 0; b < HubLane::BLOCKS; ++b)
    n += ((smask >> (b * sectors)) & ((1u << sectors) - 1)) != 0;
  return n;
}

} // namespace

HubCore::HubCore(const SimContext& ctx, const char* name, uint32_t lanes)
  : SimObject<HubCore>(ctx, name)
  , req_in(lanes, SimChannel<HubReqFlit>(this, HubLane::req().credits[0]))
  , rsp_out(lanes, this)
  , mem_req_out(this)
  , mem_rsp_in(this)
  , lanes_(lanes)
  , tag_bits_(std::max(1u, packet_ref::clog2(VX_CFG_L2_SLICE_IOS)) + 2)
  , bus_(VX_CFG_L2_SLICE_MEM_BYTES) {
  static_assert(VX_CFG_L2_SLICE_MEM_BYTES == VX_CFG_MEM_BLOCK_SIZE, "the hub uses the memory bus at its full width");
  static_assert(VX_CFG_NOC_HUB_ROOM >= HubLane::BLOCKS, "VX_CFG_NOC_HUB_ROOM must hold the answers of one line");
}

void HubCore::on_reset() {
  bus_ = NocMemBus(VX_CFG_L2_SLICE_MEM_BYTES);
  buffer_.clear();
  answers_.clear();
  free_  = VX_CFG_NOC_HUB_ROOM;
  first_ = 0;
  lock_  = -1;
  sent_  = false;
}

// The lane whose flit is next: in turns, and a packet stays until its last one.
int HubCore::next() const {
  if (lock_ >= 0)
    return req_in.at(lock_).empty() ? -1 : lock_;
  for (uint32_t i = 0; i < lanes_; ++i) {
    uint32_t k = (first_ + i) % lanes_;
    if (!req_in.at(k).empty())
      return k;
  }
  return -1;
}

void HubCore::on_tick() {
  // A link keeps its flit until the last phit is out; only then the next answer comes.
  if (sent_) {
    auto& front = answers_.front();
    if (rsp_out.at(front.hdr.tag >> tag_bits_).size() == 0) {
      answers_.pop_front();
      ++free_;
      sent_ = false;
    }
  }
  const bool has_answer = !answers_.empty() && !sent_;
  const bool has_place  = buffer_.size() < 2;

  if (!mem_rsp_in.empty() || !bus_.idle()) {
    MemBusRsp back;
    if (!mem_rsp_in.empty()) {
      const auto& r = mem_rsp_in.peek();
      back.tag = r.tag;
      std::copy(r.data->begin(), r.data->end(), back.data.begin());
    }
    l2_ports::MemRsp r;
    if (bus_.answer(mem_rsp_in.empty() ? nullptr : &back, r)) {
      __assert(answers_.size() < VX_CFG_NOC_HUB_ROOM, "hub: an answer without room");
      answers_.push_back(r);
      if (bus_.answered())
        mem_rsp_in.pop();
    }
  }

  if (!buffer_.empty() && free_ >= HubLane::BLOCKS && !mem_req_out.full()) {
    const auto& f = buffer_.front();
    MemBusReq b;
    if (bus_.request(f, b)) {
      mem_req_out.send(to_mem_req(b), 0);
      if (bus_.took(f)) {
        if (f.tail)
          free_ -= (f.hdr.op == packet_ref::WR) ? 1 : blocks_of(f.hdr.smask);
        buffer_.pop_front();
      }
    }
  }

  // An offered packet is a chosen one, also while the buffer is full, as in VX_part_merge.
  int k = this->next();
  if (k >= 0 && lock_ < 0) {
    first_ = (k + 1) % lanes_;
    lock_ = k;
  }
  if (k >= 0 && has_place) {
    const auto& in = req_in.at(k).peek();
    l2_ports::MemReq f = *in.pkt;
    __assert((f.hdr.tag & 3) == 2 && (f.hdr.tag >> tag_bits_) == 0, "hub: not an I/O request of a slice");
    f.head = in.head();
    f.tail = in.tail();
    f.hdr.tag |= uint32_t(k) << tag_bits_;
    lock_ = f.tail ? -1 : k;
    buffer_.push_back(f);
    req_in.at(k).pop();
  }

  if (has_answer) {
    auto pkt = std::make_shared<l2_ports::MemRsp>(answers_.front());
    const uint32_t lane = pkt->hdr.tag >> tag_bits_;
    pkt->hdr.tag &= (1u << tag_bits_) - 1;
    rsp_out.at(lane).send(HubRspFlit{pkt, 0, 1}, 0);
    sent_ = true;
  }

  bus_.tick();

  if (this->busy() || mem_rsp_in.size() != 0)
    return;
  for (auto& in : req_in) {
    if (in.size() != 0)
      return;
  }
  this->tick_sleep();
}

Hub::Hub(const SimContext& ctx, const char* name, uint32_t lanes)
  : SimObject<Hub>(ctx, name) {
  HIER_ROW("HIER VX_hub 0 in Vortex 0: %d lanes\n", lanes);
  const std::string prefix = std::string(name) + "-";
  for (uint32_t s = 0; s < lanes; ++s)
    rx_.push_back(ReqEnd::Create((prefix + "req" + std::to_string(s)).c_str(), HubLane::req()));
  core_ = HubCore::Create((prefix + "core").c_str(), lanes);
  for (uint32_t s = 0; s < lanes; ++s) {
    tx_.push_back(RspEnd::Create((prefix + "rsp" + std::to_string(s)).c_str(), HubLane::rsp()));
    rx_.at(s)->Out.at(0).bind(&core_->req_in.at(s));
    core_->rsp_out.at(s).bind(&tx_.back()->In.at(0));
  }
}

void MemRspSplit::on_tick() {
  if (In.empty())
    return;
  MemRsp rsp = In.peek();
  auto& out = Out.at(rsp.tag & 1);
  if (out.full())
    return;
  rsp.tag >>= 1;
  out.send(rsp, 0);
  In.pop();
}

#endif
