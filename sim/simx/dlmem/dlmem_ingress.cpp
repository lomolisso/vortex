// Copyright © 2019-2026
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

#include "dlmem_ingress.h"
#include <cstring>
#include "mem_block_pool.h"

using namespace vortex;

DlmemIngress::DlmemIngress(const SimContext& ctx, const char* name, const Config& config)
  : SimObject<DlmemIngress>(ctx, name)
  , NetReqIn(this, 1)
  , LmemReqOut(this)
  , LmemRspIn(this)
  , NetRspOut(this)
#ifdef VX_CFG_EXT_DXA_ENABLE
  , LmemDmaOut(DMA_BLOCKS, this)
  , SlotIn(this, 4 * VX_CFG_NUM_WARPS + 8)
#endif
  , config_(config)
  , slots_(config.num_slots)
  , acks_({config.num_sms, VX_CFG_DSM_ACK_THRESHOLD, VX_CFG_DSM_ACK_FLUSH})
#ifdef VX_CFG_EXT_DXA_ENABLE
  , slot_valid_(VX_CFG_NUM_WARPS, false)
#endif
{
  __assert(config.num_slots != 0, "ingress without slots");
}

void DlmemIngress::on_reset() {
  for (auto& s : slots_) {
    s = Slot();
  }
  done_.clear();
  acks_.reset();
#ifdef VX_CFG_EXT_DXA_ENABLE
  std::fill(slot_valid_.begin(), slot_valid_.end(), false);
  line_cx_ = Complete();
  done_cx_ = Complete();
#endif
}

uint32_t DlmemIngress::busy_slots() const {
  uint32_t n = 0;
  for (auto& s : slots_) {
    n += s.busy;
  }
  return n;
}

bool DlmemIngress::empty() const {
  return this->busy_slots() == 0 && acks_.empty()
      && LmemReqOut.size() == 0
#ifdef VX_CFG_EXT_DXA_ENABLE
      && this->dma_empty() && line_cx_.bytes == 0 && done_cx_.bytes == 0
#endif
      && NetRspOut.size() == 0;
}

#ifdef VX_CFG_EXT_DXA_ENABLE
void DlmemIngress::check_slot(const DlmemReqPkt& pkt) const {
  if (pkt.tag < slot_valid_.size() && slot_valid_.at(pkt.tag))
    return;
  std::cerr << SimPlatform::instance().cycles() << ": *** " << this->name()
            << " DXA write into a retired CTA slot: " << pkt << std::endl;
  std::abort();
}

bool DlmemIngress::dma_empty() const {
  for (auto& ch : LmemDmaOut) {
    if (ch.size() != 0)
      return false;
  }
  return true;
}

bool DlmemIngress::accept_line(const DlmemReqPkt& pkt) {
  // One mbarrier's bytes are added up at a time.
  if (line_cx_.bytes != 0 || (done_cx_.bytes != 0 && done_cx_.addr != pkt.mbar_addr))
    return false;
  // Nor does a line overtake an older request to its own line.
  for (auto& s : slots_) {
    if (s.busy && !s.done && s.line == pkt.lmem_addr / packet_ref::LINE_SIZE)
      return false;
  }
  if (pkt.dxa)
    this->check_slot(pkt);
  uint32_t bytes = 0;
  for (uint32_t i = 0; i < DMA_BLOCKS; ++i) {
    const uint32_t base = i * VX_CFG_MEM_BLOCK_SIZE;
    uint64_t byteen = 0;
    std::shared_ptr<mem_block_t> blk;
    if (pkt.line) {
      blk = make_mem_block();
      for (uint32_t b = 0; b < VX_CFG_MEM_BLOCK_SIZE; ++b) {
        byteen |= uint64_t(pkt.line->mask[base + b]) << b;
        blk->at(b) = pkt.line->data[base + b];
      }
    } else if ((pkt.lmem_addr % packet_ref::LINE_SIZE) / VX_CFG_MEM_BLOCK_SIZE == i) {
      byteen = pkt.byteen;
      blk = pkt.data;
    }
    if (byteen == 0)
      continue;
    bytes += __builtin_popcountll(byteen);
    const uint64_t line = pkt.lmem_addr & ~uint64_t(packet_ref::LINE_SIZE - 1);
    MemReq req(MemOp::ST, config_.lmem_base + line + base, blk, byteen, 0, 0, pkt.uuid);
    req.flags.dma  = 1;
    req.dxa.remote = true;
    req.dxa.slot   = pkt.tag;
    LmemDmaOut.at(i).send(req, 0);
  }
  line_cx_ = {pkt.mbar_addr, bytes, pkt.uuid};
  DT(3, this->name() << " line in: " << pkt);
  return true;
}

// A line completes its bytes once the array has it. While the atomic path is
// busy the bytes of further lines for the same mbarrier are added up.
void DlmemIngress::complete_lines() {
  if (line_cx_.bytes != 0 && this->dma_empty()
   && (done_cx_.bytes == 0 || done_cx_.addr == line_cx_.addr)) {
    line_cx_.bytes += done_cx_.bytes;
    done_cx_ = line_cx_;
    line_cx_ = Complete();
  }
}
#endif

void DlmemIngress::on_tick() {
  // All three stages read the state registered at the start of the cycle: a
  // slot freed by the injection is reusable next cycle, and a completion
  // pushed by the local-memory response is injected next cycle.
#ifdef VX_CFG_EXT_DXA_ENABLE
  bool lmem_req_taken = false;
  while (!SlotIn.empty()) {
    const auto& e = SlotIn.peek();
    if (e.kind == CtaSlotEvt::ADMIT) {
      slot_valid_.at(e.slot) = true;
    } else if (e.kind == CtaSlotEvt::FREE) {
      slot_valid_.at(e.slot) = false;
    }
    SlotIn.pop();
  }
  this->complete_lines();
  if (done_cx_.bytes != 0 && !this->cx_valid() && !LmemReqOut.full()) {
    LmemReqOut.send(this->complete_tx(done_cx_.addr, done_cx_.bytes, slots_.size(), done_cx_.uuid), 1);
    done_cx_ = Complete();
    lmem_req_taken = true;
  }
  // Later requests wait until the local memory has taken the line before them.
  const bool line_waits = (line_cx_.bytes != 0);
  if (line_waits) {
    // no request can start
  } else if (!NetReqIn.empty() && NetReqIn.peek().op == MemOp::ST && NetReqIn.peek().mbar_valid) {
    if (this->accept_line(NetReqIn.peek()))
      NetReqIn.pop();
  } else if (lmem_req_taken) {
    // a new request waits
  } else
#endif
  // The head completion's complete_tx takes the request buffer first.
  if (this->cx_valid()) {
    // a new request waits
  } else
  // Accept a request into the lowest free slot, its response space reserved.
  if (!NetReqIn.empty() && !LmemReqOut.full()) {
    int32_t s = -1;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
      if (!slots_[i].busy) {
        s = i;
        break;
      }
    }
    if (s >= 0) {
      auto& pkt = NetReqIn.peek();
      auto& slot = slots_[s];
      slot.busy = true;
      slot.src  = pkt.src;
      slot.tag  = pkt.tag;
      slot.ack  = (pkt.op == MemOp::ST) && !pkt.mbar_valid;
      slot.line = pkt.lmem_addr / packet_ref::LINE_SIZE;
      slot.data = nullptr;
      slot.uuid = pkt.uuid;
      MemReq req(pkt.op, config_.lmem_base + pkt.lmem_addr, pkt.data, pkt.byteen,
                 uint32_t(s), pkt.hart_id, pkt.uuid);
      req.amo_cmp = pkt.amo_cmp;
      req.flags = pkt.flags;
      req.flags.local = 1;
      // The store's response is its bank-commit ack.
      req.flags.strsp = (pkt.op == MemOp::ST);
      if (pkt.mbar_valid) {
      #ifdef VX_CFG_EXT_DXA_ENABLE
        if (pkt.dxa)
          this->check_slot(pkt);
      #endif
        slot.mbar      = true;
        slot.mbar_addr = pkt.mbar_addr;
        slot.bytes     = __builtin_popcountll(pkt.byteen);
      }
      LmemReqOut.send(req, 1);
      DT(4, this->name() << " accept slot" << s << ": " << pkt);
      NetReqIn.pop();
    }
  }

  // Retire the oldest completion. An access with an mbarrier is done with its
  // complete_tx.
  bool cx_ok = true;
  if (this->cx_valid()) {
    cx_ok = false;
    if (!LmemReqOut.full()) {
      const uint32_t s = done_.front();
      auto& slot = slots_.at(s);
      auto req = this->complete_tx(slot.mbar_addr, slot.bytes, slots_.size() + s, slot.uuid);
      LmemReqOut.send(req, 1);
      DT(4, this->name() << " complete_tx slot" << s << ": " << req);
      slots_.at(s).cx_sent = true;
      cx_ok = true;
    }
  }
  // A due count takes the reply output before new data does, so a full counter
  // does not wait behind a stream of loads.
  const int32_t due = acks_.due();
  const bool send_ack = (due >= 0) && !NetRspOut.full();
  bool count_store = false;
  Slot head;
  if (cx_ok && !done_.empty()) {
    const uint32_t s = done_.front();
    head = slots_.at(s);
    count_store = head.ack && acks_.room(head.src, head.tag);
    const bool send_data = !head.ack && !head.mbar && (due < 0) && !NetRspOut.full();
    if (send_data) {
      DlmemRspPkt rsp;
      rsp.dst  = head.src;
      rsp.tag  = head.tag;
      rsp.data = head.data;
      rsp.uuid = head.uuid;
      NetRspOut.send(rsp, 1);
      DT(4, this->name() << " inject slot" << s << ": " << rsp);
    }
    if (count_store || head.mbar || send_data) {
      slots_.at(s) = Slot();
      done_.pop_front();
    }
  }
  if (send_ack) {
    DlmemRspPkt rsp;
    rsp.dst   = acks_.src_of(due);
    rsp.ack   = true;
    rsp.tag   = acks_.phase_of(due);
    rsp.count = acks_.count(due);
    NetRspOut.send(rsp, 1);
    DT(4, this->name() << " acknowledge: " << rsp);
  }
  acks_.eval(SimPlatform::instance().cycles(), send_ack, count_store, head.src, head.tag);

  // Local-memory responses are never refused: their slot is already held.
  if (!LmemRspIn.empty()) {
    auto& rsp = LmemRspIn.peek();
    uint32_t s = uint32_t(rsp.tag);
    // A complete_tx answers too, past the slot tags; it is dropped.
    if (s >= slots_.size()) {
      LmemRspIn.pop();
      __assert(LmemRspIn.empty(), "ingress: two local-memory responses in one cycle");
      return;
    }
    __assert(s < slots_.size() && slots_[s].busy, "ingress: response for a free slot");
    slots_[s].data = rsp.data;
    slots_[s].done = true;
    done_.push_back(s);
    __assert(done_.size() <= slots_.size(), "ingress: completion FIFO overflow");
    LmemRspIn.pop();
    __assert(LmemRspIn.empty(), "ingress: two local-memory responses in one cycle");
  }

#ifdef VX_CFG_EXT_DXA_ENABLE
  if (SlotIn.size() != 0 || line_cx_.bytes != 0 || done_cx_.bytes != 0) {
    return;
  }
#endif
  if (NetReqIn.size() == 0 && LmemRspIn.size() == 0 && done_.empty() && acks_.empty()) {
    this->tick_sleep();
  }
}

// The completion FIFO's head is an async access whose complete_tx has not left.
bool DlmemIngress::cx_valid() const {
  if (done_.empty())
    return false;
  const auto& slot = slots_.at(done_.front());
  return slot.mbar && !slot.cx_sent;
}

// A tag past the slots drops the response.
MemReq DlmemIngress::complete_tx(uint64_t addr, uint32_t bytes, uint32_t tag, uint64_t uuid) const {
  const uint32_t off = uint32_t(addr & (VX_CFG_MEM_BLOCK_SIZE - 1));
  auto blk = make_mem_block();
  std::memset(blk->data(), 0, blk->size());
  const uint64_t add = bytes;
  std::memcpy(blk->data() + off, &add, sizeof(add));
  MemReq req(MemOp::MBAR_COMPLETE_TX, config_.lmem_base + addr, blk, uint64_t(0xff) << off, tag, 0, uuid);
  req.flags.local = 1;
  return req;
}
