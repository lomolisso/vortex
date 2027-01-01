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

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <deque>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "types.h"
#include "sm_port_ref.h"

namespace vortex {

// A MemReq holds one memory block, so a source sends a line request as its
// touched blocks, lowest first, every one but the last marked here. MemFlags
// gives this bit to no field; the port clears it before the memory.
constexpr uint32_t SM_PORT_MORE_BIT = 1u << 31;

inline void sm_port_more(MemReq& req) {
  req.flags.raw |= SM_PORT_MORE_BIT;
}

inline bool sm_port_has_more(const MemReq& req) {
  return (req.flags.raw & SM_PORT_MORE_BIT) != 0;
}

inline sm_port_ref::SmPortCfg sm_port_cfg() {
  sm_port_ref::SmPortCfg c{};
  c.egress_bytes  = VX_CFG_SM_EGRESS_BYTES;
  c.flit_bytes    = VX_CFG_SM_EGRESS_BEAT;
  c.ingress_bytes = VX_CFG_SM_INGRESS_BYTES;
  return c;
}

// VX_sm_port + VX_sm_mem_adapter: one SM's port to the L2, its decisions those
// of sm_port_ref's SmEgressRef and SmIngressRef. The L1's and the TMA engine's
// line requests enter one in-order FIFO, one per cycle round robin over the
// sources, whose head has the egress link; a packet whose last flit is sent
// passes the output register, then leaves as one memory block per cycle; its
// reply blocks are gathered into one line and pass the input register and the
// ingress link.
//
// The memory tag carries what the reply needs on the way back: the source,
// the blocks sent and the sectors the reply brings into the SM.
class SmPort : public SimObject<SmPort> {
public:
  using Ptr = std::shared_ptr<SmPort>;

  enum { SRC_L1 = 0, SRC_TMA = 1, MAX_SRCS = 2 };

  struct Config {
    uint32_t num_srcs;
    uint32_t line_bytes;
  };

  std::vector<SimChannel<MemReq>> SrcReqIn;
  std::vector<SimChannel<MemRsp>> SrcRspOut;
  SimChannel<MemReq> MemReqOut;
  SimChannel<MemRsp> MemRspIn;
#ifdef VX_CFG_EXT_DXA_ENABLE
  // Each TMA request the request FIFO takes, as its head block.
  SimChannel<MemReq> TmaAccOut;
#endif

  SmPort(const SimContext& ctx, const char* name, const Config& config)
    : SimObject<SmPort>(ctx, name)
    , SrcReqIn(config.num_srcs, this)
    , SrcRspOut(config.num_srcs, this)
    , MemReqOut(this)
    , MemRspIn(this)
  #ifdef VX_CFG_EXT_DXA_ENABLE
    , TmaAccOut(this)
  #endif
    , config_(config)
    , cfg_(sm_port_cfg())
    , egress_(cfg_)
    , ingress_(cfg_)
    , sectors_(config.line_bytes / cfg_.flit_bytes)
    , blocks_(config.line_bytes / VX_CFG_MEM_BLOCK_SIZE) {
    if (config.num_srcs < 1 || config.num_srcs > MAX_SRCS)
      throw std::runtime_error("sm port: one L1 and at most one TMA source");
    if (cfg_.flit_bytes != VX_CFG_DCACHE_SECTOR_SIZE)
      throw std::runtime_error("sm port: the flit must be the L1 sector");
    if ((cfg_.egress_bytes % cfg_.flit_bytes) != 0 || (cfg_.ingress_bytes % cfg_.flit_bytes) != 0)
      throw std::runtime_error("sm port: the egress and ingress must be whole flits");
    if ((config.line_bytes % VX_CFG_MEM_BLOCK_SIZE) != 0 || (config.line_bytes % cfg_.flit_bytes) != 0)
      throw std::runtime_error("sm port: the line must be whole memory blocks and sectors");
    if (config.line_bytes > 8 * cfg_.flit_bytes)
      throw std::runtime_error("sm port: a line's byte mask must fit one flit");
    if (blocks_ > (1u << TAG_BLK_BITS))
      throw std::runtime_error("sm port: the line has more memory blocks than the memory tag holds");
  }

  // Replies still awaited from the memory are not this port's work.
  bool empty() const {
    for (auto& s : staged_) {
      if (!s.empty())
        return false;
    }
    // A send wakes the port in the cycle it is made, not in the one it lands,
    // so a packet still on its way to an input counts as work here: a port
    // that slept on it would never take it.
    for (auto& in : SrcReqIn) {
      if (in.size() != 0)
        return false;
    }
    return egress_.empty() && req_items_.empty() && out_reg_.empty() && in_reg_.empty()
        && MemReqOut.size() == 0 && MemRspIn.size() == 0;
  }

protected:
  void on_reset() {
    egress_.reset();
    ingress_.reset();
    for (auto& s : staged_)
      s.clear();
    req_items_.clear();
    out_reg_.clear();
    pend_.clear();
    pend_free_.clear();
    in_reg_.clear();
    adapter_blk_ = 0;
    rr_last_ = 0;
  }

  void on_tick() {
    uint64_t now = SimPlatform::instance().cycles();
    this->collect_blocks(now);
    this->admit(now);
    this->drain(now);
    this->adapter_send(now);
    this->gather_replies(now);
    this->ingress_pass(now);
    if (this->empty())
      this->tick_sleep();
  }

private:
  static constexpr uint32_t TAG_BLK_BITS = 2;
  static constexpr uint32_t OUT_DEPTH = sm_port_ref::SM_PORT_REG_DEPTH;
  static constexpr uint32_t IN_DEPTH  = sm_port_ref::SM_PORT_REG_DEPTH;

  struct Staged {
    MemReq req;
    uint64_t arrival;
  };

  struct Item {
    uint32_t src = 0;
    std::vector<MemReq> blocks;
    uint32_t rsp_sect = 0;
    bool expects = false;
  };

  struct RegItem {
    uint64_t valid_at;
    Item item;
  };

  // A line item awaiting its reply blocks.
  struct Pending {
    uint32_t src = 0;
    uint32_t sect = 0;
    uint32_t got = 0;
    std::vector<MemRsp> blocks;
  };

  struct Reply {
    uint64_t valid_at;
    uint32_t src;
    uint32_t sectors;
    std::vector<MemRsp> blocks;
  };

  void collect_blocks(uint64_t now) {
    for (uint32_t s = 0; s < SrcReqIn.size(); ++s) {
      auto& in = SrcReqIn.at(s);
      while (!in.empty() && staged_[s].size() < blocks_ + 1) {
        DT(3, this->name() << " stage src" << s << " more=" << sm_port_has_more(in.peek()) << ": " << in.peek());
        staged_[s].push_back(Staged{in.peek(), now});
        in.pop();
      }
    }
  }

  // The byte mask of a memory block widened to whole sectors.
  uint64_t sector_mask(uint64_t be) const {
    uint64_t out = 0;
    uint64_t sect = (cfg_.flit_bytes >= 64) ? ~0ull : ((1ull << cfg_.flit_bytes) - 1);
    for (uint32_t o = 0; o < VX_CFG_MEM_BLOCK_SIZE; o += cfg_.flit_bytes) {
      if ((be >> o) & sect)
        out |= sect << o;
    }
    return out;
  }

  uint32_t block_of(const MemReq& r) const {
    return uint32_t(r.addr % config_.line_bytes) / VX_CFG_MEM_BLOCK_SIZE;
  }

  static bool plain(const MemReq& r) {
    return (r.op == MemOp::LD || r.op == MemOp::ST) && !r.flags.fence;
  }

  // Blocks of the source's head line item, 0 while it is incomplete: the
  // marked blocks and the one after them, as long as they share the line and
  // the operation. The L1 sends a line as its blocks from its block banks,
  // the higher one a cycle later at most, so an unmarked plain L1 request and
  // the next block of its line with the same operation form one item too.
  uint32_t item_blocks(uint32_t s, uint64_t now) const {
    auto& st = staged_[s];
    if (st.empty())
      return 0;
    const MemReq& h = st[0].req;
    auto same = [&](const MemReq& p) {
      return p.op == h.op && p.flags.fence == h.flags.fence
          && (p.addr / config_.line_bytes) == (h.addr / config_.line_bytes);
    };
    if (sm_port_has_more(h)) {
      uint32_t n = 1;
      while (n < st.size() && same(st[n].req)) {
        bool more = sm_port_has_more(st[n].req);
        ++n;
        if (!more)
          return n;
      }
      if (n < st.size() || n == blocks_)
        return n;
      // A source sends a line's blocks back to back, so the rest of a marked
      // line is never more than a block per cycle behind the one before it.
      if (SrcReqIn.at(s).empty() && now > st.back().arrival + 2 * blocks_) {
        std::ostringstream os;
        os << this->name() << ": marked block " << h << " lost the rest of its line";
        throw std::runtime_error(os.str());
      }
      return 0;
    }
    if (s != SRC_L1 || !plain(h) || block_of(h) + 1 == blocks_)
      return 1;
    if (st.size() >= 2) {
      const MemReq& p = st[1].req;
      return (plain(p) && same(p) && !sm_port_has_more(p) && block_of(p) > block_of(h)) ? 2 : 1;
    }
    return (now > st[0].arrival) ? 1 : 0;
  }

  Item src_item(uint32_t s, uint32_t n, sm_port_ref::SmEgressItem* eit) const {
    Item it;
    it.src = s;
    std::vector<uint8_t> be(config_.line_bytes, 0);
    for (uint32_t k = 0; k < n; ++k) {
      const MemReq& b = staged_[s][k].req;
      it.blocks.push_back(b);
      uint32_t off = block_of(b) * VX_CFG_MEM_BLOCK_SIZE;
      for (uint32_t i = 0; i < VX_CFG_MEM_BLOCK_SIZE; ++i)
        be[off + i] = (b.byteen >> i) & 1;
    }
    const MemReq& h = it.blocks.front();
    uint32_t touched = sm_port_ref::touched_sectors(be.data(), config_.line_bytes, cfg_.flit_bytes);
    bool is_amo = memop_is_amo(h.op);
    bool is_rd = !h.is_write() && !h.flags.fence && !is_amo;
    bool is_wr = h.is_write() && !is_amo;
    it.rsp_sect = is_rd ? (touched ? touched : sectors_) : (is_amo ? 1 : 0);
    it.expects = (h.op != MemOp::ST) || h.flags.fence || h.flags.strsp;
    auto kind = h.flags.fence ? sm_port_ref::SmItem::Fence
              : is_amo ? sm_port_ref::SmItem::Atomic
              : is_wr ? sm_port_ref::SmItem::WriteLine
              : sm_port_ref::SmItem::ReadLine;
    eit->flits = sm_port_ref::sm_packet_flits(kind, be.data(), config_.line_bytes, cfg_);
    // A read's or a fence's header names sectors, not bytes.
    if (kind == sm_port_ref::SmItem::ReadLine || kind == sm_port_ref::SmItem::Fence) {
      for (auto& b : it.blocks)
        b.byteen = this->sector_mask(b.byteen);
    }
    return it;
  }

  // One push per cycle into the request FIFO, round robin over the sources.
  void admit(uint64_t now) {
    if (!egress_.can_push())
      return;
    uint32_t nsrc = SrcReqIn.size();
    for (uint32_t k = 1; k <= nsrc; ++k) {
      uint32_t j = (rr_last_ + k) % nsrc;
      uint32_t nblk = this->item_blocks(j, now);
      if (nblk == 0)
        continue;
      sm_port_ref::SmEgressItem eit;
      Item it = this->src_item(j, nblk, &eit);
      egress_.push(eit);
      DT(3, this->name() << " push src" << j << " flits=" << eit.flits << " blocks=" << nblk);
      staged_[j].erase(staged_[j].begin(), staged_[j].begin() + nblk);
    #ifdef VX_CFG_EXT_DXA_ENABLE
      if (j == SRC_TMA)
        TmaAccOut.send(it.blocks.front(), 1);
    #endif
      req_items_.push_back(std::move(it));
      rr_last_ = j;
      break;
    }
  }

  template <typename T>
  static bool room(const SimChannel<T>& ch, uint32_t n) {
    return ch.size() + n <= std::min<uint32_t>(ch.capacity(), OUT_DEPTH);
  }

  void drain(uint64_t now) {
    sm_port_ref::SmEgressItem out;
    if (egress_.tick(out_reg_.size() < OUT_DEPTH, &out)) {
      out_reg_.push_back(RegItem{now + sm_port_ref::SM_PORT_OUT_STAGES, std::move(req_items_.front())});
      req_items_.pop_front();
    }
  }

  // One memory block per cycle from the output register's head line;
  // an item that answers holds a pending entry, named by the blocks' tags.
  void adapter_send(uint64_t now) {
    if (out_reg_.empty() || out_reg_.front().valid_at > now)
      return;
    if (MemReqOut.full())
      return;
    auto& d = out_reg_.front();
    uint32_t nblk = d.item.blocks.size();
    if (adapter_blk_ == 0 && d.item.expects) {
      if (pend_free_.empty()) {
        pend_free_.push_back(pend_.size());
        pend_.emplace_back();
      }
      adapter_idx_ = pend_free_.back();
      pend_free_.pop_back();
      auto& p = pend_.at(adapter_idx_);
      p.src = d.item.src;
      p.sect = d.item.rsp_sect;
      p.got = 0;
      p.blocks = std::vector<MemRsp>(nblk);
      tags_.resize(pend_.size());
      tags_.at(adapter_idx_).clear();
      for (auto& b : d.item.blocks)
        tags_.at(adapter_idx_).push_back(b.tag);
    }
    MemReq req = d.item.blocks.at(adapter_blk_);
    req.flags.raw &= ~SM_PORT_MORE_BIT;
    if (d.item.expects)
      req.tag = (adapter_idx_ << TAG_BLK_BITS) | adapter_blk_;
    DT(3, this->name() << " mem-req blk" << adapter_blk_ << "/" << nblk << ": " << req);
    MemReqOut.send(req, 1);
    if (++adapter_blk_ == nblk) {
      adapter_blk_ = 0;
      out_reg_.pop_front();
    }
  }

  // The input register takes replies while it has room, as the RTL's in_buf
  // drives the L2's response ready.
  void gather_replies(uint64_t now) {
    while (!MemRspIn.empty() && in_reg_.size() < IN_DEPTH) {
      MemRsp rsp = MemRspIn.peek();
      MemRspIn.pop();
      uint32_t idx = uint32_t(rsp.tag >> TAG_BLK_BITS);
      uint32_t blk = uint32_t(rsp.tag & ((1u << TAG_BLK_BITS) - 1));
      DT(3, this->name() << " mem-rsp: " << rsp);
      if (idx >= pend_.size() || blk >= pend_.at(idx).blocks.size()) {
        std::cerr << SimPlatform::instance().cycles() << ": *** " << this->name()
                  << " reply for no request: " << rsp << std::endl;
        std::abort();
      }
      auto& p = pend_.at(idx);
      rsp.tag = tags_.at(idx).at(blk);
      p.blocks.at(blk) = rsp;
      if (++p.got == p.blocks.size()) {
        in_reg_.push_back(Reply{now + sm_port_ref::SM_PORT_IN_STAGES, p.src, p.sect, std::move(p.blocks)});
        p.blocks.clear();
        pend_free_.push_back(idx);
      }
    }
  }

  void ingress_pass(uint64_t now) {
    if (in_reg_.empty() || in_reg_.front().valid_at > now) {
      ingress_.tick(false, 0, false);
      return;
    }
    auto& r = in_reg_.front();
    if (ingress_.tick(true, r.sectors, room(SrcRspOut.at(r.src), r.blocks.size()))) {
      for (auto& b : r.blocks)
        SrcRspOut.at(r.src).send(b, 1);
      in_reg_.pop_front();
    }
  }

  Config config_;
  sm_port_ref::SmPortCfg cfg_;
  sm_port_ref::SmEgressRef egress_;
  sm_port_ref::SmIngressRef ingress_;
  uint32_t sectors_;
  uint32_t blocks_;
  std::deque<Staged> staged_[MAX_SRCS];
  std::deque<Item> req_items_;
  std::deque<RegItem> out_reg_;
  std::vector<Pending> pend_;
  std::vector<std::vector<uint32_t>> tags_;
  std::vector<uint32_t> pend_free_;
  std::deque<Reply> in_reg_;
  uint32_t adapter_blk_ = 0;
  uint32_t adapter_idx_ = 0;
  uint32_t rr_last_ = 0;

  friend class SimObject<SmPort>;
};

} // namespace vortex
