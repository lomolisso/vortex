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

#include "dlmem_xlate.h"
#include <algorithm>
#include <iostream>
#include "mbar_ref.h"

using namespace vortex;

// Every kind keeps the address's 64-byte line offset, which per-lane data and byteen are relative to.
static_assert(VX_CFG_MEM_BLOCK_SIZE == 64, "DLMEM requires a 64-byte memory block");

DlmemXlate::DlmemXlate(const SimContext& ctx,
                       const char* name,
                       const dlmem_ref::Cfg& cfg,
                       uint32_t core_id,
                       uint32_t num_blocks,
                       bool abort_on_oob,
                       bool abort_on_remote)
  : SimObject<DlmemXlate>(ctx, name)
  , ReqIn(num_blocks, SimChannel<LsuReq>(this, 2))
  , ReqOut(num_blocks, SimChannel<LsuReq>(this))
  , PeerWrIn(this)
  , WtIncOut(num_blocks, SimChannel<WtInc>(this))
  , LaccIncOut(num_blocks, SimChannel<WtInc>(this))
#ifdef VX_CFG_EXT_DXA_ENABLE
  , PfRspOut(num_blocks, SimChannel<LsuRsp>(this))
#endif
  , RelReqOut(num_blocks, SimChannel<bool>(this))
  , cfg_(cfg)
  , my_core_(0)
  , num_blocks_(num_blocks)
  , abort_on_oob_(abort_on_oob)
  , abort_on_remote_(abort_on_remote)
  , rows_(cfg.nw, std::make_shared<const dlmem_ref::Row>(dlmem_ref::Row{0, {}}))
  , entry_rows_(num_blocks)
  , writes_(cfg.nw, 0)
  , stride_(0) {
  __assert(num_blocks != 0, "no LSU block");
  __assert(cfg.ncc != 0 && cfg.nw != 0, "empty DLMEM cluster shape");
  __assert(cfg.max_cluster != 0, "DLMEM max cluster is zero");
  my_core_ = core_id % cfg.ncc;
  // Delivery into ReqIn is the RTL's entry into its skid buffer, where the row is captured.
  for (uint32_t b = 0; b < num_blocks; ++b) {
    ReqIn.at(b).tx_callback([this, b](const LsuReq& req, uint64_t /*cycle*/) {
      __assert(req.cta_id < cfg_.nw, "cta_id " << req.cta_id << " out of range");
      entry_rows_.at(b).push_back(rows_.at(req.cta_id));
      writes_.at(req.wid) += req.is_write();
    });
  }
}

bool DlmemXlate::empty() const {
  for (auto& in : ReqIn) {
    if (in.size() != 0) {
      return false;
    }
  }
#ifdef VX_CFG_EXT_DXA_ENABLE
  for (auto& out : PfRspOut) {
    if (out.size() != 0) {
      return false;
    }
  }
#endif
  return true;
}

void DlmemXlate::on_reset() {
  // Every window access is out of bounds until the dispatcher writes a row.
  auto empty = std::make_shared<const dlmem_ref::Row>(dlmem_ref::Row{0, {}});
  std::fill(rows_.begin(), rows_.end(), empty);
  for (auto& rows : entry_rows_) {
    rows.clear();
  }
  std::fill(writes_.begin(), writes_.end(), 0);
  stride_ = 0;
}

void DlmemXlate::on_tick() {
  // A row written last cycle is captured by the requests entering after this tick.
  while (!PeerWrIn.empty()) {
    auto& wr = PeerWrIn.peek();
    __assert(wr.slot < cfg_.nw, "peer row for slot " << wr.slot << " out of range");
    __assert(wr.row.k <= cfg_.max_cluster && wr.row.peers.size() == wr.row.k,
             "malformed peer row: k=" << wr.row.k << " peers=" << wr.row.peers.size());
    for (auto& p : wr.row.peers) {
      __assert(p.core < cfg_.ncc && p.slot < cfg_.nw,
               "peer {core=" << p.core << ", slot=" << p.slot << "} out of range");
    }
    // The low line-offset bits must survive translation untouched.
    __assert((wr.stride % VX_CFG_MEM_BLOCK_SIZE) == 0
          && uint64_t(wr.stride) <= (uint64_t(1) << cfg_.lmem_log),
             "bad DLMEM slot stride " << wr.stride);
    rows_.at(wr.slot) = std::make_shared<const dlmem_ref::Row>(wr.row);
    stride_ = wr.stride;
    PeerWrIn.pop();
  }

  // size() also counts packets still in flight toward a channel.
  bool busy = (PeerWrIn.size() != 0);
  for (uint32_t b = 0; b < num_blocks_; ++b) {
    auto& in = ReqIn.at(b);
    auto& out = ReqOut.at(b);
    // A fence or release AMO waits at the stage output, so the requests behind it wait too.
    const bool ordered = !in.empty() && (in.peek().flags.fence || in.peek().amo_rl);
    bool hold = ordered && drained_ && !drained_(in.peek().wid);
    const bool release = ordered && !hold && granted_
                      && this->leaves_cta(in.peek(), *entry_rows_.at(b).front());
    hold = hold || (release && !granted_(b));
#ifdef VX_CFG_EXT_DXA_ENABLE
    if (!in.empty() && in.peek().flags.fence_proxy) {
      auto& pf_out = PfRspOut.at(b);
      const bool leave = !hold && pf_out.size() == 0;
      if (release)
        RelReqOut.at(b).send(leave, 0);
      if (leave) {
        const LsuReq& req = in.peek();
        LsuRsp rsp(req.mask.size());
        rsp.mask = req.mask;
        rsp.tag  = req.tag;
        rsp.cid  = req.cid;
        rsp.uuid = req.uuid;
        DT(3, this->name() << " block" << b << " pfence-release: wid=" << req.wid << " (#" << req.uuid << ")");
        pf_out.send(rsp, 1);
        in.pop();
        entry_rows_.at(b).pop_front();
      }
      busy |= (in.size() != 0);
      continue;
    }
#endif
    const bool leave = !in.empty() && !out.full() && !hold;
    if (release)
      RelReqOut.at(b).send(leave, 0);
    if (leave) {
      auto& entry_rows = entry_rows_.at(b);
      __assert(!entry_rows.empty(), "block " << b << " request without its entry row");
      LsuReq req = in.peek();
      writes_.at(req.wid) -= req.is_write();
      uint32_t remote = this->translate(req, *entry_rows.front());
      // A fence does not wait for responses, so loads and AMOs are tracked
      // as stores are. The tracker counts it in this cycle, as the RTL's
      // combinational increment, and must tick after this stage.
      if (remote != 0) {
        WtIncOut.at(b).send(WtInc{req.wid, remote}, 0);
      }
      uint32_t local = local_access_lanes(req);
      if (local != 0) {
        LaccIncOut.at(b).send(WtInc{req.wid, local}, 0);
      }
      // Every lane of the switch's local leg is a counted one, so the bank
      // reports the commit of exactly what was counted.
      req.flags.lacc = (local != 0);
      DT(3, this->name() << " block" << b << " xlate: " << req);
      out.send(std::move(req), 1);
      in.pop();
      entry_rows.pop_front();
    }
    busy |= (in.size() != 0);
  }
  if (!busy) {
    this->tick_sleep();
  }
}

// Whether an ordering request can be seen from outside its CTA. An mbarrier
// named by its shared address, not through the window, is the CTA's own.
bool DlmemXlate::leaves_cta(const LsuReq& req, const dlmem_ref::Row& row) const {
  if (req.flags.fence)
    return !req.flags.fence_cta;
  if (!memop_is_mbar(req.op))
    return true;
  for (uint32_t i = 0; i < req.mask.size(); ++i) {
    if (req.mask.test(i)
     && dlmem_ref::translate(cfg_, req.addrs.at(i), row, my_core_, req.cta_id, stride_).kind != dlmem_ref::NONE)
      return true;
  }
  return false;
}

// The switch's local leg, whatever the op; a fence token's lanes access nothing.
uint32_t DlmemXlate::local_access_lanes(const LsuReq& req) {
  if (req.flags.fence) {
    return 0;
  }
  uint32_t n = 0;
  for (uint32_t i = 0; i < req.mask.size(); ++i) {
    n += req.mask.test(i) && !req.dlmem_remote.test(i)
      && get_addr_type(req.addrs.at(i)) == AddrType::Shared;
  }
  return n;
}

uint32_t DlmemXlate::translate(LsuReq& req, const dlmem_ref::Row& row) {
  uint32_t remote = 0;
  int oob_lane = -1;
  uint64_t oob_addr = 0;
  int remote_lane = -1;
  uint64_t remote_addr = 0;
  uint32_t remote_core = 0;
  // An mbarrier lives in local memory: an op on a global lane has no object.
  const bool is_mbar = memop_is_mbar(req.op) && !req.flags.fence;
  int global_lane = -1;
  for (uint32_t i = 0; i < req.mask.size(); ++i) {
    req.dlmem_remote.reset(i);
    req.dlmem_oob.reset(i);
    req.dlmem_core.at(i) = 0;
    // A fence token's lanes carry no address.
    if (!req.mask.test(i) || req.flags.fence)
      continue;
    uint64_t addr = req.addrs.at(i);
    auto x = dlmem_ref::translate(cfg_, addr, row, my_core_, req.cta_id, stride_);
    if (is_mbar && global_lane < 0 && x.kind == dlmem_ref::NONE && get_addr_type(addr) != AddrType::Shared) {
      global_lane = i;
    }
    // A wait on another block of this core is as unsupported as a remote one;
    // the issuer's own window address is legal.
    const bool is_wait = is_mbar && (req.op == MemOp::MBAR_TEST_WAIT || req.op == MemOp::MBAR_TRY_WAIT);
    if (is_wait && remote_lane < 0 && x.kind == dlmem_ref::LOCAL && stride_ != 0
     && (x.lmem_byte - (addr & dlmem_ref::low_mask(cfg_.lmem_log))) / stride_ != req.cta_id) {
      remote_lane = i;
      remote_addr = addr & ~uint64_t(LSU_WORD_SIZE - 1);
      remote_core = x.core;
    }
    if (req.flags.async) {
      this->translate_async(req, i, x);
      continue;
    }
    if (x.kind == dlmem_ref::NONE)
      continue;
    req.addrs.at(i) = x.out_addr;
    req.dlmem_core.at(i) = x.core;
    if (x.kind == dlmem_ref::REMOTE) {
      req.dlmem_remote.set(i);
      ++remote;
      if (remote_lane < 0) {
        remote_lane = i;
        remote_addr = addr & ~uint64_t(LSU_WORD_SIZE - 1);
        remote_core = x.core;
      }
    } else if (x.kind == dlmem_ref::OOB) {
      req.dlmem_oob.set(i);
      if (oob_lane < 0) {
        oob_lane = i;
        // The RTL holds word addresses, so its message shows the word.
        oob_addr = addr & ~uint64_t(LSU_WORD_SIZE - 1);
      }
    }
  }
  if (oob_lane >= 0 && abort_on_oob_) {
    std::cerr << SimPlatform::instance().cycles() << ": " << this->name()
              << " DLMEM access out of bounds: wid=" << req.wid << " cta=" << req.cta_id
              << " lane=" << oob_lane << " addr=0x" << std::hex << oob_addr << std::dec
              << " (#" << req.uuid << ")" << std::endl;
    std::abort();
  }
  if (global_lane >= 0) {
    std::cerr << SimPlatform::instance().cycles() << ": " << this->name() << " " << mbar_ref::MSG_GLOBAL
              << ": wid=" << req.wid << " cta=" << req.cta_id << " lane=" << global_lane << " addr=0x" << std::hex
              << (req.addrs.at(global_lane) & ~uint64_t(LSU_WORD_SIZE - 1)) << std::dec
              << " (#" << req.uuid << ")" << std::endl;
    std::abort();
  }
  if (is_mbar && (req.op == MemOp::MBAR_TEST_WAIT || req.op == MemOp::MBAR_TRY_WAIT) && remote_lane >= 0) {
    std::cerr << SimPlatform::instance().cycles() << ": " << this->name() << " " << mbar_ref::MSG_REMOTE
              << ": wid=" << req.wid << " cta=" << req.cta_id << " lane=" << remote_lane << " addr=0x" << std::hex
              << remote_addr << std::dec << " core=" << remote_core << " (#" << req.uuid << ")" << std::endl;
    std::abort();
  }
  if (remote_lane >= 0 && abort_on_remote_) {
    std::cerr << SimPlatform::instance().cycles() << ": " << this->name()
              << " remote DLMEM access is not supported yet: wid=" << req.wid << " cta=" << req.cta_id
              << " lane=" << remote_lane << " addr=0x" << std::hex << remote_addr << std::dec
              << " core=" << remote_core << " (#" << req.uuid << ")" << std::endl;
    std::abort();
  }
  return remote;
}

// An st.async / red.async lane names a block of the cluster, which may be on
// this core, and an mbarrier in that same block. Every such lane leaves through
// the egress, the issuer's own core included, and none is counted by the
// trackers: no fence, barrier or exit waits for it.
void DlmemXlate::translate_async(LsuReq& req, uint32_t lane,
                                 const dlmem_ref::Xlate& x) {
  const uint64_t addr = req.addrs.at(lane);
  const uint64_t mbar = req.amo_cmp.at(lane);
  const uint32_t rbits = dlmem_ref::rank_bits(cfg_);
  const uint32_t wl = cfg_.lmem_log + rbits;
  auto report = [&](const char* msg, uint64_t a) {
    std::cerr << SimPlatform::instance().cycles() << ": " << this->name() << " " << msg
              << ": wid=" << req.wid << " cta=" << req.cta_id << " lane=" << lane << " addr=0x" << std::hex
              << (a & ~uint64_t(LSU_WORD_SIZE - 1)) << std::dec << " (#" << req.uuid << ")" << std::endl;
  };
  if (x.kind == dlmem_ref::NONE) {
    report("st.async needs a cluster window address", addr);
    std::abort();
  }
  // The mbarrier must name the address's rank, at an offset inside its block.
  const bool mwin  = (mbar >> wl) == (cfg_.dlmem_base >> wl);
  const bool mbad  = !mwin || (((addr ^ mbar) >> cfg_.lmem_log) & dlmem_ref::low_mask(rbits)) != 0;
  const uint64_t moff = mbar & dlmem_ref::low_mask(cfg_.lmem_log);
  const bool moob  = !mbad && moff >= stride_;
  if (x.kind == dlmem_ref::OOB || moob) {
    report("DLMEM access out of bounds", (x.kind == dlmem_ref::OOB) ? addr : mbar);
  }
  if (mbad) {
    report("st.async mbarrier must be in the destination block", mbar);
  }
  if (x.kind == dlmem_ref::OOB || moob || mbad) {
    std::abort();
  }
  const uint64_t peer_base = x.lmem_byte - (addr & dlmem_ref::low_mask(cfg_.lmem_log));
  // As in PTX, a lane into the issuing CTA's own block is an error; another
  // CTA on this core, in another slot, is a legal destination.
  if (x.kind == dlmem_ref::LOCAL && peer_base / stride_ == req.cta_id) {
    report("st.async destination must be another block of the cluster", addr);
    std::abort();
  }
  req.addrs.at(lane)   = dlmem_ref::remote_addr(cfg_, x.core, x.lmem_byte);
  req.amo_cmp.at(lane) = (peer_base + moff) & ~uint64_t(LSU_WORD_SIZE - 1);
  req.dlmem_remote.set(lane);
  req.dlmem_core.at(lane) = x.core;
}
