// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// DLMEM endpoints unit test on the SimX models: per SM an egress, an ingress, a
// store tracker and the release unit, joined by the GPC's SM-to-SM network and
// driven by the benches the RTL testbench runs (hw/unittest/dlmem_ep), with the
// same modes and options. compare_latency.py compares the CSV files of the two.

#include "dlmem/dlmem_egress.h"
#include "dlmem/dlmem_ingress.h"
#include "dlmem/dlmem_wtrack.h"
#include "dlmem/dlmem_release.h"
#include "mem/sm2sm_port.h"
#include "mem_block_pool.h"
#include "dlmem_ep_bench.h"

#ifdef VX_CFG_EXT_DXA_ENABLE
#define DLMEM_EP_ROWS
#include "dlmem_rows_bench.h"
#endif
#include "dlmem_async_bench.h"

#include <iostream>

using namespace vortex;

namespace {

MemOp to_memop(uint8_t kind, uint8_t amo_op) {
  switch (kind) {
  case ep::K_LD: return MemOp::LD;
  case ep::K_ST: return MemOp::ST;
  case ep::K_LR: return MemOp::AMO_LR;
  case ep::K_SC: return MemOp::AMO_SC;
  default: break;
  }
  switch (amo_op) {
  case ep::OP_ADD:  return MemOp::AMO_ADD;
  case ep::OP_SWAP: return MemOp::AMO_SWAP;
  case ep::OP_XOR:  return MemOp::AMO_XOR;
  case ep::OP_OR:   return MemOp::AMO_OR;
  case ep::OP_AND:  return MemOp::AMO_AND;
  case ep::OP_MIN:  return MemOp::AMO_MIN;
  case ep::OP_MAX:  return MemOp::AMO_MAX;
  case ep::OP_CAS:  return MemOp::AMO_CAS;
  case ep::OP_MBAR_ARRIVE:      return MemOp::MBAR_ARRIVE;
  case ep::OP_MBAR_ARRIVE_TX:   return MemOp::MBAR_ARRIVE_TX;
  case ep::OP_MBAR_EXPECT_TX:   return MemOp::MBAR_EXPECT_TX;
  case ep::OP_MBAR_COMPLETE_TX: return MemOp::MBAR_COMPLETE_TX;
  default: break;
  }
#ifdef VX_CFG_EXT_FPAMO_ENABLE
  if (ep::is_ptx_op(amo_op)) {
    return MemOp(uint32_t(MemOp::AMO_INC) + (amo_op - vortex::amo_ref::OP_BASE));
  }
#endif
  std::abort();
}

uint8_t to_amo_op(MemOp op) {
  switch (op) {
  case MemOp::AMO_LR:   return ep::OP_LR;
  case MemOp::AMO_SC:   return ep::OP_SC;
  case MemOp::AMO_ADD:  return ep::OP_ADD;
  case MemOp::AMO_SWAP: return ep::OP_SWAP;
  case MemOp::AMO_XOR:  return ep::OP_XOR;
  case MemOp::AMO_OR:   return ep::OP_OR;
  case MemOp::AMO_AND:  return ep::OP_AND;
  case MemOp::AMO_MIN:  return ep::OP_MIN;
  case MemOp::AMO_MAX:  return ep::OP_MAX;
  case MemOp::AMO_CAS:  return ep::OP_CAS;
  case MemOp::MBAR_ARRIVE:      return ep::OP_MBAR_ARRIVE;
  case MemOp::MBAR_ARRIVE_TX:   return ep::OP_MBAR_ARRIVE_TX;
  case MemOp::MBAR_EXPECT_TX:   return ep::OP_MBAR_EXPECT_TX;
  case MemOp::MBAR_COMPLETE_TX: return ep::OP_MBAR_COMPLETE_TX;
#ifdef VX_CFG_EXT_FPAMO_ENABLE
  default:              return memop_is_ptx_amo(op) ? uint8_t(vortex::amo_ref::OP_BASE + (uint32_t(op) - uint32_t(MemOp::AMO_INC))) : 0;
#else
  default:              return 0;
#endif
  }
}

// Offset of a local-memory word inside its memory block.
uint32_t word_off(uint32_t waddr) {
  return (waddr * 8) & (VX_CFG_MEM_BLOCK_SIZE - 1);
}

uint64_t load_word(const std::shared_ptr<mem_block_t>& blk, uint32_t off) {
  uint64_t v = 0;
  if (blk) {
    std::memcpy(&v, blk->data() + off, 8);
  }
  return v;
}

// The SMs' ports and the network of one GPC, built as Socket, Cpc and Cluster do.
//
// Host context plays the RTL testbench: inputs are sent with no delay before the
// tick, so the endpoints see them in the same cycle; buffered outputs are sampled
// before the tick and popped after it when the bench was ready, so a freed slot
// is visible the next cycle, as an OUT_BUF=3 buffer's registered ready.
class Net {
public:
  explicit Net(bool lrsc_assert = false) {
    const auto net = sm2sm_ref::built();
    gpc_ = Sm2SmGpc::Create("gpc", net);
    for (uint32_t c = 0; c < net.cpcs; ++c) {
      cpc_.push_back(Sm2SmCpc::Create(("cpc" + std::to_string(c)).c_str(), net));
      auto& up = cpc_.back()->Up;
      for (uint32_t u = 0; u < up.size(); ++u) {
        gpc_->Dn.join(up, u, c * up.size() + u);
      }
    }
    // The GPC's sockets count through the CPCs first (Cluster::sockets_).
    for (uint32_t s = 0; s < ep::NUM_SOCKETS; ++s) {
      const std::string name = "socket" + std::to_string(s);
      auto tpc = Sm2SmTpc::Create(name.c_str(), net);
      tpc_.push_back(tpc);
      for (uint32_t u = 0; u < tpc->Up.size(); ++u) {
        cpc_.at(s % net.cpcs)->Dn.join(tpc->Up, u, s / net.cpcs * tpc->Up.size() + u);
      }
      for (uint32_t i = 0; i < ep::SOCKET_SIZE; ++i) {
        DlmemEgress::Config cfg;
        cfg.core_id = s * ep::SOCKET_SIZE + i;
        cfg.ncc = ep::NCC;
        cfg.lmem_log = ep::LMEM_LOG;
        cfg.dlmem_base = ep::DLMEM_BASE;
        cfg.num_blocks = ep::NB;
        cfg.num_lanes = ep::NL;
        cfg.pending_size = ep::PENDING;
        cfg.lrsc_assert = lrsc_assert;
        egress.push_back(DlmemEgress::Create((name + "-egress" + std::to_string(i)).c_str(), cfg));
      }
      for (uint32_t i = 0; i < ep::SOCKET_SIZE; ++i) {
        const uint32_t c = s * ep::SOCKET_SIZE + i;
        const std::string n = std::to_string(i);
        auto rx = LinkRx<Sm2SmPkt>::Create((name + "-rx" + n).c_str(), net.to_sm());
        DlmemIngress::Config cfg;
        cfg.num_slots = ep::SLOTS;
        cfg.num_sms = ep::NCC;
        cfg.lmem_base = ep::LMEM_BASE;
        ingress.push_back(DlmemIngress::Create((name + "-ingress" + n).c_str(), cfg));
        auto recv = Sm2SmRecv::Create((name + "-recv" + n).c_str(), net.to_sm());
        send.push_back(Sm2SmSend::Create((name + "-send" + n).c_str()));
        auto tx = LinkTx<Sm2SmPkt>::Create((name + "-tx" + n).c_str(), net.to_net());

        egress[c]->NetReqOut.bind(&send[c]->ReqIn.at(Sm2SmSend::CORE));
        ingress[c]->NetRspOut.bind(&send[c]->RspIn);
        recv->ReqOut.bind(&ingress[c]->NetReqIn);
        recv->RspOut.bind(&egress[c]->NetRspIn);
        send[c]->join(*tx);
        for (uint32_t k = 0; k < sm2sm_ref::CLASSES; ++k) {
          rx->Out.at(k).bind(&recv->In.at(k));
        }
        tpc->Dn.join(*tx, *rx, i);
        rx_.push_back(rx);
        recv_.push_back(recv);
        tx_.push_back(tx);
      }
    }
    for (uint32_t c = 0; c < ep::NCC; ++c) {
      const std::string n = std::to_string(c);
      wtrack.push_back(DlmemWTrack::Create(("wtrack" + n).c_str(), ep::NB, ep::NW, (1u << ep::WT_W) - 1));
      release.push_back(DlmemRelease::Create(("release" + n).c_str(), ep::NB, ep::NW));
      egress[c]->SentOut.bind(&wtrack[c]->DecIn);
      egress[c]->CountOut.bind(&release[c]->SentIn);
      egress[c]->AckOut.bind(&release[c]->AckIn);
      egress[c]->set_phase_query([rel = release[c].get()]() { return rel->phase(); });
    }
    SimPlatform::instance().reset();
  }

  ~Net() {
    egress.clear();
    ingress.clear();
    send.clear();
    wtrack.clear();
    release.clear();
    rx_.clear();
    recv_.clear();
    tx_.clear();
    tpc_.clear();
    cpc_.clear();
    gpc_.reset();
    SimPlatform::instance().finalize();
  }

  Net(const Net&) = delete;
  Net& operator=(const Net&) = delete;

  std::vector<DlmemEgress::Ptr>  egress;
  std::vector<DlmemIngress::Ptr> ingress;
  std::vector<Sm2SmSend::Ptr>    send;
  std::vector<DlmemWTrack::Ptr>  wtrack;
  std::vector<DlmemRelease::Ptr> release;

private:
  Sm2SmGpc::Ptr gpc_;
  std::vector<Sm2SmCpc::Ptr> cpc_;
  std::vector<Sm2SmTpc::Ptr> tpc_;
  std::vector<LinkRx<Sm2SmPkt>::Ptr> rx_;
  std::vector<Sm2SmRecv::Ptr> recv_;
  std::vector<LinkTx<Sm2SmPkt>::Ptr> tx_;
};

// What the three benches see of a local-memory request.
template <typename V>
MemReq take_lmem(DlmemIngress& ig, V& q) {
  const MemReq req = ig.LmemReqOut.peek();
  ig.LmemReqOut.pop();
  q.fire = true;
  q.rw = (req.op == MemOp::ST);
  q.amo = memop_is_amo_rmw(req.op) || memop_is_mbar(req.op);
  q.amo_op = to_amo_op(req.op);
  q.uns = req.flags.amo_unsigned;
  q.waddr = uint32_t((req.addr - ep::LMEM_BASE) >> 3);
  q.byteen = uint8_t(req.byteen >> word_off(q.waddr));
  q.data = load_word(req.data, word_off(q.waddr));
  q.hart = req.hart_id;
  q.tag = req.tag;
  return req;
}

#ifdef DLMEM_EP_ROWS
// The blocks of the line the ingress writes in this cycle.
std::vector<MemReq> take_line(DlmemIngress& ig) {
  std::vector<MemReq> blocks;
  for (auto& ch : ig.LmemDmaOut) {
    if (!ch.empty()) {
      blocks.push_back(ch.peek());
      ch.pop();
    }
  }
  return blocks;
}
#endif

std::shared_ptr<mem_block_t> zero_block() {
  auto blk = make_mem_block();
  std::memset(blk->data(), 0, blk->size());
  return blk;
}

class SimxDut final : public ep::Dut {
public:
  explicit SimxDut(bool lrsc_assert)
    : net_(lrsc_assert)
    , req_sent_(ep::NP, false)
    , had_rsp_(ep::NP, false)
    , had_lmem_(ep::NCC, false)
    , sent_(ep::NCC, -1)
    , lanes_(ep::NP, std::vector<std::vector<uint32_t>>(ep::TAGS))
    , slot_waddr_(ep::NCC, std::vector<uint32_t>(ep::SLOTS, 0))
    , slot_store_(ep::NCC, std::vector<bool>(ep::SLOTS, false)) {
    for (uint32_t c = 0; c < ep::NCC; ++c) {
      net_.egress[c]->SentOut.tx_callback([this, c](const uint32_t& wid, uint64_t) { sent_[c] = int32_t(wid); });
    }
  }

  void cycle(const ep::In& in, ep::Out& out) override {
    for (uint32_t p = 0; p < ep::NP; ++p) {
      uint32_t c = p / ep::NB;
      uint32_t b = p % ep::NB;
      auto& eg = *net_.egress[c];
      if (in.req[p] && !req_sent_[p]) {
        eg.ReqIn.at(b).send(this->make_req(p, *in.req[p]), 0);
        req_sent_[p] = true;
      }
      had_rsp_[p] = !eg.RspOut.at(b).empty();
      if (in.inc_valid[p]) {
        net_.wtrack[c]->IncIn.at(b).send(WtInc{in.inc_wid[p], in.inc_cnt[p]}, 0);
      }
      out.granted[p] = net_.release[c]->granted(b);
      if (in.release[p]) {
        net_.release[c]->ReqIn.at(b).send(out.granted[p] != 0, 0);
      }
    }
    for (uint32_t c = 0; c < ep::NCC; ++c) {
      had_lmem_[c] = !net_.ingress[c]->LmemReqOut.empty();
      if (in.lrsp_valid[c]) {
        uint32_t s = in.lrsp_tag[c];
        MemRsp rsp(s);
        if (!slot_store_[c].at(s)) {
          auto blk = zero_block();
          std::memcpy(blk->data() + word_off(slot_waddr_[c][s]), &in.lrsp_data[c], 8);
          rsp.data = blk;
        }
        net_.ingress[c]->LmemRspIn.send(rsp, 0);
      }
      sent_[c] = -1;
    }

    SimPlatform::instance().tick();

    for (uint32_t p = 0; p < ep::NP; ++p) {
      uint32_t c = p / ep::NB;
      uint32_t b = p % ep::NB;
      auto& eg = *net_.egress[c];
      out.req_fire[p] = req_sent_[p] && eg.ReqIn.at(b).empty();
      if (out.req_fire[p]) {
        req_sent_[p] = false;
      }
      auto& r = out.rsp[p];
      r.fire = false;
      if (had_rsp_[p] && in.rsp_ready[p]) {
        auto rsp = eg.RspOut.at(b).peek();
        eg.RspOut.at(b).pop();
        r.fire = true;
        r.tag = uint32_t(rsp.tag);
        r.mask = 0;
        r.data.assign(ep::NL, 0);
        for (uint32_t l = 0; l < ep::NL; ++l) {
          if (rsp.mask.test(l)) {
            r.mask |= 1u << l;
            r.data[l] = load_word(rsp.data.at(l), word_off(lanes_[p].at(r.tag).at(l)));
          }
        }
      }
    }
    for (uint32_t c = 0; c < ep::NCC; ++c) {
      auto& eg = *net_.egress[c];
      auto& ig = *net_.ingress[c];
      auto& q = out.lmem[c];
      q = ep::LmemReqV();
      if (had_lmem_[c] && in.lmem_ready[c]) {
        const auto req = take_lmem(ig, q);
        q.local = req.flags.local;
        q.cmp = req.amo_cmp;
        if (q.rw && !req.flags.strsp) {
          std::fprintf(stderr, "core %u: remote store without a commit response\n", c);
          std::abort();
        }
        slot_waddr_[c].at(q.tag) = q.waddr;
        slot_store_[c].at(q.tag) = q.rw;
      }
      out.sent_valid[c] = (sent_[c] >= 0);
      out.sent_wid[c] = (sent_[c] >= 0) ? uint32_t(sent_[c]) : 0;
      out.sinks_ready[c] = ig.LmemRspIn.empty();
      // The bench's tracker counts stores only, as the RTL top leaves done unconnected.
      while (!eg.DoneOut.empty()) {
        eg.DoneOut.pop();
      }
      out.drained[c] = 0;
      out.warp_clean[c] = 0;
      for (uint32_t w = 0; w < ep::NW; ++w) {
        out.drained[c] |= uint32_t(net_.wtrack[c]->drained(w)) << w;
        out.warp_clean[c] |= uint32_t(net_.release[c]->warp_clean(w)) << w;
      }
      out.eg_empty[c] = eg.empty();
      out.in_empty[c] = ig.empty();
      out.wt_empty[c] = net_.wtrack[c]->empty();
      out.rel_empty[c] = net_.release[c]->empty() && net_.send[c]->idle();
      out.ld_out[c] = eg.pending();
    }
  }

private:
  LsuReq make_req(uint32_t p, const ep::ReqView& v) {
    uint32_t c = p / ep::NB;
    LsuReq r(ep::NL);
    // One instruction: every active lane carries the same op and signedness.
    const auto& first = v.lanes.at(__builtin_ctz(v.mask));
    r.op = to_memop(v.kind, first.amo_op);
    r.flags.amo_unsigned = first.uns;
    // Stores carry no LSU tag; only loads and atomics get a response to place.
    std::vector<uint32_t> lanes(ep::NL, 0);
    for (uint32_t l = 0; l < ep::NL; ++l) {
      if (!(v.mask >> l & 1)) {
        continue;
      }
      const auto& lv = v.lanes[l];
      uint64_t lb = uint64_t(lv.waddr) * 8 + __builtin_ctz(lv.byteen);
      uint32_t off = word_off(lv.waddr);
      r.mask.set(l);
      r.addrs[l] = ep::DLMEM_BASE | (uint64_t(lv.dst) << ep::LMEM_LOG) | lb;
      r.byteen[l] = uint64_t(lv.byteen) << off;
      if (v.kind != ep::K_LD) {
        auto blk = make_mem_block();
        std::memset(blk->data(), 0, blk->size());
        for (uint32_t i = 0; i < 8; ++i) {
          if (lv.byteen >> i & 1) {
            (*blk)[off + i] = uint8_t(lv.data >> (8 * i));
          }
        }
        r.data[l] = blk;
      }
      r.amo_cmp[l] = lv.cmp;
      r.tids[l] = lv.tid;
      r.dlmem_remote.set(l);
      r.dlmem_core[l] = lv.dst;
      lanes[l] = lv.waddr;
    }
    if (!v.rw) {
      lanes_[p].at(v.tag) = lanes;
    }
    r.tag = v.tag;
    r.cid = c;
    r.wid = v.wid;
    r.uuid = v.id;
    return r;
  }

  Net net_;
  std::vector<bool> req_sent_;
  std::vector<bool> had_rsp_;
  std::vector<bool> had_lmem_;
  std::vector<int32_t> sent_;                              // warp of the store that left in this cycle, or -1
  std::vector<std::vector<std::vector<uint32_t>>> lanes_;  // port, tag -> lane word addresses
  std::vector<std::vector<uint32_t>> slot_waddr_;          // core, slot -> word address
  std::vector<std::vector<bool>> slot_store_;
};

#ifdef DLMEM_EP_ROWS
// The same endpoints driven by the line bench: the engine's line port, the DMA
// and the local-memory port of each SM. The bench is the local memory: a line it
// takes is written at once, as the RTL's DMA port does.
class RowSimxDut final : public rows::Dut {
public:
  RowSimxDut() : line_sent_(ep::NCC, false), had_lmem_(ep::NCC, false), slot_mask_(ep::NCC, 0) {}

  uint32_t amo_complete_tx() const override {
    return ep::OP_MBAR_COMPLETE_TX;
  }

  void cycle(const rows::In& in, rows::Out& out) override {
    for (uint32_t c = 0; c < rows::NCC; ++c) {
      auto& ig = *net_.ingress[c];
      if (in.line[c] && !line_sent_[c]) {
        net_.send[c]->ReqIn.at(Sm2SmSend::ENGINE).send(make_line(*in.line[c]), 0);
        line_sent_[c] = true;
      }
      // The dispatcher's slot events, as the RTL ingress reads slot_valid.
      for (uint32_t w = 0; w < rows::NW; ++w) {
        if (((in.slot_valid[c] ^ slot_mask_[c]) >> w) & 1) {
          CtaSlotEvt e;
          e.kind = ((in.slot_valid[c] >> w) & 1) ? CtaSlotEvt::ADMIT : CtaSlotEvt::FREE;
          e.slot = w;
          ig.SlotIn.send(e, 0);
        }
      }
      slot_mask_[c] = in.slot_valid[c];
      had_lmem_[c] = !ig.LmemReqOut.empty();
      if (in.lrsp_valid[c]) {
        ig.LmemRspIn.send(MemRsp(in.lrsp_tag[c]), 0);
      }
    }

    SimPlatform::instance().tick();

    for (uint32_t c = 0; c < rows::NCC; ++c) {
      auto& ig = *net_.ingress[c];
      out.line_fire[c] = line_sent_[c] && net_.send[c]->ReqIn.at(Sm2SmSend::ENGINE).empty();
      if (out.line_fire[c]) {
        line_sent_[c] = false;
      }
      auto& d = out.dma[c];
      d = rows::DmaV();
      if (in.dma_ready[c]) {
        for (auto& req : take_line(ig)) {
          const uint32_t waddr = uint32_t((req.addr - ep::LMEM_BASE) >> 3);
          d.fire = true;
          d.addr = waddr / rows::WORDS;
          d.slot = req.dxa.slot;
          d.remote = req.dxa.remote;
          for (uint32_t w = 0; w < VX_CFG_MEM_BLOCK_SIZE / 8; ++w) {
            d.byteen[waddr % rows::WORDS + w] = uint8_t(req.byteen >> (8 * w));
            d.word[waddr % rows::WORDS + w] = load_word(req.data, 8 * w);
          }
        }
      }
      auto& q = out.lmem[c];
      q = rows::LmemV();
      if (had_lmem_[c] && in.lmem_ready[c]) {
        take_lmem(ig, q);
      }
      out.rsp_inj[c] = (net_.send[c]->RspIn.size() != 0);
      out.in_empty[c] = ig.empty();
    }
  }

private:
  static DlmemReqPkt make_line(const rows::Line& f) {
    auto line = std::make_shared<DlmemLine>();
    for (uint32_t i = 0; i < packet_ref::LINE_SIZE; ++i) {
      line->mask[i] = (f.byteen[i / 8] >> (i % 8)) & 1;
      line->data[i] = uint8_t(f.word[i / 8] >> (8 * (i % 8)));
    }
    DlmemReqPkt p;
    p.dst = f.dst;
    p.src = f.src;
    p.op = MemOp::ST;
    p.lmem_addr = uint64_t(f.addr) * packet_ref::LINE_SIZE;
    p.tag = f.slot;
    p.dxa = true;
    p.line = line;
    p.mbar_valid = true;
    p.mbar_addr = uint64_t(f.mbar) * 8;
    return p;
  }

  Net net_;
  std::vector<bool> line_sent_;
  std::vector<bool> had_lmem_;
  std::vector<uint32_t> slot_mask_;
};

int run_rows(const std::string& mode, const std::vector<uint32_t>& seeds, uint32_t copies, const std::string& csv) {
  for (auto seed : (mode != "rows-random") ? std::vector<uint32_t>{seeds.front()} : seeds) {
    rows::Options opts;
    opts.mode = mode;
    opts.seed = seed;
    opts.copies = copies;
    RowSimxDut dut;
    rows::Bench bench(dut, opts);
    uint32_t failures = bench.run();
    if (failures != 0) {
      std::cout << "FAILED: mode " << mode << " seed " << seed << ": " << bench.first_failure()
                << " [" << failures << " check(s)]" << std::endl;
      return 1;
    }
    std::cout << "mode " << mode << " seed " << seed << ": cycles=" << bench.cycles() << " lines=" << bench.lines()
              << " completions=" << bench.compls() << " stalls=" << bench.stalls()
              << " overtaken=" << bench.overtaken() << std::endl;
    if (mode == "rows" && !csv.empty()) {
      bench.write_csv(csv);
      std::cout << "wrote " << csv << std::endl;
    }
  }
  return 0;
}
#endif

// The same endpoints driven by the st.async/red.async bench: each core's first
// LSU block offers translated async lanes to its egress, which sends every one
// through the network, its own core's included.
class AsyncSimxDut final : public async::Dut {
public:
  AsyncSimxDut()
    : req_sent_(ep::NCC, false)
    , had_lmem_(ep::NCC, false)
    , counted_(ep::NCC, 0)
    , slot_op_(ep::NCC, std::vector<MemOp>(2 * ep::SLOTS, MemOp::ST)) {
    for (uint32_t c = 0; c < ep::NCC; ++c) {
      net_.egress[c]->SentOut.tx_callback([this, c](const uint32_t&, uint64_t) { counted_[c] = 1; });
    }
  }

  // The local-memory op code the bench sees (to_amo_op()) of a red.async op.
  uint32_t amo_code(uint8_t op) const override {
    return to_amo_op(red_memop(op));
  }

  uint32_t amo_complete_tx() const override {
    return ep::OP_MBAR_COMPLETE_TX;
  }

  void cycle(const async::In& in, async::Out& out) override {
    for (uint32_t c = 0; c < ep::NCC; ++c) {
      auto& ig = *net_.ingress[c];
      if (in.req[c] && !req_sent_[c]) {
        net_.egress[c]->ReqIn.at(0).send(this->make_req(c, *in.req[c]), 0);
        req_sent_[c] = true;
      }
      had_lmem_[c] = !ig.LmemReqOut.empty();
      if (in.lrsp_valid[c]) {
        uint32_t tag = in.lrsp_tag[c];
        MemRsp rsp(tag);
        if (slot_op_[c].at(tag) != MemOp::ST) {
          rsp.data = zero_block();
        }
        ig.LmemRspIn.send(rsp, 0);
      }
      counted_[c] = 0;
    }

    SimPlatform::instance().tick();

    for (uint32_t c = 0; c < ep::NCC; ++c) {
      auto& eg = *net_.egress[c];
      auto& ig = *net_.ingress[c];
      out.req_fire[c] = req_sent_[c] && eg.ReqIn.at(0).empty();
      if (out.req_fire[c]) {
        req_sent_[c] = false;
      }
      auto& q = out.lmem[c];
      q = async::LmemV();
      if (had_lmem_[c] && in.lmem_ready[c]) {
        slot_op_[c].at(ig.LmemReqOut.peek().tag) = ig.LmemReqOut.peek().op;
        take_lmem(ig, q);
      }
      auto& d = out.dma[c];
      d = async::DmaV();
    #ifdef DLMEM_EP_ROWS
      if (in.dma_ready[c]) {
        for (auto& req : take_line(ig)) {
          const uint32_t waddr = uint32_t((req.addr & ~uint64_t(VX_CFG_MEM_BLOCK_SIZE - 1)) - ep::LMEM_BASE) >> 3;
          d.fire = true;
          for (uint32_t w = 0; w < VX_CFG_MEM_BLOCK_SIZE / 8; ++w) {
            const uint8_t be = uint8_t(req.byteen >> (8 * w));
            if (be != 0) {
              ++d.words;
              d.waddr = waddr + w;
              d.byteen = be;
              d.data = load_word(req.data, 8 * w);
            }
          }
        }
      }
    #endif
      out.reply[c] = (net_.send[c]->RspIn.size() != 0);
      out.counted[c] = counted_[c];
      while (!eg.DoneOut.empty()) {
        eg.DoneOut.pop();
      }
      while (!eg.RspOut.at(0).empty()) {
        eg.RspOut.at(0).pop();
      }
      out.eg_empty[c] = eg.empty();
      out.in_empty[c] = ig.empty();
    }
  }

private:
  // The LSU request op of a red.async op (funct5).
  static MemOp red_memop(uint8_t op) {
    switch (op) {
    case async::F5_ADD:   return MemOp::AMO_ADD;
    case async::F5_MIN_S:
    case async::F5_MIN_U: return MemOp::AMO_MIN;
    case async::F5_MAX_S:
    case async::F5_MAX_U: return MemOp::AMO_MAX;
    case async::F5_AND:   return MemOp::AMO_AND;
    case async::F5_OR:    return MemOp::AMO_OR;
    case async::F5_XOR:   return MemOp::AMO_XOR;
#ifdef VX_CFG_EXT_FPAMO_ENABLE
    case async::F5_INC:   return MemOp::AMO_INC;
    case async::F5_DEC:   return MemOp::AMO_DEC;
#endif
    default:              std::abort();
    }
  }

  LsuReq make_req(uint32_t c, const async::Req& v) {
    LsuReq r(ep::NL);
    const async::Lane* first = v.lanes.at(__builtin_ctz(v.mask));
    r.op = first->ld ? MemOp::LD : first->red ? red_memop(first->op) : MemOp::ST;
    r.flags.amo_unsigned = first->uns;
    r.flags.async = !first->ld;
    for (uint32_t l = 0; l < ep::NL; ++l) {
      const async::Lane* lv = v.lanes[l];
      if (!lv) {
        continue;
      }
      uint64_t lb = uint64_t(lv->waddr) * 8 + __builtin_ctz(lv->byteen);
      uint32_t off = word_off(lv->waddr);
      r.mask.set(l);
      r.addrs[l] = ep::DLMEM_BASE | (uint64_t(lv->dst) << ep::LMEM_LOG) | lb;
      r.byteen[l] = uint64_t(lv->byteen) << off;
      auto blk = make_mem_block();
      std::memset(blk->data(), 0, blk->size());
      for (uint32_t i = 0; i < 8; ++i) {
        if (lv->byteen >> i & 1) {
          (*blk)[off + i] = uint8_t(lv->data >> (8 * i));
        }
      }
      r.data[l] = blk;
      r.amo_cmp[l] = uint64_t(lv->mbar) * 8;
      r.tids[l] = l;
      r.dlmem_remote.set(l);
      r.dlmem_core[l] = lv->dst;
    }
    r.cid = c;
    r.wid = v.wid;
    return r;
  }

  Net net_;
  std::vector<bool> req_sent_;
  std::vector<bool> had_lmem_;
  std::vector<uint8_t> counted_;
  std::vector<std::vector<MemOp>> slot_op_;   // core, local-memory tag -> op
};

int run_async(const std::string& mode, const std::vector<uint32_t>& seeds, uint32_t reqs, const std::string& csv) {
  for (auto seed : (mode == "async" || mode == "async-order") ? std::vector<uint32_t>{seeds.front()} : seeds) {
    async::Options opts;
    opts.mode = mode;
    opts.seed = seed;
    opts.reqs = reqs;
    AsyncSimxDut dut;
    async::Bench bench(dut, opts);
    uint32_t failures = bench.run();
    if (failures != 0) {
      std::cout << "FAILED: mode " << mode << " seed " << seed << ": " << bench.first_failure()
                << " [" << failures << " check(s)]" << std::endl;
      return 1;
    }
    std::cout << "mode " << mode << " seed " << seed << ": cycles=" << bench.cycles() << " lanes=" << bench.lanes()
              << " max_pending=" << bench.max_inflight() << std::endl;
    if (mode == "async" && !csv.empty()) {
      bench.write_csv(csv);
      std::cout << "wrote " << csv << std::endl;
    }
  }
  return 0;
}

void usage(const char* prog) {
  std::cerr << "usage: " << prog << " [--mode=random|hotspot|storeflood|loadflood|backpressure|lrsc|latency|all"
#ifdef DLMEM_EP_ROWS
               "|rows|rows-random|rows-overtake|rows-retired"
#endif
               "|async|async-random|async-order|async-lines]\n"
               "       [--seed=N] [--reqs=N] [--csv=FILE] [--trace=FILE] [--lrsc-assert]" << std::endl;
}

} // namespace

int main(int argc, char** argv) {
  std::vector<std::string> modes = ep::all_modes();
  std::vector<uint32_t> seeds = {1, 2};
  uint32_t reqs = 0;
  std::string csv;
  std::string trace_path;
  std::string row_mode;
  std::string async_mode;
  bool lrsc_assert = false;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strncmp(a, "--mode=", 7) == 0) {
      std::string m = a + 7;
      if (m != "all") {
      #ifdef DLMEM_EP_ROWS
        if (m.compare(0, 4, "rows") == 0) {
          row_mode = m;
          continue;
        }
      #endif
        if (m.compare(0, 5, "async") == 0) {
          async_mode = m;
          continue;
        }
        if (std::find(modes.begin(), modes.end(), m) == modes.end()) {
          usage(argv[0]);
          return 2;
        }
        modes = {m};
      }
    } else if (std::strncmp(a, "--seed=", 7) == 0) {
      seeds = {static_cast<uint32_t>(std::strtoul(a + 7, nullptr, 0))};
    } else if (std::strncmp(a, "--reqs=", 7) == 0) {
      reqs = static_cast<uint32_t>(std::strtoul(a + 7, nullptr, 0));
    } else if (std::strncmp(a, "--csv=", 6) == 0) {
      csv = a + 6;
    } else if (std::strcmp(a, "--lrsc-assert") == 0) {
      lrsc_assert = true;
    } else if (std::strncmp(a, "--trace=", 8) == 0) {
      trace_path = a + 8;
    } else {
      usage(argv[0]);
      return 2;
    }
  }
  if (!trace_path.empty() && (modes.size() != 1 || seeds.size() != 1)) {
    std::cerr << "--trace needs a single --mode and --seed" << std::endl;
    return 2;
  }

#ifdef DLMEM_EP_ROWS
  if (!row_mode.empty()) {
    std::cout << "dlmem_ep rows: sockets=" << rows::NUM_SOCKETS << " socket_size=" << rows::SOCKET_SIZE
              << " warps=" << ep::NW << std::endl;
    if (run_rows(row_mode, seeds, reqs, csv) != 0) {
      return 1;
    }
    std::cout << "PASSED" << std::endl;
    return 0;
  }
#endif

  if (!async_mode.empty()) {
    std::cout << "dlmem_ep async: sockets=" << async::NUM_SOCKETS << " socket_size=" << async::SOCKET_SIZE
              << " lanes=" << ep::NL << " warps=" << ep::NW << std::endl;
    if (run_async(async_mode, seeds, reqs, csv) != 0) {
      return 1;
    }
    std::cout << "PASSED" << std::endl;
    return 0;
  }

  std::cout << "dlmem_ep: sockets=" << ep::NUM_SOCKETS << " socket_size=" << ep::SOCKET_SIZE
            << " blocks=" << ep::NB << " lanes=" << ep::NL << " warps=" << ep::NW << " zacas=" << ep::ZACAS
            << " lrsc_assert=" << lrsc_assert << std::endl;

  for (auto& mode : modes) {
    for (auto seed : (mode == "latency") ? std::vector<uint32_t>{seeds.front()} : seeds) {
      ep::Options opts;
      opts.mode = mode;
      opts.seed = seed;
      opts.reqs = reqs;
      std::ofstream trace_ofs;
      if (!trace_path.empty()) {
        trace_ofs.open(trace_path);
      }
      SimxDut dut(lrsc_assert);
      ep::Bench bench(dut, opts, trace_path.empty() ? nullptr : &trace_ofs);
      uint32_t failures = bench.run();
      if (failures != 0) {
        std::cout << "FAILED: mode " << mode << " seed " << seed << ": " << bench.first_failure()
                  << " [" << failures << " check(s)]" << std::endl;
        return 1;
      }
      std::cout << "mode " << mode << " seed " << seed << ": cycles=" << bench.cycles()
                << " lane_ops=" << bench.lane_ops() << " lmem_ops=" << bench.lmem_ops()
                << " max_st=" << bench.max_st() << " max_ld=" << bench.max_ld()
                << " releases=" << bench.releases() << " longest=" << bench.max_release() << " digest=" << std::hex << bench.digest()
                << std::dec << std::endl;
      if (mode == "latency" && !csv.empty()) {
        ep::Bench::write_csv(csv, bench.latency());
        std::cout << "wrote " << csv << std::endl;
      }
    }
  }
  std::cout << "PASSED" << std::endl;
  return 0;
}
