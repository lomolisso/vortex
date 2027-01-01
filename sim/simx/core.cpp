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

#include "core.h"

#include <bitset>
#include <vector>
#include <list>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <cstring>

#include "scheduler.h"
#include "decode.h"
#include "decompressor.h"
#include "sequencer.h"
#include "cache.h"
#include "local_mem.h"
#include "local_mem_switch.h"
#include "lsu_mem_adapter.h"
#include "scoreboard.h"
#include "operands.h"
#include "dispatcher.h"
#include "func_unit.h"
#include "alu_unit.h"
#include "fpu_unit.h"
#include "lsu_unit.h"
#include "sfu_unit.h"
#include "csr_unit.h"
#include "mem_coalescer.h"
#include "socket.h"
#include "cluster.h"
#include "processor_impl.h"
#include "kmu.h"
#include "debug.h"
#include "hier_table.h"
#ifdef VX_CFG_EXT_TCU_ENABLE
#include "tcu_unit.h"
#endif
#ifdef VX_CFG_VM_ENABLE
#include "mem/mmu.h"
#include <mem.h>
#endif
#include "cta_gang.h"
#include "dlmem/dlmem_ingress.h"
#include "dlmem/dlmem_xlate.h"
#include "dlmem/dlmem_wtrack.h"
#include "dlmem/dlmem_release.h"
#include "mbar_waiters.h"
#ifdef VX_CFG_EXT_DXA_ENABLE
#include "dxa_core.h"
#include "dxa_compl.h"
#include "bg_unit.h"
#endif
#include "traffic_taps.h"

using namespace vortex;

class Core::Impl {
public:
  Impl(const SimContext& ctx, Core* simobject)
    : simobject_(simobject)
    , sequencers_(VX_CFG_NUM_WARPS)
    , mpm_class_(0)
    , ibuffers_(VX_CFG_NUM_WARPS)
    , operands_(VX_CFG_ISSUE_WIDTH)
    , dispatchers_((uint32_t)FUType::Count)
    , func_units_((uint32_t)FUType::Count)
    , lmem_switch_(VX_CFG_NUM_LSU_BLOCKS)
    , mem_coalescers_(VX_CFG_NUM_LSU_BLOCKS)
    , fetch_latch_(ctx, "fetch_latch", 2, 2)
    , decode_latch_(ctx, "decode_latch", 1, 2)
    , pending_icache_(VX_CFG_NUM_WARPS)
    , ibuffer_arbs_(VX_CFG_ISSUE_WIDTH)
    , fu_credits_(VX_CFG_ISSUE_WIDTH, std::vector<uint32_t>((uint32_t)FUType::Count, 0))
    , fu_goingfull_(VX_CFG_ISSUE_WIDTH, BitVector<>((uint32_t)FUType::Count, 0))
    , fu_full_(VX_CFG_ISSUE_WIDTH, BitVector<>((uint32_t)FUType::Count, 0))
    , fu_held_(VX_CFG_ISSUE_WIDTH, false)
    , commit_held_(VX_CFG_ISSUE_WIDTH, nullptr)
    , ibuf_inflight_(VX_CFG_NUM_WARPS, 0)
  {
    const std::string& name = simobject_->name();
    char sname[100];

    // create scheduler (SimObject) — also creates the CTA dispatcher.
    snprintf(sname, 100, "%s-scheduler", name.c_str());
    scheduler_ = SimPlatform::instance().create_object<Scheduler>(sname, simobject_);

    // create decoder (SimObject)
    snprintf(sname, 100, "%s-decoder", name.c_str());
    decoder_ = SimPlatform::instance().create_object<Decoder>(sname, instr_pool_);

  #ifdef VX_CFG_EXT_C_ENABLE
    // create RVC fetch decompressor (SimObject) — owns per-warp half-word
    // buffer + refetch queue. Resets via SimObject::on_reset.
    snprintf(sname, 100, "%s-decompressor", name.c_str());
    decompressor_ = SimPlatform::instance().create_object<Decompressor>(sname, VX_CFG_NUM_WARPS);
  #endif

    // create scoreboard (SimObject)
    snprintf(sname, 100, "%s-scoreboard", name.c_str());
    scoreboard_ = SimPlatform::instance().create_object<Scoreboard>(sname);

    // create per-warp sequencers (SimObject)
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
      snprintf(sname, 100, "%s-sequencer%d", name.c_str(), w);
      sequencers_.at(w) = SimPlatform::instance().create_object<Sequencer>(sname, simobject_, instr_pool_);
    }

    // create operands
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      ibuffer_arbs_.at(iw) = Arbiter(ArbiterType::GTO, PER_ISSUE_WARPS);
      snprintf(sname, 100, "%s-operand%d", name.c_str(), iw);
      operands_.at(iw) = Operands::Create(sname, simobject_);
    }

    // create ibuffers
    for (uint32_t i = 0; i < ibuffers_.size(); ++i) {
      snprintf(sname, 100, "%s-ibuffer%d", name.c_str(), i);
      ibuffers_.at(i) = TFifo<instr_trace_t*>::Create(sname, 1, VX_CFG_IBUF_SIZE);
    }

    // Block 0's first dcache port crosses the hardware's host-flush injection
    // stage, one register more than the others. Only fence tokens model that
    // skew: it decides whether a warp's tokens share one shared-level drain.
    const auto port0_fence_delay = [](uint32_t b) { return (b == 0) ? 1u : 0u; };

    // create the memory coalescer
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      snprintf(sname, 100, "%s-coalescer%d", name.c_str(), b);
      mem_coalescers_.at(b) = MemCoalescer::Create(sname, LSU_CHANNELS, DCACHE_CHANNELS, DCACHE_WORD_SIZE, LSU_QUEUE_OUT_SIZE, 1, port0_fence_delay(b));
    }

    // create local memory.
    // The DXA drains one full LMEM row per cycle; a row wider than the 64B
    // mem_block byteen scope arrives as multiple same-cycle block writes on
    // adjacent input ports (see DxaCore::LMEM_PORTS_PER_CORE).
    snprintf(sname, 100, "%s-lmem", name.c_str());
    uint32_t lmem_num_reqs = LMEM_DXA_PORT;
#ifdef VX_CFG_EXT_DXA_ENABLE
    static_assert(LMEM_DXA_ROW_PORT == LMEM_DXA_PORT + DxaCore::LMEM_PORTS_PER_CORE,
                  "the DXA row port follows the DXA's");
    lmem_num_reqs = LMEM_DXA_ROW_PORT + DlmemIngress::DMA_BLOCKS;
#endif
    local_mem_ = LocalMem::Create(sname, LocalMem::Config{
      (1 << VX_CFG_LMEM_LOG_SIZE),
      LSU_WORD_SIZE,
      lmem_num_reqs,
      LMEM_DXA_PORT,
      log2ceil(VX_CFG_LMEM_NUM_BANKS),
      false
      , LSU_NUM_REQS
      , LSU_NUM_REQS
    #ifdef VX_CFG_EXT_DXA_ENABLE
      , LMEM_DXA_COMPL_PORT
      , LMEM_DXA_ROW_PORT
    #endif
    });

    // create lmem switch
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      snprintf(sname, 100, "%s-lmem_switch%d", name.c_str(), b);
      lmem_switch_.at(b) = LocalMemSwitch::Create(sname, 1);
    }

    // create per-block lmem adapters
    std::vector<LsuMemAdapter::Ptr> lsu_lmem_adapter(VX_CFG_NUM_LSU_BLOCKS);
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      snprintf(sname, 100, "%s-lsu_lmem_adapter%d", name.c_str(), b);
      lsu_lmem_adapter.at(b) = LsuMemAdapter::Create(sname, LSU_CHANNELS, 1);
    }

    // connect lmem switch to per-block adapters
    // The SM's one array, after the local memory's client ports and the LSU
    // switches, so it takes their accesses in the cycle they present them.
    snprintf(sname, 100, "%s-sm_sram", name.c_str());
    sm_sram_ = SmSram::Create(sname, SmSram::Config{VX_CFG_NUM_LSU_BLOCKS});
    {
      auto& ap = local_mem_->ArrayPorts;
      for (uint32_t c = 1; c < SmSram::RD_ROWS; ++c) {  // row port 0 is the tensor unit's
        ap.RowRdOut.at(c).bind(&sm_sram_->RowRdIn.at(c));
        sm_sram_->RowRspOut.at(c).bind(&ap.RowRspIn.at(c));
      }
      for (uint32_t w = 0; w < 2; ++w) {
        ap.WrOut.at(w).bind(&sm_sram_->WrIn.at(1 + w));
      }
      for (uint32_t a = 0; a < 2; ++a) {
        ap.AmoOut.at(a).bind(&sm_sram_->AmoIn.at(a));
        sm_sram_->AmoRspOut.at(a).bind(&ap.AmoRspIn.at(a));
      }
      sm_sram_->DsmemBusyOut.bind(&ap.DsmemBusyIn);
    }
    for (uint32_t k = 0; k < 3; ++k) {
      sm_sram_->CommitOut.at(k).bind(&local_mem_->CommitOut.at(k));
    }
    for (uint32_t i = 0; i < SmSram::BANKS; ++i) {
      sm_sram_->MbarEvtOut.at(i).bind(&local_mem_->MbarEvtOut.at(i));
    }
    smem_cfg_out_ = std::make_unique<SimChannel<SmSramCfg>>(simobject_);
    smem_cfg_out_->bind(&sm_sram_->CfgIn);
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      lmem_switch_.at(b)->ReqOutLmem.bind(&sm_sram_->LsuReqIn.at(b));
      sm_sram_->LsuRspOut.at(b).bind(&lmem_switch_.at(b)->RspInLmem);
    }

    // The SM's L1 on the array: the switches' global legs in, the core's one
    // dcache port out. It ticks after the array, whose same-cycle outputs it takes.
    snprintf(sname, 100, "%s-sm_l1", name.c_str());
    sm_l1_ = SmL1::Create(sname, SmL1::Config{VX_CFG_NUM_LSU_BLOCKS});
    smem_l1_cfg_out_ = std::make_unique<SimChannel<SmSramCfg>>(simobject_);
    smem_l1_cfg_out_->bind(&sm_l1_->CfgIn);
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      lmem_switch_.at(b)->ReqOutDC.bind(&sm_l1_->LsuReqIn.at(b));
      sm_l1_->LsuRspOut.at(b).bind(&lmem_switch_.at(b)->RspInDC);
    }
    sm_l1_->GlReqOut.bind(&sm_sram_->GlReqIn);
    sm_sram_->GlRspOut.bind(&sm_l1_->GlRspIn);
    sm_sram_->WfRetiredOut.bind(&sm_l1_->WfRetiredIn);
    sm_l1_->FillOut.bind(&sm_sram_->WrIn.at(0));
    sm_sram_->FillDoneOut.bind(&sm_l1_->FillDoneIn);
    sm_l1_->MemReqOut.bind(&simobject_->dcache_req_out.at(0));
    simobject_->dcache_rsp_in.at(0).bind(&sm_l1_->MemRspIn);

    if (TrafficStats::on()) {
      this->count_traffic(name);
    }

    // connect per-block lmem adapters to local memory ports
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      for (uint32_t c = 0; c < LSU_CHANNELS; ++c) {
        lsu_lmem_adapter.at(b)->ReqOut.at(c).bind(&local_mem_->Inputs.at(b * LSU_CHANNELS + c));
        local_mem_->Outputs.at(b * LSU_CHANNELS + c).bind(&lsu_lmem_adapter.at(b)->RspIn.at(c));
      }
    }


    // initialize dispatchers
    auto create_dispatcher = [&](FUType fu, uint32_t queue_size, bool out_buf, uint32_t blocks, uint32_t lanes) {
      dispatchers_.at((int)fu) = SimPlatform::instance().create_object<Dispatcher>(name.c_str(), simobject_, queue_size, out_buf, blocks, lanes);
    };
    // A unit as wide as the issue stage takes its instructions straight from the queues.
    auto partial = [](uint32_t blocks, uint32_t lanes) {
      return blocks != VX_CFG_ISSUE_WIDTH || lanes != VX_CFG_SIMD_WIDTH;
    };
    create_dispatcher(FUType::ALU, VX_CFG_DISPATCH_QUEUE_SIZE, partial(VX_CFG_NUM_ALU_BLOCKS, VX_CFG_NUM_ALU_LANES), VX_CFG_NUM_ALU_BLOCKS, VX_CFG_NUM_ALU_LANES);
    create_dispatcher(FUType::FPU, VX_CFG_DISPATCH_QUEUE_SIZE, partial(VX_CFG_NUM_FPU_BLOCKS, VX_CFG_NUM_FPU_LANES), VX_CFG_NUM_FPU_BLOCKS, VX_CFG_NUM_FPU_LANES);
    // The LSU model holds its input buffer itself (req_queue).
    create_dispatcher(FUType::LSU, VX_CFG_DISPATCH_QUEUE_SIZE, false, VX_CFG_NUM_LSU_BLOCKS, VX_CFG_NUM_LSU_LANES);
    create_dispatcher(FUType::SFU, VX_CFG_SFU_DISPATCH_QUEUE_SIZE, true, VX_CFG_NUM_SFU_BLOCKS, VX_CFG_NUM_SFU_LANES);
  #ifdef VX_CFG_EXT_TCU_ENABLE
    create_dispatcher(FUType::TCU, VX_CFG_TCU_DISPATCH_QUEUE_SIZE, true, VX_CFG_NUM_TCU_BLOCKS, VX_CFG_NUM_TCU_LANES);
  #endif

    // initialize execute units
    snprintf(sname, 100, "%s-alu", name.c_str());
    func_units_.at((int)FUType::ALU) = SimPlatform::instance().create_object<AluUnit>(sname, simobject_);
    snprintf(sname, 100, "%s-fpu", name.c_str());
    func_units_.at((int)FUType::FPU) = SimPlatform::instance().create_object<FpuUnit>(sname, simobject_);
    snprintf(sname, 100, "%s-lsu", name.c_str());
    func_units_.at((int)FUType::LSU) = SimPlatform::instance().create_object<LsuUnit>(sname, simobject_);
    snprintf(sname, 100, "%s-sfu", name.c_str());
    func_units_.at((int)FUType::SFU) = SimPlatform::instance().create_object<SfuUnit>(sname, simobject_);
  #ifdef VX_CFG_EXT_TCU_ENABLE
    snprintf(sname, 100, "%s-tcu", name.c_str());
    tcu_unit_ = SimPlatform::instance().create_object<TcuUnit>(sname, simobject_);
    func_units_.at((int)FUType::TCU) = tcu_unit_;

    // The operand fetch reads the SM's array through its own row port.
    {
      auto& tbuf = tcu_unit_->tbuf();
      tbuf->row_req_out.bind(&sm_sram_->RowRdIn.at(0));
      sm_sram_->RowRspOut.at(0).bind(&tbuf->row_rsp_in);
    }
  #endif

    // commit queues — per-iw, per-FU staging fed at runtime in commit() by
    // routing per-block FU outputs on trace->wid (no static binding because
    // the iw is not knowable at setup time when NUM_*_BLOCKS <
    // VX_CFG_ISSUE_WIDTH). Selection happens inside commit() itself so a
    // granted beat retires one registered stage after the FU presents it.
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      auto& queues = commit_queues_.emplace_back();
      for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
        queues.emplace_back(std::make_unique<SimChannel<instr_trace_t*>>(simobject_, 2));
      }
    }

    // Every LSU request and fence crosses the aperture translation on its way
    // to the switch; the TCU metadata client bypasses it, as no window address
    // ever reaches it.
    snprintf(sname, 100, "%s-dlmem_xlate", name.c_str());
    dlmem_xlate_ = DlmemXlate::Create(sname, dlmem_cfg(), simobject_->id(), VX_CFG_NUM_LSU_BLOCKS,
                                      /*abort_on_oob*/ true, /*abort_on_remote*/ false);
    // Created after the translation and the SFU: both read drained() as the
    // RTL's registered value, before this cycle's counts land.
    snprintf(sname, 100, "%s-dlmem_wtrack", name.c_str());
    dlmem_wtrack_ = DlmemWTrack::Create(sname, VX_CFG_NUM_LSU_BLOCKS, VX_CFG_NUM_WARPS, DLMEM_WT_LIMIT);
    snprintf(sname, 100, "%s-dlmem_release", name.c_str());
    dlmem_release_ = DlmemRelease::Create(sname, VX_CFG_NUM_LSU_BLOCKS, VX_CFG_NUM_WARPS);
    // Local-access lanes from the translation to their bank commit; created
    // after them for the same reason.
    snprintf(sname, 100, "%s-lmem_acc_track", name.c_str());
    lmem_acc_track_ = DlmemWTrack::Create(sname, VX_CFG_NUM_LSU_BLOCKS, VX_CFG_NUM_WARPS, DLMEM_LACC_LIMIT,
                                          VX_CFG_LMEM_NUM_BANKS);
    snprintf(sname, 100, "%s-mbar_waiters", name.c_str());
    mbar_waiters_ = MbarWaiterTable::Create(sname, VX_CFG_LMEM_NUM_BANKS, VX_CFG_NUM_LSU_BLOCKS,
                                            VX_CFG_MBAR_SUSPEND_CYCLES);
    {
      auto lsu = std::static_pointer_cast<LsuUnit>(func_units_.at((int)FUType::LSU));
      for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
        lsu->XlateReqOut.at(b).bind(&dlmem_xlate_->ReqIn.at(b));
        dlmem_xlate_->ReqOut.at(b).bind(&lmem_switch_.at(b)->ReqIn);
        dlmem_xlate_->WtIncOut.at(b).bind(&dlmem_wtrack_->IncIn.at(b));
        dlmem_xlate_->RelReqOut.at(b).bind(&dlmem_release_->ReqIn.at(b));
        dlmem_xlate_->LaccIncOut.at(b).bind(&lmem_acc_track_->IncIn.at(b));
        lsu->UnlockOut.at(b).bind(&scheduler_->UnlockIn.at(b));
      }
      simobject_->warp_spawn_out.bind(&lsu->SpawnIn);
    #ifdef VX_CFG_EXT_TCU_ENABLE
      for (uint32_t b = 0; b < VX_CFG_NUM_TCU_BLOCKS; ++b) {
        tcu_unit_->UnlockOut.at(b).bind(&scheduler_->UnlockIn.at(VX_CFG_NUM_LSU_BLOCKS + b));
      }
    #endif
      for (uint32_t i = 0; i < VX_CFG_LMEM_NUM_BANKS; ++i) {
        local_mem_->CommitOut.at(i).bind(&lmem_acc_track_->CommitIn.at(i));
      }
      for (uint32_t i = 0; i < VX_CFG_LMEM_NUM_BANKS; ++i) {
        local_mem_->MbarEvtOut.at(i).bind(&mbar_waiters_->BankEvtIn.at(i));
      }
      for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
        lsu->MbarRetireOut.at(b).bind(&mbar_waiters_->RetireIn.at(b));
      }
      mbar_waiters_->UnlockOut.bind(&scheduler_->MbarUnlockIn);
      // Per LSU block, after the LSU: the cp.async unit takes the block's issue
      // events and responses in their cycle; its writer's adapter follows it.
      for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
        snprintf(sname, 100, "%s-cpa%d", name.c_str(), b);
        auto cpa = CpaUnit::Create(sname, b);
        cpa_units_.push_back(cpa);
        // cp.async lanes go to the array's fill class.
        lsu->CpaIssueOut.at(b).bind(&cpa->IssueIn);
        lsu->CpaRspOut.at(b).bind(&cpa->RspIn);
        cpa->StatusOut.bind(&lsu->CpaStatusIn.at(b));
        cpa->UnlockOut.bind(&scheduler_->UnlockIn.at(Scheduler::CPA_UNLOCK_BASE + b));
        cpa->ReqOut.bind(&sm_sram_->CpaReqIn.at(b));
        sm_sram_->CpaRspOut.at(b).bind(&cpa->AckIn);
      }
    #ifdef VX_CFG_EXT_DXA_ENABLE
      for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
        dlmem_xlate_->PfRspOut.at(b).bind(&lsu->PfRspIn.at(b));
      }
    #endif
    }
    dlmem_xlate_->set_drained_query([wtrack = dlmem_wtrack_.get(), lacc = lmem_acc_track_.get()](uint32_t wid) {
      return wtrack->drained(wid) && lacc->drained(wid);
    });
    dlmem_xlate_->set_granted_query([rel = dlmem_release_.get()](uint32_t b) { return rel->granted(b); });
    scheduler_->peer_wr_out().bind(&dlmem_xlate_->PeerWrIn);
  #ifdef VX_CFG_EXT_DXA_ENABLE
    // Created after the local memory, so it sees a bank's DXA commit in the
    // cycle the bank makes it.
    snprintf(sname, 100, "%s-dxa_compl", name.c_str());
    dxa_compl_ = DxaCompl::Create(sname, VX_CFG_LMEM_NUM_BANKS);
    local_mem_->DxaWrOut.bind(&dxa_compl_->WrIn);
    dxa_compl_->TxbarOut.bind(&scheduler_->barrier_unit().TxbarIn);
    dxa_compl_->FreeOut.bind(&local_mem_->DxaFreeIn);
    dxa_compl_->ReqOut.bind(&local_mem_->Inputs.at(LMEM_DXA_COMPL_PORT));
    local_mem_->Outputs.at(LMEM_DXA_COMPL_PORT).bind(&dxa_compl_->RspIn);
    {
      auto sfu = std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU));
      auto cta = scheduler_->cta_dispatcher();
      cta->DxaSlotOut.at(0).bind(&dxa_compl_->SlotIn);
      cta->DxaSlotOut.at(1).bind(&sfu->dxa_slot_in);
    #ifdef VX_CFG_EXT_TCU_ENABLE
      cta->DxaSlotOut.at(3).bind(&tcu_unit_->SlotIn);
    #endif
      // Created after the SFU, so it takes the DXA unit's group events in
      // their cycle.
      snprintf(sname, 100, "%s-bg_unit", name.c_str());
      bg_unit_ = BgUnit::Create(sname);
      sfu->dxa_unit().BgEvtOut.bind(&bg_unit_->EvtIn);
      sfu->dxa_unit().BgRelOut.bind(&bg_unit_->RelIn);
      bg_unit_->StateOut.bind(&sfu->dxa_unit().BgStateIn);
      bg_unit_->UnlockOut.bind(&scheduler_->UnlockIn.at(Scheduler::BG_UNLOCK));
      simobject_->BgComplIn.bind(&bg_unit_->ComplIn);
    }
  #endif

    this->reset();
  }

  void reset() {
    smem_cfg_dirty_ = true;
    for (auto& arb : ibuffer_arbs_) {
      arb.reset();
    }
    for (auto& fc : fu_credits_) {
      std::fill(fc.begin(), fc.end(), 0);
    }
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      fu_goingfull_.at(iw).reset();
      fu_full_.at(iw).reset();
      fu_held_.at(iw) = false;
      commit_held_.at(iw) = nullptr;
    }

    pending_instrs_.clear();
    lsu_pending_.fill(0);
    fence_clean_.reset();
    trace_pool_.reset();
    pending_ifetches_ = 0;

    std::fill(ibuf_inflight_.begin(), ibuf_inflight_.end(), 0);
    active_warps_.reset();
  }

  void tick() {
    this->smem_cfg_send();
    if (!trace_pool_.empty()) {
      this->commit();
      this->execute();
      this->issue();
      this->decode();
      this->fetch();
    }
    this->schedule();

    // mcycle stands still while the core has no warp, as in the RTL: the write-back
    // of the caches after a launch is no part of the kernel's time.
    if (scheduler_->running() || !pending_instrs_.empty())
      ++perf_stats_.cycles;
    DPN(2, std::flush);
  }

  // ----- Pipeline stages (private) -----

  void schedule() {
    // profiling
    perf_stats_.active_warps += scheduler_->active_warps().count();
    perf_stats_.stalled_warps += scheduler_->stalled_warps().count();
    // Warps activated since the last cycle, by a CTA dispatch or a wspawn: the
    // LSU clears their release state.
    auto spawned = scheduler_->active_warps() & ~active_warps_;
    active_warps_ = scheduler_->active_warps();
    if (spawned.any()) {
      simobject_->warp_spawn_out.send(spawned, 1);
    }

    scheduler_->dispatch_cta();  // the CTA launch does not wait on fetch
    if (fetch_latch_.full())
      return;

    // eligible warps: ibuffer not yet saturated
    WarpMask warp_mask;
    for (uint32_t w = 0, nw = VX_CFG_NUM_WARPS; w < nw; ++w) {
      if (ibuf_inflight_.at(w) < VX_CFG_IBUF_SIZE) {
        warp_mask.set(w);
      }
    }

    auto trace = scheduler_->schedule(warp_mask);
    if (trace == nullptr) {
      ++perf_stats_.sched_idle;
      return;
    }

    fetch_latch_.push(trace);
    DT(3, simobject_->name() << "-pipeline schedule: " << *trace);
    pending_instrs_.push_back(trace);
    ++ibuf_inflight_.at(trace->wid);
    perf_stats_.issued_warps += 1;
    perf_stats_.issued_threads += trace->tmask.count();
  }

  void fetch() {
    perf_stats_.ifetch_latency += pending_ifetches_;

  #ifdef VX_CFG_VM_ENABLE
    // With VM, fetch reads/writes the icache MMU's upstream channels.
    // The MMU translates and forwards to simobject_->icache_req_out
    // downstream (driven by SimChannel binding in the constructor).
    auto& icache_rsp = icache_mmu_->RspOut.at(0);
    auto& icache_req = icache_mmu_->ReqIn.at(0);
  #else
    auto& icache_rsp = simobject_->icache_rsp_in.at(0);
    auto& icache_req = simobject_->icache_req_out.at(0);
  #endif

    // handle icache response — extract instruction word from the TLM line payload
    if (!icache_rsp.empty()){
      auto& mem_rsp = icache_rsp.peek();
      auto trace = pending_icache_.at(mem_rsp.tag);
      assert(mem_rsp.data && "icache response must carry line payload");

    #ifdef VX_CFG_EXT_C_ENABLE
      // Decompressor classifies the rsp: emit-ready (sets trace->code) or
      // queues a refetch internally for cross-word 32-bit completion.
      bool emit = decompressor_->on_icache_rsp(trace, *mem_rsp.data);
      bool progressed = !emit || decode_latch_.try_push(trace);
    #else
      bool emit = true;
      bool progressed = false;
      if (decode_latch_.try_push(trace)) {
        uint32_t offset = trace->PC & (VX_CFG_MEM_BLOCK_SIZE - 1);
        std::memcpy(&trace->code, mem_rsp.data->data() + offset, sizeof(uint32_t));
        progressed = true;
      }
    #endif
      if (progressed) {
        if (emit) {
          DP(1, "Fetch: code=0x" << std::hex << trace->code << std::dec << ", cid=" << trace->cid
                 << ", wid=" << trace->wid << ", tmask=" << trace->tmask
                 << ", PC=0x" << std::hex << trace->PC << " (#" << std::dec << trace->uuid << ")");
        }
        DT(3, simobject_->name() << " icache-rsp: addr=0x" << std::hex << trace->PC << ", tag=0x" << mem_rsp.tag << std::dec << ", " << *trace);
        pending_icache_.release(mem_rsp.tag);
        icache_rsp.pop();
        --pending_ifetches_;
      }
    }

    // send icache request — under EXT_C the FSM drains pending refetches
    // (cross-word completions) before fresh schedule traces.
    instr_trace_t* trace = nullptr;
    Word           req_addr = 0;
  #ifdef VX_CFG_EXT_C_ENABLE
    bool           from_refetch = false;
    {
      auto pick = decompressor_->pick_request(fetch_latch_.empty() ? nullptr
                                                              : fetch_latch_.peek());
      trace        = pick.trace;
      req_addr     = pick.addr;
      from_refetch = pick.from_refetch;
    }
  #else
    if (!fetch_latch_.empty()) {
      trace    = fetch_latch_.peek();
      req_addr = trace->PC;
    }
  #endif
    if (trace == nullptr)
      return;

    // Avoid leaking icache tags when the request port back-pressures.
    if (pending_icache_.full()) {
      ++perf_stats_.fetch_stalls;
      return;
    }

    MemReq mem_req;
    // Address goes downstream as VA. The icache MMU (under VX_CFG_VM_ENABLE)
    // substitutes PA before forwarding; with VM off, this is just the PA.
    mem_req.addr  = req_addr;
    // op defaults to MemOp::LD — icache request is a load.
    uint32_t tag = pending_icache_.allocate(trace);
    mem_req.tag   = tag;
    mem_req.hart_id   = trace->cid;
    mem_req.uuid  = trace->uuid;
    if (icache_req.try_send(mem_req)) {
      DT(3, simobject_->name() << " icache-req: addr=0x" << std::hex << mem_req.addr << ", tag=0x" << mem_req.tag << std::dec << ", " << *trace);
    #ifdef VX_CFG_EXT_C_ENABLE
      decompressor_->commit_request(from_refetch);
      if (!from_refetch) fetch_latch_.pop();
    #else
      fetch_latch_.pop();
    #endif
      ++perf_stats_.ifetches;
      ++pending_ifetches_;
    } else {
      pending_icache_.release(tag);
      ++perf_stats_.fetch_stalls;
    }
  }

  void decode() {
    if (decode_latch_.empty())
      return;

    auto trace = decode_latch_.peek();

    // check ibuffer capacity
    auto& ibuffer = ibuffers_.at(trace->wid);
    if (ibuffer->full()) {
      if (!trace->log_once(true)) {
        DT(4, simobject_->name() << " ibuffer-stall: " << *trace);
      }
      ++perf_stats_.ibuf_stalls;
      return;
    } else {
      trace->log_once(false);
    }

    if (decoder_->fe_prefix(trace->wid, trace->code)) { scheduler_->advance_pc(trace, 4); scheduler_->resume(trace->wid); if (ibuf_inflight_.at(trace->wid) > 0) { --ibuf_inflight_.at(trace->wid); } pending_instrs_.remove(trace); trace->~instr_trace_t(); trace_pool_.deallocate(trace, 1); decode_latch_.pop(); return; }
    auto instr = decoder_->decode(trace->code, trace->uuid);
    DP(1, "Instr: " << *instr << " (#" << trace->uuid << ")");
    trace->instr_ptr   = instr;
    trace->fu_type     = instr->get_fu_type();
    trace->op_type     = instr->get_op_type();
    trace->dst_reg     = instr->get_dest_reg();
    trace->dst_bytesel = instr->get_dst_bytesel();
    for (uint32_t i = 0; i < NUM_SRC_REGS; ++i) {
      trace->src_regs[i] = instr->get_src_reg(i);
    }
    // Filter x0 for integer dest: writes to x0 are silent in RISC-V, so don't
    // reserve a scoreboard slot — the unit's writeback skips x0 too.
    auto dst = instr->get_dest_reg();
    trace->wb = (dst.type != RegType::None)
             && !(dst.type == RegType::Integer && dst.idx == 0);
    trace->fetch_stall = instr->is_wstall();
    // A warp blocked on a stalling instruction is released when that
    // instruction commits. Default to releasing every stalling instruction;
    // warp-control (SFU) refines this for ops whose warp is instead released by
    // the barrier/spawn machinery (see SfuUnit::on_tick), and the LSU for an
    // acquire AMO, whose warp it releases itself (DLMEM builds).
    trace->resume_warp = trace->fetch_stall;

    // Advance the warp's PC by the instruction's true size (2 bytes for RVC,
    // 4 bytes otherwise). Branch/JAL/JALR commit later overrides warp.PC
    // with the resolved target.
    {
      bool is_rvc = (trace->code & 0x3u) != 0x3u;
      scheduler_->advance_pc(trace, is_rvc ? 2 : 4);
    }

    // Resume warp for non-stalling instructions (ALU, FPU);
    // stalling instructions (LSU, SFU, TCU, branches) stay suspended until commit
    if (!trace->fetch_stall) {
      scheduler_->resume(trace->wid);
    }

    DT(3, simobject_->name() << "-pipeline decode: " << *trace);

    // insert to ibuffer
    ibuffer->push(trace);

    decode_latch_.pop();
  }

  void issue() {
    // dispatch operands
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      auto& operand = operands_.at(iw);
      if (operand->Output.empty())
        continue;
      auto trace = operand->Output.peek();
      if (dispatchers_.at((int)trace->fu_type)->Inputs.at(iw).try_send(trace)) {
        operand->Output.pop();
      }
    }

    // issue ibuffer instructions
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      bool any_scrb_blocked = false;
      BitVector<> ready_set(PER_ISSUE_WARPS);
      for (uint32_t w = 0; w < PER_ISSUE_WARPS; ++w) {
        uint32_t wid = w * VX_CFG_ISSUE_WIDTH + iw;
        auto& ibuffer = ibuffers_.at(wid);
        if (ibuffer->empty())
          continue;

        auto trace = ibuffer->peek();
        auto seq = sequencers_.at(wid);
        auto uop_trace = seq->get(trace);  // the cached uop or the next; none in a macro-op's setup cycle
        if (uop_trace == nullptr) continue;

        if (scoreboard_->in_use(uop_trace)) {
          auto uses = scoreboard_->get_uses(uop_trace);
          if (!uop_trace->log_once(true)) {
            DTH(4, "*** scoreboard-stall: dependents={");
            for (uint32_t j = 0, n = uses.size(); j < n; ++j) {
              auto& use = uses.at(j);
              __unused (use);
              if (j) DTN(4, ", ");
              DTN(4, use.reg_type << use.reg_id << " (#" << use.uuid << ")");
            }
            DTN(4, "}, " << *uop_trace << std::endl);
          }
          // Count once per cycle per issue slice regardless of how many
          // warps are blocked.
          any_scrb_blocked = true;
        } else {
          uop_trace->log_once(false);
          // FU lock: a uop sequence holds the whole slice until its last uop has
          // issued. Only the sequence's own uops come without an acquire.
          bool slice_held = fu_held_.at(iw);
          if (slice_held && uop_trace->instr_ptr->get_fu_lock()) {
            continue; // blocked by FU lock
          }
          // Dispatch credits: spent at issue, returned at unit accept, so that
          // everything on the way to a stalled unit fits its dispatch queue and
          // the shared operand path stays open for the other units. The holder
          // of the slice is exempt: nobody else may issue meanwhile.
          if (fu_full_.at(iw).test((int)uop_trace->fu_type) && !slice_held) {
            any_scrb_blocked = true;
            continue;
          }
        #ifdef VX_CFG_EXT_TCU_ENABLE
          if (scoreboard_->acc_full(uop_trace)) {
            any_scrb_blocked = true;
            continue;
          }
        #endif
        #ifdef VX_CFG_EXT_RTU_ENABLE
          // A TRACE macro must hold a ray-pool slot before its head uop enters
          // the SFU, or it stalls at the head of that unit's queue and starves
          // the WAIT that would release one. Claiming it here, rather than
          // testing for a free one, also keeps another core from taking the
          // last slot between issue and execute.
          if (!this->rtu_trace_reserve(uop_trace)) {
            continue; // ray pool full
          }
        #endif
          if (!this->warp_drained(uop_trace)) {
            any_scrb_blocked = true;
            continue;
          }
          ready_set.set(w); // mark instruction as ready
        }
      }

      if (ready_set.any()) {
        // select one instruction from ready set
        auto w = ibuffer_arbs_.at(iw).choose(ready_set);
        uint32_t wid = w * VX_CFG_ISSUE_WIDTH + iw;
        auto& ibuffer = ibuffers_.at(wid);
        auto trace = ibuffer->peek();

        // Retrieve the (already-generated) micro-op from the sequencer
        auto seq = sequencers_.at(wid);
        auto uop_trace = seq->get(trace);

        // to operand stage
        if (operands_.at(iw)->Input.try_send(uop_trace)) {
          ibuffer_arbs_.at(iw).accept(w);
          // capture register operands at issue (Operands owns regfile)
          operands_.at(iw)->fetch_operands(uop_trace);
          // spend a dispatch credit for the target FU
          ++fu_credits_.at(iw).at((int)uop_trace->fu_type);
          lsu_pending_.at(wid) += (uop_trace->fu_type == FUType::LSU);
          {
            auto lsu_p = std::get_if<LsuType>(&uop_trace->op_type);
            fence_clean_.set(wid, lsu_p && *lsu_p == LsuType::CFENCE && !this->warp_dirty(wid));
          }
        #ifdef VX_CFG_EXT_TCU_ENABLE
          if (auto tcu_p = std::get_if<TcuType>(&uop_trace->op_type)) {
            if (tcu_is_wgmma(*tcu_p))
              scoreboard_->reserve_acc(uop_trace);
            else if (*tcu_p == TcuType::COMMIT)
              tcu_unit_->commit_group(wid, scoreboard_->acc_issued(wid));
          }
        #endif
          DT(3, simobject_->name() << "-pipeline issue: " << *uop_trace);
          if (uop_trace->wb) {
            // update scoreboard
            scoreboard_->reserve(uop_trace);
          }
          scoreboard_->reserve_fcsr(uop_trace);
          // A release's CFENCE: a barrier waits for its commit.
          bool pending_uop = !trace->instr_ptr->is_macro_op();
        #ifdef VX_CFG_EXT_TCU_ENABLE
          pending_uop |= (uop_trace->fu_type == FUType::TCU);
        #endif
          if (uop_trace != trace && pending_uop)
            pending_instrs_.push_back(uop_trace);
          // Update FU lock state: 10=acquire, 01=release. The merge of the
          // operand collectors keeps the sequence contiguous from here to its
          // unit, so the next warp can follow at once (see Operands::on_tick).
          {
            bool first = uop_trace->instr_ptr->get_fu_lock();
            bool last = uop_trace->instr_ptr->get_fu_unlock();
            if (first != last)
              fu_held_.at(iw) = first;
          }
          // Advance sequencer; pop ibuffer only when all micro-ops issued
          if (seq->advance()) {
            // Resume warp for macro instructions that stalled fetch at decode
            if (trace->instr_ptr->is_macro_op()) {
              if (trace->fetch_stall) scheduler_->resume(trace->wid);
              // Macro trace never reaches commit (only micro-ops do),
              // so remove it from pending tracking and deallocate here.
              pending_instrs_.remove(trace);
              trace->~instr_trace_t();
              trace_pool_.deallocate(trace, 1);
            }
            ibuffer->pop();
            // Release ibuffer backpressure slot (matches ++ in schedule()).
            // Saturating decrement: flush_warp_pipeline only drains the
            // ibuffer + resets ibuf_inflight to 0, but fetch_latch_ /
            // decode-stage entries scheduled pre-trap can still arrive
            // at issue() post-flush and decrement the (now-zeroed)
            // counter. Async-trap users (RTU CB_YIELD path: AHS, CHS,
            // MISS) routinely hit this; a non-saturating decrement
            // underflows to UINT32_MAX and stalls scheduling. Proper
            // fix is to extend flush_warp_pipeline to also drain
            // fetch_latch_ + pending icache fetches for the warp.
            if (ibuf_inflight_.at(wid) > 0) {
              --ibuf_inflight_.at(wid);
            }
          }
        }
      }

      // The limit reaches the issue decision through two registers: the count's
      // own going-full flag and each warp's copy of it (VX_scoreboard).
      fu_full_.at(iw) = fu_goingfull_.at(iw);
      for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
        bool goingfull = fu_credits_.at(iw).at(fu) >= dispatchers_.at(fu)->queue_size() - 1;
        fu_goingfull_.at(iw).set(fu, goingfull);
      }

      // track scoreboard stalls
      if (any_scrb_blocked) {
        ++perf_stats_.scrb_stalls;
      }
    }
  }

  void execute() {
    // Dispatcher.Outputs are sized per FU's NUM_*_BLOCKS; FU.Inputs match.
    // Per-block 1:1 forward (the dispatcher already handled IW→NB aggregation).
    for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
      auto& dispatch = dispatchers_.at(fu);
      auto& func_unit = func_units_.at(fu);
      uint32_t nb = func_unit->num_blocks();
      // return the dispatch credit when the last packet leaves the queue
      for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
        if (dispatch->take_release(iw)) {
          assert(fu_credits_.at(iw).at(fu) != 0);
          --fu_credits_.at(iw).at(fu);
        }
      }
      for (uint32_t b = 0; b < nb; ++b) {
        if (dispatch->Outputs.at(b).empty())
          continue;
        auto trace = dispatch->Outputs.at(b).peek();
        if (func_unit->input(b).try_send(trace)) {
          dispatch->Outputs.at(b).pop();
        } else {
          // track functional unit stalls
          switch ((FUType)fu) {
          case FUType::ALU: ++perf_stats_.alu_stalls; break;
          case FUType::FPU: ++perf_stats_.fpu_stalls; break;
          case FUType::LSU: ++perf_stats_.lsu_stalls; break;
          case FUType::SFU: ++perf_stats_.sfu_stalls; break;
        #ifdef VX_CFG_EXT_TCU_ENABLE
          case FUType::TCU: ++perf_stats_.tcu_stalls; break;
        #endif
          default: assert(false);
          }
        }
      }
    }
  }

  void commit() {
    // Fan-in: route per-block FU outputs to per-iw commit queues by trace->wid.
    // Each FU has NUM_*_BLOCKS outputs; the original iw was lost during
    // dispatcher aggregation, so we recover it from the warp id and try_send
    // into the matching commit queue.
    for (uint32_t fu = 0; fu < (uint32_t)FUType::Count; ++fu) {
      auto& func_unit = func_units_.at(fu);
      uint32_t nb = func_unit->num_blocks();
      for (uint32_t b = 0; b < nb; ++b) {
        auto& fu_out = func_unit->output(b);
        if (fu_out.empty())
          continue;
        auto trace = fu_out.peek();
        uint32_t iw = trace->wid % VX_CFG_ISSUE_WIDTH;
        auto& arb_in = *commit_queues_.at(iw).at(fu);
        if (arb_in.try_send(trace)) {
          // Release the warp as soon as its stalling instruction's result leaves
          // the functional unit — the branch target / fence / warp-control is
          // resolved at that point. The release lands in stalled_warps so the
          // scheduler observes it next cycle.
          if (trace->eop && trace->resume_warp) {
            scheduler_->resume(trace->wid);
          }
          fu_out.pop();
        }
      }
    }

  #ifdef VX_CFG_EXT_TCU_ENABLE
    scoreboard_->acc_update();
  #endif

    // process completed instructions: one beat per issue slice per cycle,
    // granted fixed-priority in EX-unit order (ALU highest, then LSU, SFU,
    // FPU, TCU) — a busy higher class starves lower ones' writebacks.
    static constexpr FUType kCommitPrio[] = {
      FUType::ALU, FUType::LSU, FUType::SFU, FUType::FPU,
    #ifdef VX_CFG_EXT_TCU_ENABLE
      FUType::TCU,
    #endif
    };
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      SimChannel<instr_trace_t*>* granted = commit_held_.at(iw);
      if (!granted) {
        for (auto fu : kCommitPrio) {
          auto& queue = *commit_queues_.at(iw).at((uint32_t)fu);
          if (!queue.empty()) {
            granted = &queue;
            break;
          }
        }
      }
      if (!granted)
        continue;
      auto trace = granted->peek();

      // The tensor unit writes the bank this cycle: the result stays in the
      // arbiter's output register, and nobody overtakes it there.
      commit_held_.at(iw) = nullptr;
      if (trace->wb && operands_.at(iw)->acc_write_hits(trace)) {
        commit_held_.at(iw) = granted;
      #ifdef VX_CFG_EXT_TCU_ENABLE
        tcu_csv(SimPlatform::instance().cycles(), "rf", int32_t(iw), "wb_wait", "w" + std::to_string(trace->wid));
      #endif
        continue;
      }

      // advance to commit stage
      DT(3, simobject_->name() << "-pipeline commit: " << *trace);
      assert(trace->cid == simobject_->id());

      // Per-pid writeback: dispatcher splits multi-pid traces into copies
      // each carrying its own lane-subset tmask + dst_data; every pid pass
      // writes back independently. Scoreboard release counts COMMITS via
      // num_pkts (set by dispatcher at sop) rather than gating on eop —
      // cache responses can complete out of order, so a SIMD-split eop
      // packet may reach commit before its peers; releasing on eop would
      // expose stale lanes to the next dependent instruction's
      // fetch_operands. Perf accounting still gates on eop.
      bool complete = trace->eop;
      if (trace->wb) {
        operands_.at(iw)->writeback(trace);
        complete = scoreboard_->commit_packet(trace);
        if (complete) {
          scoreboard_->release(trace);
        }
      }
      if (complete) {
        lsu_pending_.at(trace->wid) -= (trace->fu_type == FUType::LSU);
      }
      scoreboard_->commit_fcsr(trace);

      if (trace->eop) {
        // instruction mix profiling
        switch (trace->fu_type) {
        case FUType::ALU: ++perf_stats_.alu_instrs; break;
        case FUType::FPU: ++perf_stats_.fpu_instrs; break;
        case FUType::LSU: ++perf_stats_.lsu_instrs; break;
        case FUType::SFU: ++perf_stats_.sfu_instrs; break;
      #ifdef VX_CFG_EXT_TCU_ENABLE
        case FUType::TCU: ++perf_stats_.tcu_instrs; break;
      #endif
        default: assert(false);
        }
        // track committed instructions
        perf_stats_.instrs += 1;

        // instruction completed
        pending_instrs_.remove(trace);
      }

      trace->~instr_trace_t();
      trace_pool_.deallocate(trace, 1);

      granted->pop();
    }
  }

  // ----- Public-facing API (called from outer Core trampolines) -----

  bool running() const {
    // the L1's queued misses and write-throughs hold the core, as its busy does in the RTL
    if (sm_l1_->busy()) return true;
    if (scheduler_->running() || !pending_instrs_.empty()) {
      return true;
    }
    // A committed access can still wait in the translation stage, for a remote
    // ack or for its local bank commit.
    if (!dlmem_xlate_->empty() || !dlmem_wtrack_->empty() || !dlmem_release_->empty()
     || !lmem_acc_track_->empty()) {
      return true;
    }
    // cp.async work a warp left behind holds the core, as an exit waits for it.
    for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w) {
      if (!this->cpa_idle(w))
        return true;
    }
  #ifdef VX_CFG_EXT_DXA_ENABLE
    // A grid ends only once its bulk writes are performed.
    if (bg_unit_ && bg_unit_->wr_pending())
      return true;
  #endif
  #ifdef VX_CFG_VM_ENABLE
    // Parked translations hold no in-flight channel packet, so they are
    // invisible to SimPlatform::idle(); completion must wait for them.
    if (!dcache_mmu_->empty() || !icache_mmu_->empty()) {
      return true;
    }
  #endif
    return false;
  }

  bool has_pending_instrs(uint32_t wid) const {
    uint32_t count = 0;
    for (auto trace : pending_instrs_) {
      if (trace->wid == wid)
        ++count;
    }
    return count > 1; // more than 1 because the current instruction is also counted
  }

  // Drop every unissued instruction for the given warp and return the PC
  // at which execution should resume. Used by Scheduler::raise_async_trap
  // to emulate a real RISC-V trap-entry pipeline flush — without it, the
  // pre-trap instructions in the ibuffer prevent the post-trap fetch from
  // making progress (ibuf_inflight pegged at IBUF_SIZE).
  Word flush_warp_pipeline(uint32_t wid) {
    auto& ibuffer = ibuffers_.at(wid);
    Word first_pc = 0;
    bool have_first = false;
    while (!ibuffer->empty()) {
      auto trace = ibuffer->peek();
      if (!have_first) {
        first_pc = trace->PC;
        have_first = true;
      }
      pending_instrs_.remove(trace);
      trace->~instr_trace_t();
      trace_pool_.deallocate(trace, 1);
      ibuffer->pop();
    }
    ibuf_inflight_.at(wid) = 0;
    // The sequencer may cache the just-flushed trace in state_.current_uop
    // (set by seq->get() during a prior issue tick where the trace stalled
    // on scoreboard or FU lock). That cached pointer is now dangling —
    // drop it so the post-trap issue cycle re-derives state from the
    // post-mret ibuffer.
    sequencers_.at(wid)->flush();
    // If the ibuffer was empty (rare: trap fires before any post-TRACE
    // instruction made it into ibuffer), the caller's warp.PC is the
    // correct resume point. Caller handles that case.
    return have_first ? first_pc : Word(0);
  }

  // The instructions that wait for the warp's older ones do it here, where they
  // hold up their own warp only. TMC waits whatever its mask, which is a
  // register value: with none left the warp exits and its block's local memory
  // may go to the next block. A fence or release orders the earlier accesses,
  // not the other work: a stage is released while a wgmma still runs.
  bool warp_drained(const instr_trace_t* trace) const {
    const uint32_t wid = trace->wid;
    if (is_fence_or_release(trace)) {
      // The CFENCE of a release has waited for all the op waits for. The op waits
      // for the CFENCE itself only if that has writes to drain.
      bool is_op = std::get_if<AmoType>(&trace->op_type) != nullptr;
      return (is_op && fence_clean_.test(wid))
          || (lsu_pending_.at(wid) == 0 && this->mem_drained(wid));
    }
    auto wctl_p = std::get_if<WctlType>(&trace->op_type);
    if (wctl_p == nullptr)
      return true;
    switch (*wctl_p) {
    case WctlType::WSYNC:
      return !this->has_pending_instrs(wid);
    case WctlType::BAR:
      return !this->has_pending_instrs(wid) && this->mem_drained(wid);
    case WctlType::TMC:
    #ifdef VX_CFG_EXT_TCU_ENABLE
      // The tensor unit still reads the CTA's shared memory and writes the
      // warp's registers for a WGMMA that has left the pipeline.
      if (scoreboard_->acc_pending(wid)) {
        tcu_unit_->check_mates(wid);
        return false;
      }
    #endif
      return !this->has_pending_instrs(wid) && this->mem_drained(wid) && this->cpa_idle(wid);
    default:
      return true;
    }
  }

  static bool is_fence_or_release(const instr_trace_t* trace) {
    if (auto lsu_p = std::get_if<LsuType>(&trace->op_type)) {
    #ifdef VX_CFG_EXT_DXA_ENABLE
      if (*lsu_p == LsuType::PFENCE)
        return true;
    #endif
      return *lsu_p == LsuType::FENCE || *lsu_p == LsuType::CFENCE;
    }
    if (std::get_if<AmoType>(&trace->op_type))
      return std::get<IntrAmoArgs>(trace->instr_ptr->get_args()).rl;
    return false;
  }

  // A CTA fence of the warp has global writes to drain.
  bool warp_dirty(uint32_t wid) const {
    return std::static_pointer_cast<LsuUnit>(func_units_.at((int)FUType::LSU))->warp_dirty(wid);
  }

  // The warp's writes have left the LSU and its accesses are performed.
  bool mem_drained(uint32_t wid) const {
    return dlmem_xlate_->writes_drained(wid) && this->dlmem_drained(wid);
  }

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
    // tag arrives as (mpm_class << 6) | mpm_tag_idx after socket strips core_id
    switch (addr) {
    case VX_DCR_BASE_CACHE_FLUSH:
      *value = 0;
      break;
    case VX_DCR_BASE_MPM_VALUE: {
      uint32_t mpm_class   = tag >> 6;
      uint32_t mpm_tag_idx = tag & 0x3f;
      bool     is_hi       = (mpm_tag_idx >> 5) & 1;
      uint32_t idx         = mpm_tag_idx & 0x1f;
      uint32_t csr_addr    = is_hi ? (VX_CSR_MPM_BASE_H + idx) : (VX_CSR_MPM_BASE + idx);
      auto saved_class = mpm_class_;
      mpm_class_ = mpm_class;
      *value = static_cast<uint32_t>(this->csr_unit().get_csr(csr_addr, 0, 0));
      mpm_class_ = saved_class;
      break;
    }
    default:
      break;
    }
    return 0;
  }

  PerfStats& perf_stats() {
    perf_stats_.opds_stalls = 0;
    for (uint32_t iw = 0; iw < VX_CFG_ISSUE_WIDTH; ++iw) {
      perf_stats_.opds_stalls += operands_.at(iw)->total_stalls();
    }
    return perf_stats_;
  }

  int get_exitcode() const {
    return operands_.at(0)->get_exit_code();
  }

  // DTM debug-only accessors. The simx debug stack reads and writes warp PC
  // and integer registers directly; these live in Scheduler and Operands
  // respectively. Single-hart debug uses lane=0.
  Word dtm_get_pc(uint32_t wid) const {
    return scheduler_->warp(wid).PC;
  }
  void dtm_set_pc(uint32_t wid, Word pc) {
    scheduler_->warp(wid).PC = pc;
  }
  Word dtm_get_ireg(uint32_t wid, uint32_t reg) {
    return operands_.at(wid % VX_CFG_ISSUE_WIDTH)->dtm_ireg(wid, reg);
  }
  void dtm_set_ireg(uint32_t wid, uint32_t reg, Word val) {
    operands_.at(wid % VX_CFG_ISSUE_WIDTH)->dtm_ireg(wid, reg) = val;
  }

  Scheduler*    scheduler() { return scheduler_.get(); }
  Scoreboard*   scoreboard() { return scoreboard_.get(); }
  // CSR is a sub-unit of SFU; reach it through SfuUnit.
  CsrUnit&      csr_unit()  { return this->sfu_unit()->csr_unit(); }
  uint32_t      mpm_class() const { return mpm_class_; }
#ifdef VX_CFG_EXT_TCU_ENABLE
  std::shared_ptr<TcuUnit>& tcu_unit() { return tcu_unit_; }
#endif
  std::shared_ptr<SfuUnit>  sfu_unit() {
    return std::static_pointer_cast<SfuUnit>(func_units_.at((int)FUType::SFU));
  }

#ifdef VX_CFG_EXT_RTU_ENABLE
  // Only a TRACE macro head claims a ray-pool slot; every other uop holds no
  // new resource. The claim is per-warp and idempotent, so a warp that passes
  // the ready-scan but loses arbitration keeps its slot for the next cycle.
  bool rtu_trace_reserve(const instr_trace_t* uop_trace) {
    // TRACE is a WINDOW op here, not an RTU op: the P2 inversion made the RTU the
    // bus master and the window a passive slot file, so the macro lives in
    // GfxwType/IntrGfxwArgs. Upstream still had a separate RtuType.
    auto gfxw_p = std::get_if<GfxwType>(&uop_trace->op_type);
    if (gfxw_p == nullptr || *gfxw_p != GfxwType::TRACE) {
      return true;
    }
    auto args = std::get<IntrGfxwArgs>(uop_trace->instr_ptr->get_args());
    if (args.uop != 0) {
      return true;
    }
    return this->sfu_unit()->rtu_trace2_reserve_slot(uop_trace->wid);
  }
#endif

  const std::shared_ptr<LocalMem>& local_mem() const { return local_mem_; }
  const std::shared_ptr<MemCoalescer>& mem_coalescer(uint32_t idx) const { return mem_coalescers_.at(idx); }
  const std::shared_ptr<LocalMemSwitch>& lmem_switch(uint32_t idx) const { return lmem_switch_.at(idx); }

  bool dlmem_drained(uint32_t wid) const { return dlmem_wtrack_->drained(wid) && lmem_acc_track_->drained(wid); }
  // The SM's stores into other SMs that a warp sent are performed. While it
  // waits, the release unit is asked every cycle.
  bool dlmem_stores_done(uint32_t wid) {
    if (dlmem_release_->warp_clean(wid))
      return true;
    dlmem_release_->ExitIn.send(wid, 0);
    return false;
  }
  const std::shared_ptr<DlmemRelease>& dlmem_release() const { return dlmem_release_; }
  SimChannel<uint32_t>& dlmem_sent_in() { return dlmem_wtrack_->DecIn; }
  SimChannel<uint32_t>& dlmem_done_in() { return dlmem_wtrack_->DoneIn; }
  bool cpa_idle(uint32_t wid) const {
    for (auto& cpa : cpa_units_) {
      if (!cpa->idle(wid))
        return false;
    }
#ifdef VX_CFG_EXT_DXA_ENABLE
    // Nor with a bulk_group operation still reading its source in the block.
    if (bg_unit_ && bg_unit_->rd_pending(wid))
      return false;
#endif
    return true;
  }

#ifdef VX_CFG_VM_ENABLE
  // Device satp (from the DCR, via Cluster::set_mmu_satp) fans out to both
  // per-core MMUs (dcache + icache). They each maintain an independent TLB
  // but share the same PT base.
  void set_satp(uint64_t satp) {
    dcache_mmu_->set_satp(satp);
    icache_mmu_->set_satp(satp);
  }

  // Combined icache + dcache MMU counters (one bank per core).
  Core::MmuPerfStats mmu_perf_stats() const {
    Core::MmuPerfStats stats;
    stats.tlb_reads     = dcache_mmu_->tlb_reads()     + icache_mmu_->tlb_reads();
    stats.tlb_hits      = dcache_mmu_->tlb_hits()      + icache_mmu_->tlb_hits();
    stats.tlb_misses    = dcache_mmu_->tlb_misses()    + icache_mmu_->tlb_misses();
    stats.tlb_evictions = dcache_mmu_->tlb_evictions() + icache_mmu_->tlb_evictions();
    return stats;
  }

  SimChannel<TlbReq>& tlb_miss_out(uint32_t which) {
    return (which == 0) ? dcache_mmu_->TlbMissOut : icache_mmu_->TlbMissOut;
  }

  SimChannel<TlbRsp>& tlb_fill_in(uint32_t which) {
    return (which == 0) ? dcache_mmu_->TlbFillIn : icache_mmu_->TlbFillIn;
  }

#endif

  TracePool& trace_pool() { return trace_pool_; }

  Operands& operands(uint32_t iw) { return *operands_.at(iw); }

private:
  Core* simobject_;

#ifdef VX_CFG_EXT_TCU_ENABLE
  TcuUnit::Ptr tcu_unit_;
#endif

  PoolAllocator<Instr, 64> instr_pool_;
  Decoder::Ptr decoder_;
  std::vector<Sequencer::Ptr> sequencers_;
  uint32_t    mpm_class_;
  Scheduler::Ptr scheduler_;

  std::vector<TFifo<instr_trace_t*>::Ptr> ibuffers_;
  Scoreboard::Ptr scoreboard_;
  std::vector<Operands::Ptr> operands_;
  std::vector<Dispatcher::Ptr> dispatchers_;
  std::vector<std::shared_ptr<FuncUnitBase>> func_units_;
  LocalMem::Ptr local_mem_;
  std::vector<LocalMemSwitch::Ptr> lmem_switch_;
  std::vector<MemCoalescer::Ptr> mem_coalescers_;

  TFifo<instr_trace_t*> fetch_latch_;
  TFifo<instr_trace_t*> decode_latch_;

  HashTable<instr_trace_t*> pending_icache_;
  std::list<instr_trace_t*, PoolAllocator<instr_trace_t*, 64>> pending_instrs_;
  std::array<uint32_t, VX_CFG_NUM_WARPS> lsu_pending_{};  // issued LSU instructions not committed
  std::bitset<VX_CFG_NUM_WARPS> fence_clean_;  // the last issued one was a CFENCE with nothing to drain

  uint64_t pending_ifetches_;

  mutable PerfStats perf_stats_;

  // [iw][fu] commit staging: FU outputs land here one registered stage
  // before retirement; commit() grants among them fixed-priority.
  std::vector<std::vector<std::unique_ptr<SimChannel<instr_trace_t*>>>> commit_queues_;

  std::vector<Arbiter> ibuffer_arbs_;

  std::vector<std::vector<uint32_t>> fu_credits_; // [iw][fu] in-flight dispatch credits
  std::vector<BitVector<>> fu_goingfull_; // [iw] units at their credit limit, first register
  std::vector<BitVector<>> fu_full_;      // [iw] the same as the issue decision sees it
  std::vector<bool> fu_held_;             // [iw] a uop sequence holds the slice
  std::vector<SimChannel<instr_trace_t*>*> commit_held_; // [iw] the granted result waits for its register-file bank

  std::vector<uint32_t> ibuf_inflight_;

  TracePool trace_pool_;

#ifdef VX_CFG_EXT_C_ENABLE
  // Per-core RVC fetch SimObject (per-warp halfword buffer + refetch
  // queue + pick/commit_request helpers). See decompressor.h.
  Decompressor::Ptr decompressor_;
#endif
#ifdef VX_CFG_VM_ENABLE
  Mmu::Ptr dcache_mmu_;
  Mmu::Ptr icache_mmu_;
#endif
  SmSram::Ptr sm_sram_;
  std::unique_ptr<SimChannel<SmSramCfg>> smem_cfg_out_;
  SmL1::Ptr sm_l1_;
  std::unique_ptr<SimChannel<SmSramCfg>> smem_l1_cfg_out_;

  uint32_t smem_bytes_ = VX_CFG_SMEM_PER_SM_MAX;
  bool smem_cfg_dirty_ = true;

public:
  // A launch's carve-out (VX_DCR_KMU_SMEM_CONFIG), latched as VX_dcr_data
  // does. A DCR write is a host call that a reset follows, and a reset drops
  // undelivered packets, so the array is sent the latch from the core's tick.
  void smem_config(uint32_t smem_bytes) {
    smem_bytes_ = smem_bytes;
    smem_cfg_dirty_ = true;
  }

  void smem_cfg_send() {
    if (smem_cfg_dirty_) {
      smem_cfg_out_->send(SmSram::cfg_of(smem_bytes_), 1);
      smem_l1_cfg_out_->send(SmSram::cfg_of(smem_bytes_), 1);
      smem_cfg_dirty_ = false;
    }
  }

  const SmL1::Ptr& sm_l1() const {
    return sm_l1_;
  }

private:
  // What each client of the array and of the L1 asks for.
  void count_traffic(const std::string& name) {
    for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
      traffic::tap(sm_sram_->LsuReqIn.at(b), "sm_mem", "lsu", name);
      traffic::tap(sm_l1_->LsuReqIn.at(b), "l1", "lsu", name);
      traffic::tap(sm_sram_->CpaReqIn.at(b), "sm_mem", "cp_async", name);
    }
    {
      uint32_t unit = TrafficStats::open("sm_mem", "l1", name);
      sm_sram_->GlReqIn.tx_callback([unit](const SmSramReq& req, uint64_t cycle) {
        uint32_t bytes = 0;
        for (uint32_t i = 0; i < req.lanes.size(); ++i) {
          if (req.mask.test(i)) {
            bytes += __builtin_popcountll(req.lanes.at(i).byteen);
          }
        }
        TrafficStats::add_bytes(unit, cycle, (req.op == SmSramOp::WRITE) ? TrafficClass::Write : TrafficClass::Read, bytes);
      });
    }
    static const char* const readers[] = {"tensor", "tma", "sm2sm"};
    for (uint32_t c = 0; c < sm_sram_->RowRdIn.size(); ++c) {
      uint32_t unit = TrafficStats::open("sm_mem", readers[c], name);
      sm_sram_->RowRdIn.at(c).tx_callback([unit](const SmSramRowRd&, uint64_t cycle) {
        TrafficStats::add_bytes(unit, cycle, TrafficClass::Read, VX_CFG_SM_DATAPATH_BYTES);
      });
    }
    static const char* const writers[] = {"l1_fill", "tma", "sm2sm"};
    for (uint32_t c = 0; c < sm_sram_->WrIn.size(); ++c) {
      uint32_t unit = TrafficStats::open("sm_mem", writers[c], name);
      sm_sram_->WrIn.at(c).tx_callback([unit](const SmSramFill& fill, uint64_t cycle) {
        uint32_t bytes = 0;
        for (auto e : fill.byteen) {
          bytes += (e != 0);
        }
        TrafficStats::add_bytes(unit, cycle, TrafficClass::Write, bytes);
      });
    }
    for (uint32_t c = 0; c < sm_sram_->AmoIn.size(); ++c) {
      uint32_t unit = TrafficStats::open("sm_mem", (c == 0) ? "tma" : "sm2sm", name);
      sm_sram_->AmoIn.at(c).tx_callback([unit](const MemReq& req, uint64_t cycle) {
        TrafficStats::add_bytes(unit, cycle, TrafficClass::Atomic, __builtin_popcountll(req.byteen));
      });
    }
  }

  DlmemXlate::Ptr dlmem_xlate_;
  DlmemWTrack::Ptr dlmem_wtrack_;
  DlmemRelease::Ptr dlmem_release_;
  DlmemWTrack::Ptr lmem_acc_track_;
  // The scheduler's active warps as of the last cycle.
  WarpMask active_warps_;
  MbarWaiterTable::Ptr mbar_waiters_;
  std::vector<CpaUnit::Ptr> cpa_units_;
#ifdef VX_CFG_EXT_DXA_ENABLE
  DxaCompl::Ptr dxa_compl_;
  BgUnit::Ptr bg_unit_;

public:
  const DxaCompl::Ptr& dxa_compl() const { return dxa_compl_; }
#endif
};

///////////////////////////////////////////////////////////////////////////////

Core::Core(const SimContext& ctx,
           const char* name,
           uint32_t core_id,
           Socket* socket
           )
  : SimObject(ctx, name)
  , icache_req_out(1, this)
  , icache_rsp_in(1, this)
  , dcache_req_out(1, this)
  , dcache_rsp_in(1, this)
  , gbar_arrive_out(this)
  , gbar_resume_in(this)
  , warp_spawn_out(this)
#ifdef VX_CFG_EXT_RASTER_ENABLE
  , fwd_arm_in(this)
  , fwd_done_out(this)
#endif
  , core_id_(core_id)
  , socket_(socket)
  , impl_(new Impl(ctx, this))
{
  HIER_ROW("HIER VX_core %d in VX_socket %d: %d warps, %d threads\n", core_id, core_id / VX_CFG_SOCKET_SIZE,
           VX_CFG_NUM_WARPS, VX_CFG_NUM_THREADS);
  gbar_resume_in.bind(this, &Core::on_gbar_resume);
#ifdef VX_CFG_EXT_RASTER_ENABLE
  fwd_arm_in.bind(this, &Core::on_fwd_arm);
#endif
}

Core::~Core() {
  delete impl_;
}

void Core::on_reset() {
  impl_->reset();
}

void Core::on_tick() {
  impl_->tick();
}

ProcessorImpl* Core::processor() const {
  return socket_->cluster()->processor();
}

bool Core::running() const {
  return impl_->running();
}

bool Core::has_pending_instrs(uint32_t wid) const {
  return impl_->has_pending_instrs(wid);
}

bool Core::mem_drained(uint32_t wid) const {
  return impl_->mem_drained(wid);
}

void Core::resume(uint32_t wid) {
  impl_->scheduler()->resume(wid);
}

void Core::barrier_arrive(uint32_t bar_id, uint32_t count, uint32_t wid, bool is_sync_bar) {
  impl_->scheduler()->barrier_unit().arrive(bar_id, count, wid, is_sync_bar);
}

bool Core::barrier_wait(uint32_t bar_id, uint32_t phase, uint32_t wid) {
  return impl_->scheduler()->barrier_unit().wait(bar_id, phase, wid);
}

void Core::global_barrier_resume(uint32_t bar_id) {
  impl_->scheduler()->barrier_unit().global_resume(bar_id);
}

void Core::on_gbar_resume(const GbarResume& msg) {
  if (msg.kind == GBAR_KIND_CBAR) {
    impl_->scheduler()->barrier_unit().cluster_release(msg.gang_id, msg.epoch);
    return;
  }
  this->global_barrier_resume(msg.bar_id);
}

#ifdef VX_CFG_EXT_RASTER_ENABLE
void Core::on_fwd_arm(const FwdArm& msg) {
  impl_->scheduler()->fwd_arm(msg.frag_entry, msg.frag_param);
}
#endif

void Core::barrier_event_attach(uint32_t bar_id, uint32_t count) {
  impl_->scheduler()->barrier_unit().event_attach(bar_id, count);
}

void Core::barrier_event_release(uint32_t bar_id) {
  impl_->scheduler()->barrier_unit().event_release(bar_id);
}

bool Core::wspawn(uint32_t num_warps, Word nextPC) {
  return impl_->scheduler()->wspawn(num_warps, nextPC);
}

bool Core::setTmask(uint32_t wid, const ThreadMask& tmask) {
  return impl_->scheduler()->setTmask(wid, tmask);
}

int Core::dcr_write(uint32_t addr, uint32_t value) {
  // the core latches a launch's carve-out into its array
  if (addr == VX_DCR_KMU_SMEM_CONFIG) impl_->smem_config(value);
  // The KMU's launch DCRs also reach every core, for its identity CSRs.
  impl_->csr_unit().dcr_write(addr, value);
  return 0;
  __unused(addr);
  __unused(value);
  // KMU DCRs are handled at ProcessorImpl level and never reach here.
  return 0;
}

int Core::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}

Core::PerfStats& Core::perf_stats() {
  return impl_->perf_stats();
}

const Core::PerfStats& Core::perf_stats() const {
  return impl_->perf_stats();
}

int Core::get_exitcode() const {
  return impl_->get_exitcode();
}

Scheduler& Core::scheduler() { return *impl_->scheduler(); }
Scoreboard& Core::scoreboard() { return *impl_->scoreboard(); }
Operands& Core::operands(uint32_t iw) { return impl_->operands(iw); }
CsrUnit& Core::csr_unit() { return impl_->csr_unit(); }
uint32_t Core::mpm_class() const { return impl_->mpm_class(); }

Word Core::dtm_get_pc(uint32_t wid) const         { return impl_->dtm_get_pc(wid); }
void Core::dtm_set_pc(uint32_t wid, Word pc)      { impl_->dtm_set_pc(wid, pc); }
Word Core::dtm_get_ireg(uint32_t wid, uint32_t reg)            { return impl_->dtm_get_ireg(wid, reg); }
void Core::dtm_set_ireg(uint32_t wid, uint32_t reg, Word val)  { impl_->dtm_set_ireg(wid, reg, val); }

#ifdef VX_CFG_EXT_TCU_ENABLE
std::shared_ptr<TcuUnit>& Core::tcu_unit() {
  return impl_->tcu_unit();
}
#endif

std::shared_ptr<SfuUnit> Core::sfu_unit() {
  return impl_->sfu_unit();
}

const std::shared_ptr<LocalMem>& Core::local_mem() const {
  return impl_->local_mem();
}

const std::shared_ptr<MemCoalescer>& Core::mem_coalescer(uint32_t idx) const {
  return impl_->mem_coalescer(idx);
}

const std::shared_ptr<LocalMemSwitch>& Core::lmem_switch(uint32_t idx) const {
  return impl_->lmem_switch(idx);
}

bool Core::dlmem_stores_done(uint32_t wid) {
  return impl_->dlmem_stores_done(wid);
}

const std::shared_ptr<DlmemRelease>& Core::dlmem_release() const {
  return impl_->dlmem_release();
}

SimChannel<uint32_t>& Core::dlmem_sent_in() {
  return impl_->dlmem_sent_in();
}

SimChannel<uint32_t>& Core::dlmem_done_in() {
  return impl_->dlmem_done_in();
}

bool Core::cpa_idle(uint32_t wid) const {
  return impl_->cpa_idle(wid);
}

#ifdef VX_CFG_VM_ENABLE
Core::MmuPerfStats Core::mmu_perf_stats() const {
  return impl_->mmu_perf_stats();
}

SimChannel<TlbReq>& Core::tlb_miss_out(uint32_t which) {
  return impl_->tlb_miss_out(which);
}

SimChannel<TlbRsp>& Core::tlb_fill_in(uint32_t which) {
  return impl_->tlb_fill_in(which);
}

#endif

TracePool& Core::trace_pool() {
  return impl_->trace_pool();
}

Word Core::flush_warp_pipeline(uint32_t wid) {
  return impl_->flush_warp_pipeline(wid);
}

#ifdef VX_CFG_VM_ENABLE
void Core::set_satp(uint64_t satp) { impl_->set_satp(satp); }
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
const std::shared_ptr<DxaCompl>& Core::dxa_compl() const {
  return impl_->dxa_compl();
}
#endif

const SmL1::PerfStats& Core::l1_perf_stats() const {
  return impl_->sm_l1()->perf_stats();
}

void Core::l1_flush_begin() {
  impl_->sm_l1()->flush_begin();
}

bool Core::l1_flush_done() const {
  return impl_->sm_l1()->flush_done();
}
