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

#include "socket.h"
#include "cache_cluster.h"
#include "core.h"
#include "cluster.h"
#include "constants.h"
#include "exec_domains.h"
#include "types.h"
#include "hier_table.h"
#ifdef VX_CFG_EXT_DXA_ENABLE
#include "dxa_core.h"
#include "dxa_compl.h"
#include "local_mem.h"
#include "sfu_unit.h"
#include "scheduler.h"
#include "cta_dispatcher.h"
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
#include "tex_core.h"
#include "tex_unit.h"
#include "sfu_unit.h"
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
#include "rtu_core.h"
#include "rtu_unit.h"
#include "sfu_unit.h"
#endif
#include "local_mem.h"
#include "local_mem_switch.h"
#include "dlmem/dlmem_egress.h"
#include "dlmem/dlmem_ingress.h"
#include "sm_port.h"
#include "sm2sm_port.h"
#include "traffic_taps.h"

using namespace vortex;

class Socket::Impl {
public:
  Impl(Socket* simobject)
    : simobject_(simobject)
    , cores_(VX_CFG_SOCKET_SIZE)
    , domain_(DomainLevel::Socket)
  {
    // Outside H100 builds the socket is one execution domain: its cores, L1
    // cache clusters, and socket-resident engines interact with same-cycle
    // visibility; everything below the socket's memory interface slices is
    // uncore (domain 0). In H100 builds the whole GPC is the domain.
    auto domain_scope = domain_.enter();

    auto cores_per_socket = cores_.size();

    const std::string& name = simobject->name();
    char sname[100];

    snprintf(sname, 100, "%s-icache", name.c_str());
    icaches_ = CacheCluster::Create(sname, cores_per_socket, VX_CFG_NUM_ICACHES, Cache::Config{
      !VX_CFG_ICACHE_ENABLED,
      log2ceil(VX_CFG_ICACHE_SIZE),  // C
      log2ceil(VX_CFG_L1_LINE_SIZE), // L
      log2ceil(VX_CFG_L1_LINE_SIZE), // S (no sectoring)
      log2ceil(sizeof(uint32_t)), // W
      log2ceil(VX_CFG_ICACHE_NUM_WAYS),// A
      log2ceil(1),            // B
      VX_CFG_XLEN,                   // address bits
      1,                      // number of inputs
      VX_CFG_ICACHE_MEM_PORTS,       // memory ports
      false,                  // write-back
      false,                  // dirty bytes
      false,                  // write response
      VX_CFG_ICACHE_MSHR_SIZE,       // mshr size
      VX_CFG_ICACHE_LATENCY,         // pipeline latency (capacity-scaled, matches hardware)
      VX_CFG_ICACHE_REPL_POLICY,     // replacement policy
      false,                  // is_llc (icache never carries AMO state)
    });

#ifdef VX_CFG_EXT_TEX_ENABLE
    // ── Socket-resident TEX engine + tcache ─────────────────────────────
    snprintf(sname, 100, "%s-tex-core", name.c_str());
    tex_core_ = TexCore::Create(sname, simobject_);

    snprintf(sname, 100, "%s-tcache", name.c_str());
    constexpr uint32_t kTcacheLineSize = VX_CFG_MEM_BLOCK_SIZE; // = TCACHE_LINE_SIZE = VX_CFG_L1_LINE_SIZE
    constexpr uint32_t kTcacheWordSize = 4;              // = TCACHE_WORD_SIZE
    constexpr uint32_t kTcacheNumReqs  = VX_CFG_TCACHE_NUM_BANKS;
    constexpr uint32_t kTcacheMemPorts = 1;              // = TCACHE_MEM_PORTS
    auto tcache = Cache::Create(sname, Cache::Config{
      false,                       // bypass
      log2ceil(VX_CFG_TCACHE_SIZE),       // C
      log2ceil(kTcacheLineSize),   // L
      log2ceil(kTcacheLineSize),   // S (no sectoring)
      log2ceil(kTcacheWordSize),   // W
      log2ceil(VX_CFG_TCACHE_NUM_WAYS),   // A
      log2ceil(VX_CFG_TCACHE_NUM_BANKS),  // B
      VX_CFG_XLEN,                        // address bits
      kTcacheNumReqs,              // request size
      kTcacheMemPorts,             // memory ports
      false,                       // write-back (read-only cache)
      false,                       // dirty bytes
      false,                       // write response
      VX_CFG_TCACHE_MSHR_SIZE,            // mshr size
      2,                           // pipeline latency
      uint8_t(VX_CFG_L2_REPL_POLICY),     // replacement policy (use L2 policy as default)
      false,                       // is_llc (TCACHE is auxiliary, not LLC)
    });
    tcache_ = tcache;

    // tex_core ↔ tcache (per-port).
    for (uint32_t i = 0; i < kTcacheNumReqs; ++i) {
      tex_core_->tcache_req_out.at(i).bind(&tcache->core_req_in.at(i));
      tcache->core_rsp_out.at(i).bind(&tex_core_->tcache_rsp_in.at(i));
    }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
    // ── Socket-resident RTU engine + rtcache ────────────────────────────
    snprintf(sname, 100, "%s-rtu-core", name.c_str());
    rtu_core_ = RtuCore::Create(sname, simobject_);

    snprintf(sname, 100, "%s-rtcache", name.c_str());
    constexpr uint32_t kRtcacheLineSize = VX_CFG_MEM_BLOCK_SIZE;
    constexpr uint32_t kRtcacheWordSize = 4;
    // num_inputs = NUM_RTU_BLOCKS so each RtuCore memory port gets its own
    // cache input lane; the cache's internal crossbar funnels them onto
    // VX_CFG_RTCACHE_NUM_BANKS banks.
    constexpr uint32_t kRtcacheNumInputs = VX_CFG_NUM_RTU_BLOCKS;
    constexpr uint32_t kRtcacheMemPorts  = 1;
    auto rtcache = Cache::Create(sname, Cache::Config{
      false,                              // bypass
      log2ceil(VX_CFG_RTCACHE_SIZE),      // C
      log2ceil(kRtcacheLineSize),         // L
      log2ceil(kRtcacheLineSize),         // S (no sectoring)
      log2ceil(kRtcacheWordSize),         // W
      log2ceil(VX_CFG_RTCACHE_NUM_WAYS),  // A
      log2ceil(VX_CFG_RTCACHE_NUM_BANKS), // B
      VX_CFG_XLEN,                        // address bits
      kRtcacheNumInputs,                  // num_inputs (1 per RTU port)
      kRtcacheMemPorts,                   // memory ports
      false,                              // write-back (read-only)
      false,                              // dirty bytes
      false,                              // write response
      VX_CFG_RTCACHE_MSHR_SIZE,           // mshr size
      2,                                  // pipeline latency
      uint8_t(VX_CFG_L2_REPL_POLICY),     // replacement policy
      false,                              // is_llc
    });
    rtcache_ = rtcache;

    // RtuCore ↔ rtcache (per memory port).
    uint32_t kRtuMemPorts = rtu_core_->dcache_req_out.size();
    for (uint32_t i = 0; i < kRtuMemPorts; ++i) {
      rtu_core_->dcache_req_out.at(i).bind(&rtcache->core_req_in.at(i));
      rtcache->core_rsp_out.at(i).bind(&rtu_core_->dcache_rsp_in.at(i));
    }
#endif

    // Each SM's port to the network between the SMs. A packet's producer ticks
    // before the object that takes it, so a place in a two-entry buffer shows the
    // cycle after; the ingress and the TMA engine, whose registers are refilled in
    // the cycle they empty, tick on the other side. All tick before the cores, so
    // a slot their buffers free in a load/store switch or a local memory shows the
    // cycle after.
    snprintf(sname, 100, "%s-sm2sm", name.c_str());
    sm2sm_ = Sm2SmTpc::Create(sname, sm2sm_ref::built());
    {
      uint32_t ncc = NUM_SOCKETS * cores_per_socket;
      for (uint32_t i = 0; i < cores_per_socket; ++i) {
        uint32_t core_id = simobject_->id() * cores_per_socket + i;
        DlmemEgress::Config cfg;
        cfg.core_id       = core_id % ncc;
        cfg.ncc           = ncc;
        cfg.lmem_log      = VX_CFG_LMEM_LOG_SIZE;
        cfg.dlmem_base    = VX_MEM_DLMEM_BASE_ADDR;
        cfg.num_blocks    = VX_CFG_NUM_LSU_BLOCKS;
        cfg.num_lanes     = VX_CFG_NUM_LSU_LANES;
        cfg.pending_size  = VX_CFG_DLMEM_PENDING_SIZE;
        cfg.lrsc_assert   = true;
        snprintf(sname, 100, "%s-dlmem_egress%d", name.c_str(), i);
        dlmem_egress_.push_back(DlmemEgress::Create(sname, cfg));
      }
      const auto net = sm2sm_ref::built();
      for (uint32_t i = 0; i < cores_per_socket; ++i) {
        snprintf(sname, 100, "%s-sm2sm_rx%d", name.c_str(), i);
        auto rx = LinkRx<Sm2SmPkt>::Create(sname, net.to_sm());
        DlmemIngress::Config cfg;
        cfg.num_slots = DLMEM_INGRESS_SLOTS;
        cfg.num_sms   = NUM_SOCKETS * cores_per_socket;
        cfg.lmem_base = VX_MEM_LMEM_BASE_ADDR;
        snprintf(sname, 100, "%s-dlmem_ingress%d", name.c_str(), i);
        auto ingress = DlmemIngress::Create(sname, cfg);
        snprintf(sname, 100, "%s-sm2sm_recv%d", name.c_str(), i);
        auto recv = Sm2SmRecv::Create(sname, net.to_sm());
        snprintf(sname, 100, "%s-sm2sm_send%d", name.c_str(), i);
        auto send = Sm2SmSend::Create(sname);
        snprintf(sname, 100, "%s-sm2sm_tx%d", name.c_str(), i);
        auto tx = LinkTx<Sm2SmPkt>::Create(sname, net.to_net());

        dlmem_egress_.at(i)->NetReqOut.bind(&send->ReqIn.at(Sm2SmSend::CORE));
        ingress->NetRspOut.bind(&send->RspIn);
        recv->ReqOut.bind(&ingress->NetReqIn);
        recv->RspOut.bind(&dlmem_egress_.at(i)->NetRspIn);
        send->join(*tx);
        for (uint32_t c = 0; c < sm2sm_ref::CLASSES; ++c) {
          rx->Out.at(c).bind(&recv->In.at(c));
        }
        sm2sm_->Dn.join(*tx, *rx, i);

        dlmem_ingress_.push_back(ingress);
        sm2sm_send_.push_back(send);
      }
    }

#ifdef VX_CFG_EXT_DXA_ENABLE
    // ── Socket-resident DXA engine ──────────────────────────────────────
    snprintf(sname, 100, "%s-dxa-core", name.c_str());
    dxa_core_ = DxaCore::Create(sname, simobject_);
    for (uint32_t i = 0; i < cores_per_socket; ++i)
      dxa_core_->row_out.at(i).bind(&sm2sm_send_.at(i)->ReqIn.at(Sm2SmSend::ENGINE));
#endif

  #ifndef VX_CFG_NOC_XBAR_ENABLE
    // Registered socket memory interface: each direction of every socket mem
    // port crosses the execution-domain boundary through a RegSlice owned by
    // its producing domain (requests socket-side, responses uncore-side), so
    // the crossing is never combinational regardless of the arbiter chain
    // behind it.
    auto bind_mem_port = [&](uint32_t port,
                             SimChannel<MemReq>& req_src,
                             SimChannel<MemRsp>& rsp_dst) {
      char bname[100];
      snprintf(bname, 100, "%s-breq%d", name.c_str(), port);
      auto breq = MemReqSlice::Create(bname, 1);
      snprintf(bname, 100, "%s-brsp%d", name.c_str(), port);
      MemRspSlice::Ptr brsp;
      {
        auto outer_scope = domain_.enter_outer();
        brsp = MemRspSlice::Create(bname, 1);
      }
      req_src.bind(&breq->In);
      breq->Out.bind(&simobject_->mem_req_out.at(port));
      simobject_->mem_rsp_in.at(port).bind(&brsp->In);
      brsp->Out.bind(&rsp_dst);
    };
  #endif

    // Without the crossbars, one port per SM (VX_sm_port) for its L1's and its
    // TMA engine's line requests; with them, each SM's port is in its CPC.
    // Instruction fetch and the texture caches are not L1TEX traffic: they join
    // SM 0's memory port.
    static_assert(VX_CFG_ICACHE_MEM_PORTS == 1, "the H100 SM path has one instruction-cache memory port");
    static_assert(VX_CFG_L1_MEM_PORTS == VX_CFG_SOCKET_SIZE, "the H100 SM path has one memory port per SM");
  #ifndef VX_CFG_NOC_XBAR_ENABLE
    {
      SmPort::Config pcfg;
      pcfg.num_srcs      = 1 + VX_CFG_EXT_DXA_ENABLED;
      pcfg.line_bytes    = VX_CFG_DCACHE_LINE_SIZE;
      for (uint32_t i = 0; i < cores_per_socket; ++i) {
        snprintf(sname, 100, "%s-smport%d", name.c_str(), i);
        sm_ports_.push_back(SmPort::Create(sname, pcfg));
      }
    }
  #ifdef VX_CFG_EXT_DXA_ENABLE
    // Each SM's copy engine has its own way to its SM's port.
    for (uint32_t i = 0; i < cores_per_socket; ++i) {
      dxa_core_->gmem_req_out.at(i).bind(&sm_ports_.at(i)->SrcReqIn.at(SmPort::SRC_TMA));
      sm_ports_.at(i)->SrcRspOut.at(SmPort::SRC_TMA).bind(&dxa_core_->gmem_rsp_in.at(i));
      sm_ports_.at(i)->TmaAccOut.bind(&dxa_core_->gmem_acc_in.at(i));
    }
  #endif
  #endif
  #ifdef VX_CFG_NOC_XBAR_ENABLE
    {
      constexpr uint32_t kArbIns = 1 + VX_CFG_EXT_TEX_ENABLED + VX_CFG_EXT_RTU_ENABLED;
      snprintf(sname, 100, "%s-mem_arb0", name.c_str());
      shared_arb_ = MemArbiter::Create(sname, ArbiterType::Priority, kArbIns, 1);
      icaches_->mem_req_out.at(0).bind(&shared_arb_->ReqIn.at(0));
      shared_arb_->RspOut.at(0).bind(&icaches_->mem_rsp_in.at(0));
    #ifdef VX_CFG_EXT_TEX_ENABLE
      tcache_->mem_req_out.at(0).bind(&shared_arb_->ReqIn.at(1));
      shared_arb_->RspOut.at(1).bind(&tcache_->mem_rsp_in.at(0));
    #endif
    #ifdef VX_CFG_EXT_RTU_ENABLE
      rtcache_->mem_req_out.at(0).bind(&shared_arb_->ReqIn.at(1 + VX_CFG_EXT_TEX_ENABLED));
      shared_arb_->RspOut.at(1 + VX_CFG_EXT_TEX_ENABLED).bind(&rtcache_->mem_rsp_in.at(0));
    #endif
    }
  #else
    {
      constexpr uint32_t kArbIns = 2 + VX_CFG_EXT_TEX_ENABLED + VX_CFG_EXT_RTU_ENABLED;
      snprintf(sname, 100, "%s-mem_arb0", name.c_str());
      auto sock_arb = MemArbiter::Create(sname, ArbiterType::Priority, kArbIns, 1);
      icaches_->mem_req_out.at(0).bind(&sock_arb->ReqIn.at(0));
      sock_arb->RspOut.at(0).bind(&icaches_->mem_rsp_in.at(0));
      sm_ports_.at(0)->MemReqOut.bind(&sock_arb->ReqIn.at(1));
      sock_arb->RspOut.at(1).bind(&sm_ports_.at(0)->MemRspIn);
    #ifdef VX_CFG_EXT_TEX_ENABLE
      tcache_->mem_req_out.at(0).bind(&sock_arb->ReqIn.at(2));
      sock_arb->RspOut.at(2).bind(&tcache_->mem_rsp_in.at(0));
    #endif
    #ifdef VX_CFG_EXT_RTU_ENABLE
      rtcache_->mem_req_out.at(0).bind(&sock_arb->ReqIn.at(2 + VX_CFG_EXT_TEX_ENABLED));
      sock_arb->RspOut.at(2 + VX_CFG_EXT_TEX_ENABLED).bind(&rtcache_->mem_rsp_in.at(0));
    #endif
      bind_mem_port(0, sock_arb->ReqOut.at(0), sock_arb->RspIn.at(0));
      for (uint32_t i = 1; i < cores_per_socket; ++i) {
        bind_mem_port(i, sm_ports_.at(i)->MemReqOut, sm_ports_.at(i)->MemRspIn);
      }
    }
  #endif

    // create cores
    for (uint32_t i = 0; i < cores_per_socket; ++i) {
      uint32_t core_id = simobject_->id() * cores_per_socket + i;
      snprintf(sname, 100, "%s-core%d", name.c_str(), i);
      cores_.at(i) = Core::Create(sname, core_id, simobject_);
    }

    // connect cores to caches
    for (uint32_t i = 0; i < cores_per_socket; ++i) {
        cores_.at(i)->icache_req_out.at(0).bind(&icaches_->core_req_in.at(i).at(0));
        icaches_->core_rsp_out.at(i).at(0).bind(&cores_.at(i)->icache_rsp_in.at(0));

      for (uint32_t j = 0; j < VX_CFG_DCACHE_NUM_REQS; ++j) {
        // The SM's L1 is in the core: its one bus goes straight to the SM's port.
        if (j != 0)
          continue;
      #ifndef VX_CFG_NOC_XBAR_ENABLE
        cores_.at(i)->dcache_req_out.at(0).bind(&sm_ports_.at(i)->SrcReqIn.at(SmPort::SRC_L1));
        sm_ports_.at(i)->SrcRspOut.at(SmPort::SRC_L1).bind(&cores_.at(i)->dcache_rsp_in.at(0));
      #endif
      }
    }

  #ifdef VX_CFG_NOC_XBAR_ENABLE
    l2_sources_.resize(cores_per_socket);
    for (uint32_t i = 0; i < cores_per_socket; ++i) {
      auto& l2 = l2_sources_.at(i);
      l2.srcs.push_back({&cores_.at(i)->dcache_req_out.at(0), &cores_.at(i)->dcache_rsp_in.at(0)});
    #ifdef VX_CFG_EXT_DXA_ENABLE
      l2.tma_src = uint32_t(l2.srcs.size());
      l2.tma_acc = &dxa_core_->gmem_acc_in.at(i);
      l2.srcs.push_back({&dxa_core_->gmem_req_out.at(i), &dxa_core_->gmem_rsp_in.at(i)});
    #endif
      if (i == 0)
        l2.srcs.push_back({&shared_arb_->ReqOut.at(0), &shared_arb_->RspIn.at(0)});
    }
  #endif
    if (TrafficStats::on()) {
      this->count_traffic(name);
    }

    // Each core's endpoints: the egress takes the load/store switches' remote
    // legs and reports completions to the core's access tracker, the ingress
    // drives its local-memory port.
    for (uint32_t i = 0; i < cores_per_socket; ++i) {
      auto& core = cores_.at(i);
      auto& egress = dlmem_egress_.at(i);
      auto& ingress = dlmem_ingress_.at(i);
      for (uint32_t b = 0; b < VX_CFG_NUM_LSU_BLOCKS; ++b) {
        core->lmem_switch(b)->ReqOutRemote.bind(&egress->ReqIn.at(b));
        egress->RspOut.at(b).bind(&core->lmem_switch(b)->RspInRemote);
      }
      egress->SentOut.bind(&core->dlmem_sent_in());
      egress->CountOut.bind(&core->dlmem_release()->SentIn);
      egress->AckOut.bind(&core->dlmem_release()->AckIn);
      egress->set_phase_query([rel = core->dlmem_release().get()]() { return rel->phase(); });
      egress->DoneOut.bind(&core->dlmem_done_in());
      ingress->LmemReqOut.bind(&core->local_mem()->Inputs.at(Core::LMEM_INGRESS_PORT));
      core->local_mem()->Outputs.at(Core::LMEM_INGRESS_PORT).bind(&ingress->LmemRspIn);
    }

#ifdef VX_CFG_EXT_TEX_ENABLE
    // Socket-level TexBus arbiter: one input per core's SfuUnit → 1 TEX core.
    snprintf(sname, 100, "%s-tex-bus", name.c_str());
    auto tex_bus = TexBusArbiter::Create(sname, ArbiterType::RoundRobin,
                                         cores_per_socket, 1);
    tex_bus_arb_ = tex_bus;
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      auto sfu = cores_.at(c)->sfu_unit();
      sfu->tex_req_out.bind(&tex_bus->ReqIn.at(c));
      tex_bus->RspOut.at(c).bind(&sfu->tex_rsp_in);
    }
    tex_bus->ReqOut.at(0).bind(&tex_core_->tex_req_in.at(0));
    tex_core_->tex_rsp_out.at(0).bind(&tex_bus->RspIn.at(0));
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
    // Socket-level RtuBus arbiter: one input per core's SfuUnit → 1 RTU core.
    snprintf(sname, 100, "%s-rtu-bus", name.c_str());
    auto rtu_bus = RtuBusArbiter::Create(sname, ArbiterType::RoundRobin,
                                         cores_per_socket, 1);
    rtu_bus_arb_ = rtu_bus;
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      auto sfu = cores_.at(c)->sfu_unit();
      sfu->rtu_req_out.bind(&rtu_bus->ReqIn.at(c));
      rtu_bus->RspOut.at(c).bind(&sfu->rtu_rsp_in);
      // Async ray pool: give each SfuUnit a direct pointer to the
      // socket's RtuCore so its RtuUnit can call allocate_slot() /
      // free_slot() without going through the bus.
      sfu->set_rtu_core(rtu_core_.get());
    }
    rtu_bus->ReqOut.at(0).bind(&rtu_core_->rtu_req_in.at(0));
    rtu_core_->rtu_rsp_out.at(0).bind(&rtu_bus->RspIn.at(0));
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
    // Per-core SFU.dxa_req_out (DxaUnit decodes onto it) → DxaCore::dxa_req_in[c].
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      auto sfu = cores_.at(c)->sfu_unit();
      sfu->dxa_req_out.bind(&dxa_core_->dxa_req_in.at(c));
    }

    // DxaCore::lmem_req_out[c] → core's LocalMem.Inputs[port_dxa]. The
    // core's DXA completion unit sees each write commit at its bank.
    uint32_t port_dxa = Core::LMEM_DXA_PORT;
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      Core* core = cores_.at(c).get();
      for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
        auto& ch = dxa_core_->lmem_req_out.at(c * DxaCore::LMEM_PORTS_PER_CORE + p);
        ch.bind(&core->local_mem()->Inputs.at(port_dxa + p));
      }
      dxa_core_->compl_release_out.at(c).bind(&core->dxa_compl()->ReleaseIn);
    }
    for (uint32_t c = 0; c < cores_per_socket; ++c) {
      Core* core = cores_.at(c).get();
      // A bulk copy's source rows answer on the DXA ports.
      for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
        core->local_mem()->Outputs.at(port_dxa + p).bind(
            &dxa_core_->lmem_rsp_in.at(c * DxaCore::LMEM_PORTS_PER_CORE + p));
      }
      auto& ingress = dlmem_ingress_.at(c);
      for (uint32_t p = 0; p < DlmemIngress::DMA_BLOCKS; ++p) {
        ingress->LmemDmaOut.at(p).bind(&core->local_mem()->Inputs.at(Core::LMEM_DXA_ROW_PORT + p));
      }
      core->scheduler().cta_dispatcher()->DxaSlotOut.at(2).bind(&ingress->SlotIn);
      // The progress of the core's bulk_group operations.
      dxa_core_->BgComplOut.at(c).bind(&core->BgComplIn);
    }
#endif
  }

  bool running() const {
    for (auto& core : cores_) {
      if (core->running())
        return true;
    }
    // Pending entries, slots and store counts hold no channel packet while they wait.
    for (auto& egress : dlmem_egress_) {
      if (!egress->empty())
        return true;
    }
    for (auto& ingress : dlmem_ingress_) {
      if (!ingress->empty())
        return true;
    }
    for (auto& port : sm_ports_) {
      if (!port->empty())
        return true;
    }
    for (auto& send : sm2sm_send_) {
      if (!send->idle())
        return true;
    }
    return !sm2sm_->idle();
  }

  int get_exitcode() const {
    int exitcode = 0;
    for (auto& core : cores_) {
      exitcode |= core->get_exitcode();
    }
    return exitcode;
  }

  Socket::PerfStats perf_stats() const {
    Socket::PerfStats perf_stats;
    perf_stats.icache = icaches_->perf_stats();
    for (auto& core : cores_) {
      const auto& l1 = core->l1_perf_stats();
      perf_stats.dcache.reads        += l1.reads;
      perf_stats.dcache.writes       += l1.writes;
      perf_stats.dcache.read_misses  += l1.misses;
      perf_stats.dcache.mshr_stalls  += l1.mshr_stalls;
    }
#ifdef VX_CFG_EXT_DXA_ENABLE
    perf_stats.dxa = dxa_core_->perf_stats();
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
    perf_stats.tex    = tex_core_->perf_stats();
    perf_stats.tcache = tcache_->perf_stats();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    perf_stats.rtu     = rtu_core_->perf_stats();
    perf_stats.rtcache = rtcache_->perf_stats();
#endif
    return perf_stats;
  }

  int dcr_write(uint32_t addr, uint32_t value) {
#ifdef VX_CFG_EXT_DXA_ENABLE
    if (addr >= VX_DCR_DXA_STATE_BEGIN && addr < VX_DCR_DXA_STATE_END) {
      return dxa_core_->dcr_write(addr, value);
    }
    // A launch drops the DXA's cached tensor maps; the cores still take the write.
    if (addr >= VX_DCR_KMU_STATE_BEGIN && addr < VX_DCR_KMU_STATE_END) {
      dxa_core_->dcr_write(addr, value);
    }
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
    if (addr >= VX_DCR_TEX_STATE_BEGIN && addr < VX_DCR_TEX_STATE_END) {
      return tex_core_->dcr_write(addr, value);
    }
#endif
    for (auto& core : cores_) {
      int ret = core->dcr_write(addr, value);
      if (ret != 0)
        return ret;
    }
    return 0;
  }

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
    for (auto& core : cores_) {
      uint16_t core_id = tag & 0xfffff;
      if (core_id != core->id())
        continue; // skip cores that don't match the tag
      uint32_t tag_value = tag >> 16;
      int ret = core->dcr_read(addr, tag_value, value);
      if (ret != 0)
        return ret;
    }
    return 0;
  }

  Core::Ptr& core(uint32_t idx) {
    return cores_.at(idx);
  }

  void dcache_flush_begin() {
    for (auto& core : cores_)
      core->l1_flush_begin();
  }
  bool dcache_flush_done() const {
    for (auto& core : cores_) {
      if (!core->l1_flush_done())
        return false;
    }
    return true;
  }
  void icache_flush_begin() { icaches_->flush_begin(); }
  bool icache_flush_done() const { return icaches_->flush_done(); }
#ifdef VX_CFG_EXT_TEX_ENABLE
  void tcache_flush_begin() { tcache_->flush_begin(); }
  bool tcache_flush_done() const { return tcache_->flush_done(); }
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  void rtcache_flush_begin() { rtcache_->flush_begin(); }
  bool rtcache_flush_done() const { return rtcache_->flush_done(); }
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
  DxaCore::Ptr& dxa_core() { return dxa_core_; }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
  RtuCore::Ptr& rtu_core() { return rtu_core_; }
#endif

  const Sm2SmTpc::Ptr& sm2sm() const { return sm2sm_; }
#ifdef VX_CFG_NOC_XBAR_ENABLE
  const Socket::L2Sources& l2_sources(uint32_t sm) const { return l2_sources_.at(sm); }
#endif

private:
  // At the L1 and at the TMA engine, whichever port takes their requests, and
  // where the SM's port on the network between the SMs takes its messages.
  void count_traffic(const std::string& name) {
    for (uint32_t i = 0; i < cores_.size(); ++i) {
      const std::string place = name + "-core" + std::to_string(i);
      auto& send = sm2sm_send_.at(i)->ReqIn;
      traffic::tap_line(cores_.at(i)->dcache_req_out.at(0), "sm_port", "l1", place, sm_port_has_more);
      traffic::tap(send.at(Sm2SmSend::CORE), "sm2sm", "request", place);
    #ifdef VX_CFG_EXT_DXA_ENABLE
      traffic::tap_line(dxa_core_->gmem_req_out.at(i), "sm_port", "tma", place, sm_port_has_more);
      traffic::tap(send.at(Sm2SmSend::ENGINE), "sm2sm", "tma", place);
    #endif
    }
  }

  Socket*                 simobject_;
  std::vector<Core::Ptr>  cores_;
  ExecDomain              domain_;
  CacheCluster::Ptr       icaches_;
  CacheCluster::Ptr       dcaches_;
#ifdef VX_CFG_EXT_DXA_ENABLE
  DxaCore::Ptr            dxa_core_;
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
  TexCore::Ptr            tex_core_;
  Cache::Ptr              tcache_;
  TexBusArbiter::Ptr      tex_bus_arb_;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  RtuCore::Ptr            rtu_core_;
  Cache::Ptr              rtcache_;
  RtuBusArbiter::Ptr      rtu_bus_arb_;
#endif
  std::vector<DlmemEgress::Ptr>  dlmem_egress_;
  std::vector<DlmemIngress::Ptr> dlmem_ingress_;
  Sm2SmTpc::Ptr                  sm2sm_;
  std::vector<Sm2SmSend::Ptr>    sm2sm_send_;
  std::vector<SmPort::Ptr>       sm_ports_;
#ifdef VX_CFG_NOC_XBAR_ENABLE
  MemArbiter::Ptr                shared_arb_;    // the caches that the SMs share
  std::vector<Socket::L2Sources> l2_sources_;
#endif
};

///////////////////////////////////////////////////////////////////////////////

Socket::Socket(const SimContext& ctx,
                const char* name,
                uint32_t socket_id,
                Cluster* cluster)
  : SimObject(ctx, name)
#ifndef VX_CFG_NOC_XBAR_ENABLE
  , mem_req_out(VX_CFG_L1_MEM_PORTS, this)
  , mem_rsp_in(VX_CFG_L1_MEM_PORTS, this)
#endif
  , socket_id_(socket_id)
  , cluster_(cluster)
  , impl_(new Impl(this))
{
  HIER_ROW("HIER VX_socket %d in VX_cpc %d: %d VX_core\n", socket_id,
           socket_id / NUM_SOCKETS * VX_CFG_CPCS_PER_GPC + socket_id % VX_CFG_CPCS_PER_GPC, VX_CFG_SOCKET_SIZE);
}

Socket::~Socket() {
  delete impl_;
}

void Socket::on_reset() {
  // Cores are SimObjects; reset by SimPlatform.
}

bool Socket::running() const {
  return impl_->running();
}

int Socket::get_exitcode() const {
  return impl_->get_exitcode();
}

Socket::PerfStats Socket::perf_stats() const {
  return impl_->perf_stats();
}

int Socket::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Socket::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}

Core::Ptr& Socket::core(uint32_t idx) {
  return impl_->core(idx);
}

void Socket::dcache_flush_begin() {
  impl_->dcache_flush_begin();
}

bool Socket::dcache_flush_done() const {
  return impl_->dcache_flush_done();
}

void Socket::icache_flush_begin() {
  impl_->icache_flush_begin();
}

bool Socket::icache_flush_done() const {
  return impl_->icache_flush_done();
}

#ifdef VX_CFG_EXT_TEX_ENABLE
void Socket::tcache_flush_begin() { impl_->tcache_flush_begin(); }
bool Socket::tcache_flush_done() const { return impl_->tcache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
void Socket::rtcache_flush_begin() { impl_->rtcache_flush_begin(); }
bool Socket::rtcache_flush_done() const { return impl_->rtcache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
DxaCore::Ptr& Socket::dxa_core() {
  return impl_->dxa_core();
}
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
RtuCore::Ptr& Socket::rtu_core() {
  return impl_->rtu_core();
}
#endif

const Sm2SmTpc::Ptr& Socket::sm2sm() const {
  return impl_->sm2sm();
}

#ifdef VX_CFG_NOC_XBAR_ENABLE
const Socket::L2Sources& Socket::l2_sources(uint32_t sm) const {
  return impl_->l2_sources(sm);
}
#endif
