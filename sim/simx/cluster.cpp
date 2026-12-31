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

#include "cluster.h"
#include "socket.h"
#include "cpc.h"
#include "core.h"
#include "local_mem.h"
#include "constants.h"
#include "types.h"
#include "debug.h"
#include "hier_table.h"
#ifdef VX_CFG_EXT_OM_ENABLE
#include "om_core.h"
#include "om_unit.h"
#include "sfu_unit.h"
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
#include "raster_core.h"
#include "raster_unit.h"
#include "sfu_unit.h"
#endif
#include "scheduler.h"
#include "cta_gang.h"
#include "launch_tree.h"
#include "dlmem/dlmem_xbar.h"
#include "hash_place.h"
#ifdef VX_CFG_NOC_ADAPTER_ENABLE
#include "noc_adapter.h"
#endif
#ifdef VX_CFG_NOC_XBAR_ENABLE
#include "partition.h"
#include "processor_impl.h"
#endif

using namespace vortex;

class Cluster::Impl {
public:
  Impl(Cluster* simobject)
    : simobject_(simobject)
    , sockets_(NUM_SOCKETS)
    , gbarriers_(VX_CFG_NUM_BARRIERS)
    , cores_per_socket_(VX_CFG_SOCKET_SIZE)
  {
    const std::string& name = simobject_->name();
    char sname[100];

    uint32_t sockets_per_cluster = sockets_.size();

    // create the CPCs, each with its sockets; socket i is TPC slot i / CPCS_PER_GPC of CPC i % CPCS_PER_GPC
    for (uint32_t c = 0; c < VX_CFG_CPCS_PER_GPC; ++c) {
      snprintf(sname, 100, "%s-cpc%d", name.c_str(), c);
      cpcs_.push_back(Cpc::Create(sname, c, simobject_));
    }
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      sockets_.at(i) = cpcs_.at(i % VX_CFG_CPCS_PER_GPC)->socket(i / VX_CFG_CPCS_PER_GPC);
    }
#ifdef VX_CFG_EXT_DXA_ENABLE

    // The cluster's level-2 tensor-map cache, one port per socket's DXA core.
    snprintf(sname, 100, "%s-tmap-l2", name.c_str());
    tmap_l2_ = TmapL2::Create(sname, sockets_per_cluster);
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      auto& dxa = sockets_.at(i)->dxa_core();
      RegSlice<TmapL2Req>::Ptr req_slice;
      {
        SimPlatform::DomainScope dxa_scope(dxa.get());
        snprintf(sname, 100, "%s-tmap-l2-req%d", name.c_str(), i);
        req_slice = RegSlice<TmapL2Req>::Create(sname, 1);
      }
      snprintf(sname, 100, "%s-tmap-l2-rsp%d", name.c_str(), i);
      auto rsp_slice = RegSlice<TmapL2Rsp>::Create(sname, 1);
      dxa->tmap_l2_req_out.bind(&req_slice->In);
      req_slice->Out.bind(&tmap_l2_->ReqIn.at(i));
      tmap_l2_->RspOut.at(i).bind(&rsp_slice->In);
      rsp_slice->Out.bind(&dxa->tmap_l2_rsp_in);
    }
#endif

    // Global-barrier event links: each core's arrive end fans into the
    // cluster's handler; one resume link fans back out per core.
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      for (uint32_t c = 0; c < cores_per_socket_; ++c) {
        auto* core = sockets_.at(i)->core(c).get();
        core->gbar_arrive_out.bind(&simobject_->gbar_arrive_in);
        simobject_->gbar_resume_out.at(i * cores_per_socket_ + c).bind(&core->gbar_resume_in);
      }
    }

    // The chip's admission feeds the cluster's launch fan-out to the cores; a
    // cluster of one core has no fan-out, so the admission's lane is the
    // core's own. The per-core lanes follow the KMU's launch-lane pattern: a
    // registered stage into the core's domain, and the admission credits back
    // through a stage the core owns. In H100 builds a one-core cluster's lane
    // stage is the admission's own registered send, which is the GPC boundary
    // crossing, and its credit stage is the crossing back. The gang table sits
    // beside the gbar unit.
    snprintf(sname, 100, "%s-cta-gang", name.c_str());
    cta_gang_ = CtaGang::Create(sname, dlmem_cfg());
    bool fanout = (sockets_per_cluster * cores_per_socket_) > 1;
    if (fanout) {
      snprintf(sname, 100, "%s-launch", name.c_str());
      launch_ = LaunchFanout::Create(sname, sockets_per_cluster, cores_per_socket_);
    }
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      for (uint32_t c = 0; c < cores_per_socket_; ++c) {
        uint32_t lane = i * cores_per_socket_ + c;
        auto* core = sockets_.at(i)->core(c).get();
        auto* dispatcher = core->scheduler().cta_dispatcher();
        if (fanout) {
          snprintf(sname, 100, "%s-gang-lane%d", name.c_str(), lane);
          auto slice = RegSlice<kmu_req_t>::Create(sname, 1);
          launch_->bus_out.at(lane).bind(&slice->In);
          slice->Out.bind(&dispatcher->bus_in);
        } else {
          direct_lane_ = &dispatcher->bus_in;
        }
        snprintf(sname, 100, "%s-gang-credit%d", name.c_str(), lane);
        RegSlice<uint8_t>::Ptr cslice;
        {
          SimPlatform::DomainScope core_scope(core);
          cslice = RegSlice<uint8_t>::Create(sname, 1);
        }
        dispatcher->credit_out.bind(&cslice->In);
        if (fanout) {
          cslice->Out.bind(&launch_->credit_in.at(lane));
        } else {
          direct_credit_ = cslice;
        }
        // cluster-barrier releases share the core's global-barrier resume end
        cta_gang_->release_out.at(lane).bind(&core->gbar_resume_in);
      }
    }

    // One crossbar per DLMEM network joins the sockets' switch uplinks.
    if (sockets_per_cluster > 1) {
      snprintf(sname, 100, "%s-dlmem_req_xbar", name.c_str());
      dlmem_req_xbar_ = DlmemXbar<DlmemReqPkt>::Create(sname, cores_per_socket_, sockets_per_cluster);
      snprintf(sname, 100, "%s-dlmem_rsp_xbar", name.c_str());
      dlmem_rsp_xbar_ = DlmemXbar<DlmemRspPkt>::Create(sname, cores_per_socket_, sockets_per_cluster);
      for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
        dlmem_connect(sockets_.at(i)->dlmem_req_switch(), dlmem_req_xbar_.get(), i);
        dlmem_connect(sockets_.at(i)->dlmem_rsp_switch(), dlmem_rsp_xbar_.get(), i);
      }
    }

#ifndef VX_CFG_NOC_XBAR_ENABLE   // the L2 is the partition's, behind the CPCs' switches
#ifdef VX_CFG_NOC_ADAPTER_ENABLE
    // Each SM reaches the L2 as packets over credited links, through its own port.
    std::vector<std::shared_ptr<NocMemPath>> noc_paths;
    for (uint32_t i = 0; i < VX_CFG_L2_DEMAND_REQS; ++i) {
      NocPort port{simobject_->id() * sockets_per_cluster * cores_per_socket_ + i, 1};
      noc_paths.push_back(std::make_shared<NocMemPath>(name + "-noc" + std::to_string(i), std::vector<NocPort>{port}));
    }
#endif

    // Create l2cache

    snprintf(sname, 100, "%s-l2cache", name.c_str());
    // L2 is the LLC iff L2 is enabled and L3 is not.
    l2cache_ = Cache::Create(sname, Cache::Config{
      !VX_CFG_L2_ENABLED,
      log2ceil(VX_CFG_L2_SIZE),// C
      log2ceil(VX_CFG_L2_LINE_SIZE),// L
      log2ceil(VX_CFG_L2_SECTOR_SIZE),// S
      log2ceil(VX_CFG_L1_LINE_SIZE), // W
      log2ceil(VX_CFG_L2_NUM_WAYS),  // A
      log2ceil(VX_CFG_L2_NUM_BANKS), // B
      VX_CFG_XLEN,                   // address bits
      VX_CFG_L2_NUM_REQS,            // request size
      VX_CFG_L2_MEM_PORTS,           // memory ports
      VX_CFG_L2_WRITEBACK,           // write-back
      VX_CFG_L2_DIRTYBYTES,          // dirty bytes
      false,                  // write response
      VX_CFG_L2_MSHR_SIZE,           // mshr size
      VX_CFG_L2_LATENCY,             // pipeline latency
      VX_CFG_L2_REPL_POLICY,         // replacement policy
      (VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0), // is_llc
      // fence_shared: every agent of a single-cluster device meets here.
      (VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0) && (VX_CFG_NUM_CLUSTERS == 1),
    });

    // The L2's demand port and what the requesters above it bind to. Packets
    // carry plain addresses; they become places where a request enters the L2.
    auto bind_l2_req = [&](SimChannel<MemReq>& src, uint32_t port) {
    #ifdef VX_CFG_NOC_ADAPTER_ENABLE
      src.bind(&noc_paths.at(port)->req_in(0));
    #else
      bind_placed(src, &l2cache_->core_req_in.at(port));
    #endif
    };
    auto l2_rsp_out = [&](uint32_t port) -> SimChannel<MemRsp>& {
    #ifdef VX_CFG_NOC_ADAPTER_ENABLE
      return noc_paths.at(port)->rsp_out(0);
    #else
      return l2cache_->core_rsp_out.at(port);
    #endif
    };
#ifdef VX_CFG_NOC_ADAPTER_ENABLE
    for (uint32_t i = 0; i < VX_CFG_L2_DEMAND_REQS; ++i) {
      auto& path = noc_paths.at(i);
      path->create_reply();
      bind_placed(path->req_out(0), &l2cache_->core_req_in.at(i));
      l2cache_->core_rsp_out.at(i).bind(&path->rsp_in(0));
    }
    noc_paths_ = noc_paths;
#endif

    // connect l2cache memory interface
    for (uint32_t i = 0; i < VX_CFG_L2_MEM_PORTS; ++i) {
      l2cache_->mem_req_out.at(i).bind(&simobject_->mem_req_out.at(i));
      simobject_->mem_rsp_in.at(i).bind(&l2cache_->mem_rsp_in.at(i));
    }

    // ── L2 fan-in: sockets + cluster-resident gfx caches ────────────────
    // Row 0 = sockets (high priority; TEX/RTU/DXA traffic already merged at
    // each socket's L2-facing arb).
    // Row 1 = ocache (if enabled).
    // Row 2 = rcache (if enabled).
    // The priority arbiter lets sockets win over extension traffic on
    // contention, matching the hardware priority ordering.
#if defined(VX_CFG_EXT_OM_ENABLE) || defined(VX_CFG_EXT_RASTER_ENABLE)
    constexpr uint32_t kL2Rows = 1
        + VX_CFG_EXT_OM_ENABLED + VX_CFG_EXT_RASTER_ENABLED;
    constexpr uint32_t kL2ArbDelay = (kL2Rows * VX_CFG_L2_DEMAND_REQS > 2) ? 1 : 0;
    std::vector<MemArbiter::Ptr> l2arbs(VX_CFG_L2_DEMAND_REQS);
    for (uint32_t i = 0; i < VX_CFG_L2_DEMAND_REQS; ++i) {
      snprintf(sname, 100, "%s-l2arb%d", name.c_str(), i);
      l2arbs.at(i) = MemArbiter::Create(sname, ArbiterType::Priority, kL2Rows, 1, kL2ArbDelay, kL2ArbDelay);
    }
    // sockets → row 0
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      for (uint32_t j = 0; j < VX_CFG_L1_MEM_PORTS; ++j) {
        uint32_t port = i * VX_CFG_L1_MEM_PORTS + j;
        sockets_.at(i)->mem_req_out.at(j).bind(&l2arbs.at(port)->ReqIn.at(0));
        l2arbs.at(port)->RspOut.at(0).bind(&sockets_.at(i)->mem_rsp_in.at(j));
      }
    }
    // L2 arb outputs → l2cache (after all rows are bound).
    for (uint32_t i = 0; i < VX_CFG_L2_DEMAND_REQS; ++i) {
      bind_l2_req(l2arbs.at(i)->ReqOut.at(0), i);
      l2_rsp_out(i).bind(&l2arbs.at(i)->RspIn.at(0));
    }
#else
    // No cluster-resident gfx caches: direct sockets → L2.
    for (uint32_t i = 0; i < sockets_per_cluster; ++i) {
      for (uint32_t j = 0; j < VX_CFG_L1_MEM_PORTS; ++j) {
        bind_l2_req(sockets_.at(i)->mem_req_out.at(j), i * VX_CFG_L1_MEM_PORTS + j);
        l2_rsp_out(i * VX_CFG_L1_MEM_PORTS + j).bind(&sockets_.at(i)->mem_rsp_in.at(j));
      }
    }
#endif // cluster-resident gfx caches
#endif // !VX_CFG_NOC_XBAR_ENABLE

#ifdef VX_CFG_VM_ENABLE
    // Shared cluster L2 TLB. Every core's two L1 TLBs are clients; its
    // misses export on the walker link the processor binds at the device.
    uint32_t num_tlb_clients = sockets_per_cluster * VX_CFG_SOCKET_SIZE * 2;
    snprintf(sname, 100, "%s-l2tlb", name.c_str());
    l2tlb_ = L2Tlb::Create(sname, num_tlb_clients);
    if constexpr (PTW_ON_L2 != 0) {
      bind_placed(ptw_mem_req_in_, &l2cache_->core_req_in.at(VX_CFG_L2_PTW_IDX));
    }

    for (uint32_t s = 0; s < sockets_per_cluster; ++s) {
      for (uint32_t c = 0; c < VX_CFG_SOCKET_SIZE; ++c) {
        auto& core = sockets_.at(s)->core(c);
        uint32_t base = (s * VX_CFG_SOCKET_SIZE + c) * 2;
        for (uint32_t k = 0; k < 2; ++k) {
          core->tlb_miss_out(k).bind(&l2tlb_->ReqIn.at(base + k));
          l2tlb_->RspOut.at(base + k).bind(&core->tlb_fill_in(k));
        }
      }
    }

#endif

#ifdef VX_CFG_EXT_OM_ENABLE
    // ── Cluster-shared OM engine + ocache ───────────────────────────────
    snprintf(sname, 100, "%s-om-core", name.c_str());
    om_core_ = OmCore::Create(sname, simobject_);

    // ocache: write-through TLM Cache, config from VX_config.toml [ocache] section.
    snprintf(sname, 100, "%s-ocache", name.c_str());
    constexpr uint32_t kOcacheLineSize = VX_CFG_MEM_BLOCK_SIZE;
    constexpr uint32_t kOcacheWordSize = 4;
    constexpr uint32_t kOcacheNumReqs  = VX_CFG_OCACHE_NUM_BANKS;
    constexpr uint32_t kOcacheMemPorts = 1;
    auto ocache = Cache::Create(sname, Cache::Config{
      false,                        // bypass
      log2ceil(VX_CFG_OCACHE_SIZE),        // C
      log2ceil(kOcacheLineSize),    // L
      log2ceil(kOcacheLineSize),    // S (no sectoring)
      log2ceil(kOcacheWordSize),    // W
      log2ceil(VX_CFG_OCACHE_NUM_WAYS),    // A
      log2ceil(VX_CFG_OCACHE_NUM_BANKS),   // B
      VX_CFG_XLEN,                         // address bits
      kOcacheNumReqs,               // request size
      kOcacheMemPorts,              // memory ports
      false,                        // write-back (write-through)
      false,                        // dirty bytes
      true,                         // write response (OM holds its same-pixel
                                    // R-M-W interlock until writes COMMIT)
      VX_CFG_OCACHE_MSHR_SIZE,             // mshr size
      2,                            // pipeline latency
      uint8_t(VX_CFG_L2_REPL_POLICY),      // replacement policy
      false,                        // is_llc (OCACHE is auxiliary, not LLC)
    });
    ocache_ = ocache;

    // om_core ↔ ocache (per-port).
    for (uint32_t i = 0; i < kOcacheNumReqs; ++i) {
      om_core_->ocache_req_out.at(i).bind(&ocache->core_req_in.at(i));
      ocache->core_rsp_out.at(i).bind(&om_core_->ocache_rsp_in.at(i));
    }

    // ocache memory side → l2arb.
    constexpr uint32_t kOmRow = 1;
    for (uint32_t i = 0; i < kOcacheMemPorts; ++i) {
      ocache->mem_req_out.at(i).bind(&l2arbs.at(i)->ReqIn.at(kOmRow));
      l2arbs.at(i)->RspOut.at(kOmRow).bind(&ocache->mem_rsp_in.at(i));
    }

    // Per-core SFU.om_req_out (OmUnit decodes onto it) → OmCore::om_req_in[cid],
    // crossing into the cluster domain through a registered stage owned by the
    // sending core's partition. OM has no return value — no rsp channel back
    // to SfuUnit.
    for (uint32_t s = 0; s < sockets_per_cluster; ++s) {
      for (uint32_t c = 0; c < cores_per_socket_; ++c) {
        uint32_t cid = s * cores_per_socket_ + c;
        auto* core = sockets_.at(s)->core(c).get();
        snprintf(sname, 100, "%s-om-slice%d", name.c_str(), cid);
        RegSlice<OmReq>::Ptr slice;
        {
          SimPlatform::DomainScope core_scope(core);
          slice = RegSlice<OmReq>::Create(sname, 1);
        }
        core->sfu_unit()->om_req_out.bind(&slice->In);
        slice->Out.bind(&om_core_->om_req_in.at(cid));
      }
    }
#endif

#ifdef VX_CFG_EXT_RASTER_ENABLE
    // ── Cluster-shared RASTER engine + rcache ───────────────────────────
    snprintf(sname, 100, "%s-raster-core", name.c_str());
    raster_core_ = RasterCore::Create(sname, simobject_);

    // rcache: read-only TLM Cache, config from VX_config.toml [rcache] section.
    snprintf(sname, 100, "%s-rcache", name.c_str());
    constexpr uint32_t kRcacheLineSize = VX_CFG_MEM_BLOCK_SIZE;
    constexpr uint32_t kRcacheWordSize = 4;
    constexpr uint32_t kRcacheNumReqs  = VX_CFG_RCACHE_NUM_BANKS;
    constexpr uint32_t kRcacheMemPorts = 1;
    auto rcache = Cache::Create(sname, Cache::Config{
      false,                        // bypass
      log2ceil(VX_CFG_RCACHE_SIZE),        // C
      log2ceil(kRcacheLineSize),    // L
      log2ceil(kRcacheLineSize),    // S (no sectoring)
      log2ceil(kRcacheWordSize),    // W
      log2ceil(VX_CFG_RCACHE_NUM_WAYS),    // A
      log2ceil(VX_CFG_RCACHE_NUM_BANKS),   // B
      VX_CFG_XLEN,                         // address bits
      kRcacheNumReqs,               // request size
      kRcacheMemPorts,              // memory ports
      false,                        // write-back (read-only)
      false,                        // dirty bytes
      false,                        // write response
      VX_CFG_RCACHE_MSHR_SIZE,             // mshr size
      2,                            // pipeline latency
      uint8_t(VX_CFG_L2_REPL_POLICY),      // replacement policy
      false,                        // is_llc (RCACHE is auxiliary, not LLC)
    });
    rcache_ = rcache;

    // raster_core ↔ rcache (per-port).
    for (uint32_t i = 0; i < kRcacheNumReqs; ++i) {
      raster_core_->rcache_req_out.at(i).bind(&rcache->core_req_in.at(i));
      rcache->core_rsp_out.at(i).bind(&raster_core_->rcache_rsp_in.at(i));
    }

    // rcache memory side → l2arb.
    constexpr uint32_t kRasterRow = 1 + VX_CFG_EXT_OM_ENABLED;
    for (uint32_t i = 0; i < kRcacheMemPorts; ++i) {
      rcache->mem_req_out.at(i).bind(&l2arbs.at(i)->ReqIn.at(kRasterRow));
      l2arbs.at(i)->RspOut.at(kRasterRow).bind(&rcache->mem_rsp_in.at(i));
    }

    // Cluster-level RasterBus arbiter: NUM_CORES_PER_CLUSTER inputs (one per
    // SfuUnit) → 1 lane (kNumRasterLanes=1).
    snprintf(sname, 100, "%s-raster-bus", name.c_str());
    uint32_t cores_per_cluster_r = sockets_per_cluster * cores_per_socket_;
    auto raster_bus = RasterBusArbiter::Create(sname, ArbiterType::RoundRobin,
                                               cores_per_cluster_r, 1);
    raster_bus_arb_ = raster_bus;
    // Both bus directions cross the core <-> cluster boundary through
    // registered stages owned by their sending side: requests core-side,
    // responses cluster-side.
    for (uint32_t s = 0; s < sockets_per_cluster; ++s) {
      for (uint32_t c = 0; c < cores_per_socket_; ++c) {
        uint32_t cid = s * cores_per_socket_ + c;
        auto* core = sockets_.at(s)->core(c).get();
        auto sfu = core->sfu_unit();
        snprintf(sname, 100, "%s-raster-req-slice%d", name.c_str(), cid);
        RegSlice<RasterReq>::Ptr req_slice;
        {
          SimPlatform::DomainScope core_scope(core);
          req_slice = RegSlice<RasterReq>::Create(sname, 1);
        }
        sfu->raster_req_out.bind(&req_slice->In);
        req_slice->Out.bind(&raster_bus->ReqIn.at(cid));
        snprintf(sname, 100, "%s-raster-rsp-slice%d", name.c_str(), cid);
        auto rsp_slice = RegSlice<RasterRsp>::Create(sname, 1);
        raster_bus->RspOut.at(cid).bind(&rsp_slice->In);
        rsp_slice->Out.bind(&sfu->raster_rsp_in);
        raster_core_->fwd_arm_out.at(cid).bind(&core->fwd_arm_in);
        core->fwd_done_out.bind(&raster_core_->fwd_done_in);
      }
    }
    raster_bus->ReqOut.at(0).bind(&raster_core_->raster_req_in.at(0));
    raster_core_->raster_rsp_out.at(0).bind(&raster_bus->RspIn.at(0));
#endif

  }

  void reset() {
    for (auto& gbar : gbarriers_) {
      gbar.reset();
    }
    // Sockets are SimObjects; reset by SimPlatform.
  }

  bool running() const {
    // The host asks every cycle, and an idle socket is slow to tell (its state
    // lives in another thread's cache): ask the last one found running first.
    uint32_t n = sockets_.size();
    for (uint32_t i = 0, s = last_running_; i < n; ++i, s = (s + 1 == n) ? 0 : s + 1) {
      if (sockets_[s]->running()) {
        last_running_ = s;
        return true;
      }
    }
    if (cta_gang_->busy() || (launch_ && launch_->busy())) {
      return true;
    }
  #ifdef VX_CFG_NOC_XBAR_ENABLE
    for (auto& cpc : cpcs_) {
      if (cpc->fences_open())
        return true;
    }
  #endif
  #ifdef VX_CFG_EXT_OM_ENABLE
    // vx_om4 retires at export, so the ROP holds the launch until it drains,
    // as the RTL's graphics busy does.
    if (om_core_->busy()) {
      return true;
    }
  #endif
  #ifdef VX_CFG_VM_ENABLE
    // A parked fill holds no channel packet while it waits, so completion
    // must ask the TLB directly. (The device walker is the processor's.)
    if (l2tlb_->busy()) {
      return true;
    }
  #endif
    return false;
  }

  int get_exitcode() const {
    int exitcode = 0;
    for (auto& socket : sockets_) {
      exitcode |= socket->get_exitcode();
    }
    return exitcode;
  }

  void global_barrier_arrive(uint32_t bar_id, uint32_t count, uint32_t core_id) {
    auto bar_index = bar_id % gbarriers_.size();
    auto& gbar = gbarriers_.at(bar_index);

    auto sockets_per_cluster = sockets_.size();
    auto cores_per_socket = cores_per_socket_;

    uint32_t cores_per_cluster = sockets_per_cluster * cores_per_socket;
    uint32_t local_core_id = core_id % cores_per_cluster;

    // set core arrival bit
    gbar.mask.set(local_core_id);

    DT(4, "*** Global barrier arrive: cluster #" << simobject_->id() << ", core #" << core_id << " at barrier #" << bar_id << ", arrived=" << gbar.mask.count());

    if (gbar.mask.count() == (size_t)count) {
      // resume all suspended cores
      for (uint32_t s = 0; s < sockets_per_cluster; ++s) {
        for (uint32_t c = 0; c < cores_per_socket; ++c) {
          uint32_t i = s * cores_per_socket + c;
          if (gbar.mask.test(i)) {
            simobject_->gbar_resume_out.at(i).send({bar_id});
          }
        }
      }
      // reset mask and advance phase
      gbar.mask.reset();
    }
  }

  // CTA_DONE and CBAR share one gang-unit queue, which keeps each core's order.
  void gang_event(const GbarArrive& msg) {
    GangEvent evt;
    evt.kind    = (msg.kind == GBAR_KIND_CBAR) ? GangEvent::CBAR : GangEvent::CTA_DONE;
    evt.core    = msg.core_id % (sockets_.size() * cores_per_socket_);
    evt.slot    = msg.slot;
    evt.gang_id = msg.gang_id;
    evt.epoch   = msg.epoch;
    evt.count   = msg.count;
    evt.arrived = msg.arrived;
    cta_gang_->cta_event(evt);
    // the admission's copy keeps the same queue order; across the GPC boundary
    simobject_->gang_evt_out.send(evt, VX_CFG_DOMAIN_BOUNDARY_DELAY);
  }

  SimChannel<kmu_req_t>& kmu_bus_in() {
    return launch_ ? launch_->bus_in : *direct_lane_;
  }

  SimChannel<uint8_t>& kmu_credit_out() {
    return launch_ ? launch_->credit_out : direct_credit_->Out;
  }

  SimChannel<GangAlloc>& gang_alloc_in() {
    return cta_gang_->alloc_in;
  }

  SimChannel<GangRelPend>& gang_relp_out() {
    return cta_gang_->relp_out;
  }

  Cluster::PerfStats perf_stats() const {
    Cluster::PerfStats perf_stats;
#ifdef VX_CFG_NOC_XBAR_ENABLE
    perf_stats.l2cache = simobject_->processor()->l2_perf_stats(simobject_->id());
#else
    perf_stats.l2cache = l2cache_->perf_stats();
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    perf_stats.raster = raster_core_->perf_stats();
    perf_stats.rcache = rcache_->perf_stats();
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
    perf_stats.om     = om_core_->perf_stats();
    perf_stats.ocache = ocache_->perf_stats();
#endif
#if defined(VX_CFG_EXT_DXA_ENABLE) || defined(VX_CFG_EXT_TEX_ENABLE) || defined(VX_CFG_EXT_RTU_ENABLE)
    // Socket-resident units (TEX/RTU/DXA) aggregate across sockets.
    for (auto& socket : sockets_) {
      auto socket_perf = socket->perf_stats();
#ifdef VX_CFG_EXT_DXA_ENABLE
      perf_stats.dxa += socket_perf.dxa;
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
      perf_stats.tex    += socket_perf.tex;
      perf_stats.tcache += socket_perf.tcache;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
      perf_stats.rtu     += socket_perf.rtu;
      perf_stats.rtcache += socket_perf.rtcache;
#endif
    }
#endif
#ifdef VX_CFG_VM_ENABLE
    perf_stats.l2tlb = l2tlb_->perf_stats();
#endif
    return perf_stats;
  }

#ifdef VX_CFG_VM_ENABLE
  void set_mmu_satp(uint64_t value) {
    // Single DCR source of truth: fan the device-programmed satp to every
    // core's L1 MMUs. Mirrors the RTL, where the L1 TLBs source satp from
    // the DCR broadcast (not the per-core CSR); the device walker receives
    // its copy from the processor directly.
    for (auto& socket : sockets_) {
      for (uint32_t c = 0; c < cores_per_socket_; ++c) {
        socket->core(c)->set_satp(value);
      }
    }
  }

  SimChannel<TlbReq>& ptw_req_out() {
    return l2tlb_->PtwReqOut;
  }

  SimChannel<TlbRsp>& ptw_rsp_in() {
    return l2tlb_->PtwRspIn;
  }

  SimChannel<MemReq>& ptw_mem_req_in() {
    return ptw_mem_req_in_;
  }

  SimChannel<MemRsp>& ptw_mem_rsp_out() {
    return l2cache_->core_rsp_out.at(VX_CFG_L2_PTW_IDX);
  }
#endif

  int dcr_write(uint32_t addr, uint32_t value) {
#ifdef VX_CFG_EXT_OM_ENABLE
    if (addr >= VX_DCR_OM_STATE_BEGIN && addr < VX_DCR_OM_STATE_END) {
#ifdef VX_CFG_EXT_RASTER_ENABLE
      // The depth buffer is shared with the raster early-Z stage; let it snoop
      // the depth config (zbuf addr/pitch, func, early-Z gate).
      raster_core_->om_dcr_snoop(addr, value);
#endif
      return om_core_->dcr_write(addr, value);
    }
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    // RASTER_FRAG_* (fragment-shader dispatch descriptor): capture the
    // entry/param halves and latch the assembled 64-bit values into RasterCore
    // (descriptor only — the frame is armed by the delegated launch's
    // frame_kick, not by these writes). Do NOT forward these to dcr_write —
    // that path calls reset_load_state(), which is undesirable for a
    // descriptor that only names the FS to launch.
    if (addr == VX_DCR_RASTER_FRAG_ENTRY_LO) {
      frag_entry_ = (frag_entry_ & ~uint64_t(0xffffffff)) | value;
      return 0;
    }
    if (addr == VX_DCR_RASTER_FRAG_ENTRY_HI) {
      frag_entry_ = (frag_entry_ & uint64_t(0xffffffff)) | (uint64_t(value) << 32);
      return 0;
    }
    if (addr == VX_DCR_RASTER_FRAG_PARAM_LO) {
      frag_param_ = (frag_param_ & ~uint64_t(0xffffffff)) | value;
      return 0;
    }
    if (addr == VX_DCR_RASTER_FRAG_PARAM_HI) {
      frag_param_ = (frag_param_ & uint64_t(0xffffffff)) | (uint64_t(value) << 32);
      raster_core_->set_frag_descriptor(frag_entry_, frag_param_);
      return 0;
    }
    if (addr >= VX_DCR_RASTER_STATE_BEGIN && addr < VX_DCR_RASTER_STATE_END) {
      return raster_core_->dcr_write(addr, value);
    }
#endif
    for (auto& socket : sockets_) {
      int ret = socket->dcr_write(addr, value);
      if (ret != 0)
        return ret;
    }
    return 0;
  }

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
    for (auto& socket : sockets_) {
      int ret = socket->dcr_read(addr, tag, value);
      if (ret != 0)
        return ret;
    }
    return 0;
  }

  void dcache_flush_begin() {
    for (auto& socket : sockets_) {
      socket->dcache_flush_begin();
    }
  }

  bool dcache_flush_done() const {
    for (auto& socket : sockets_) {
      if (!socket->dcache_flush_done()) return false;
    }
    return true;
  }

  void icache_flush_begin() {
    for (auto& socket : sockets_) {
      socket->icache_flush_begin();
    }
  }

  bool icache_flush_done() const {
    for (auto& socket : sockets_) {
      if (!socket->icache_flush_done()) return false;
    }
    return true;
  }

#ifdef VX_CFG_EXT_TEX_ENABLE
  void tcache_flush_begin() {
    for (auto& socket : sockets_) {
      socket->tcache_flush_begin();
    }
  }
  bool tcache_flush_done() const {
    for (auto& socket : sockets_) {
      if (!socket->tcache_flush_done()) return false;
    }
    return true;
  }
#endif

#ifdef VX_CFG_EXT_RASTER_ENABLE
  void rcache_flush_begin() { rcache_->flush_begin(); }
  bool rcache_flush_done() const { return rcache_->flush_done(); }
#endif

#ifdef VX_CFG_EXT_OM_ENABLE
  void ocache_flush_begin() { ocache_->flush_begin(); }
  bool ocache_flush_done() const { return ocache_->flush_done(); }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
  void rtcache_flush_begin() {
    for (auto& socket : sockets_) {
      socket->rtcache_flush_begin();
    }
  }
  bool rtcache_flush_done() const {
    for (auto& socket : sockets_) {
      if (!socket->rtcache_flush_done()) return false;
    }
    return true;
  }
#endif

#ifdef VX_CFG_NOC_XBAR_ENABLE
  const Cpc::Ptr& cpc(uint32_t c) const { return cpcs_.at(c); }
#else
  void l2_flush_begin() {
    l2cache_->flush_begin();
  }

  bool l2_flush_done() const {
    return l2cache_->flush_done();
  }
#endif

  Core* get_core(uint32_t idx) const {
    uint32_t sockets_per_cluster = sockets_.size();
    if (idx >= sockets_per_cluster * cores_per_socket_) return nullptr;
    uint32_t s = idx / cores_per_socket_;
    uint32_t c = idx % cores_per_socket_;
    return sockets_.at(s)->core(c).get();
  }

#ifdef VX_CFG_EXT_RASTER_ENABLE
  RasterCore::Ptr& raster_core() { return raster_core_; }
#endif

private:
  Cluster*                    simobject_;
  std::vector<Cpc::Ptr>       cpcs_;
  std::vector<Socket::Ptr>    sockets_;
  mutable uint32_t            last_running_ = 0;
  std::vector<core_barrier_t> gbarriers_;
#ifndef VX_CFG_NOC_XBAR_ENABLE
  Cache::Ptr                  l2cache_;
#ifdef VX_CFG_NOC_ADAPTER_ENABLE
  std::vector<std::shared_ptr<NocMemPath>> noc_paths_;
#endif
#endif
  uint32_t                    cores_per_socket_;
#ifdef VX_CFG_EXT_DXA_ENABLE
  TmapL2::Ptr                 tmap_l2_;
#endif
#ifdef VX_CFG_VM_ENABLE
  L2Tlb::Ptr                  l2tlb_;
  SimChannel<MemReq>          ptw_mem_req_in_{simobject_}; // the walker's port, plain addresses
#endif
  CtaGang::Ptr                cta_gang_;
  SimChannel<kmu_req_t>*      direct_lane_ = nullptr;
  RegSlice<uint8_t>::Ptr      direct_credit_;
  LaunchFanout::Ptr           launch_;
  DlmemXbar<DlmemReqPkt>::Ptr dlmem_req_xbar_;
  DlmemXbar<DlmemRspPkt>::Ptr dlmem_rsp_xbar_;
#ifdef VX_CFG_EXT_OM_ENABLE
  OmCore::Ptr                 om_core_;
  Cache::Ptr                  ocache_;
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
  RasterCore::Ptr             raster_core_;
  Cache::Ptr                  rcache_;
  RasterBusArbiter::Ptr       raster_bus_arb_;
  // RASTER_FRAG_* descriptor halves, assembled across the 4 DCR writes.
  uint64_t                    frag_entry_ = 0;
  uint64_t                    frag_param_ = 0;
#endif
};

///////////////////////////////////////////////////////////////////////////////

Cluster::Cluster(const SimContext& ctx,
                 const char* name,
                 uint32_t cluster_id,
                 ProcessorImpl* processor)
  : SimObject(ctx, name)
#ifndef VX_CFG_NOC_XBAR_ENABLE
  , mem_req_out(VX_CFG_L2_MEM_PORTS, this)
  , mem_rsp_in(VX_CFG_L2_MEM_PORTS, this)
#endif
  , gbar_arrive_in(this)
  , gbar_resume_out(NUM_SOCKETS * VX_CFG_SOCKET_SIZE, this)
  , gang_evt_out(this, 64)
  , cluster_id_(cluster_id)
  , processor_(processor)
  , impl_(new Impl(this))
{
#ifdef VX_CFG_NOC_XBAR_ENABLE
  const uint32_t l2s = 0;
#else
  const uint32_t l2s = 1;
#endif
  HIER_ROW("HIER VX_cluster %d in VX_partition %d: %d VX_cpc, %d L2\n", cluster_id,
           cluster_id / (VX_CFG_NUM_CLUSTERS / VX_CFG_NUM_PARTITIONS), VX_CFG_CPCS_PER_GPC, l2s);
  __unused(l2s);
  gbar_arrive_in.bind(this, &Cluster::on_gbar_arrive);
}

Cluster::~Cluster() {
  delete impl_;
}

void Cluster::on_reset() {
  impl_->reset();
}

bool Cluster::running() const {
  return impl_->running();
}

int Cluster::get_exitcode() const {
  return impl_->get_exitcode();
}

void Cluster::on_gbar_arrive(const GbarArrive& msg) {
  if (msg.kind == GBAR_KIND_CTA_DONE || msg.kind == GBAR_KIND_CBAR) {
    impl_->gang_event(msg);
    return;
  }
  impl_->global_barrier_arrive(msg.bar_id, msg.count, msg.core_id);
}

Cluster::PerfStats Cluster::perf_stats() const {
  return impl_->perf_stats();
}

#ifdef VX_CFG_VM_ENABLE
void Cluster::set_mmu_satp(uint64_t value) {
  impl_->set_mmu_satp(value);
}

SimChannel<TlbReq>& Cluster::ptw_req_out() {
  return impl_->ptw_req_out();
}

SimChannel<TlbRsp>& Cluster::ptw_rsp_in() {
  return impl_->ptw_rsp_in();
}

SimChannel<MemReq>& Cluster::ptw_mem_req_in() {
  return impl_->ptw_mem_req_in();
}

SimChannel<MemRsp>& Cluster::ptw_mem_rsp_out() {
  return impl_->ptw_mem_rsp_out();
}
#endif

int Cluster::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Cluster::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}

SimChannel<kmu_req_t>& Cluster::kmu_bus_in() {
  return impl_->kmu_bus_in();
}

SimChannel<uint8_t>& Cluster::kmu_credit_out() {
  return impl_->kmu_credit_out();
}

SimChannel<GangAlloc>& Cluster::gang_alloc_in() {
  return impl_->gang_alloc_in();
}

SimChannel<GangRelPend>& Cluster::gang_relp_out() {
  return impl_->gang_relp_out();
}

Core* Cluster::get_core(uint32_t idx) const {
  return impl_->get_core(idx);
}

void Cluster::dcache_flush_begin() {
  impl_->dcache_flush_begin();
}

bool Cluster::dcache_flush_done() const {
  return impl_->dcache_flush_done();
}

void Cluster::icache_flush_begin() {
  impl_->icache_flush_begin();
}

bool Cluster::icache_flush_done() const {
  return impl_->icache_flush_done();
}

#ifdef VX_CFG_EXT_TEX_ENABLE
void Cluster::tcache_flush_begin() { impl_->tcache_flush_begin(); }
bool Cluster::tcache_flush_done() const { return impl_->tcache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_RASTER_ENABLE
void Cluster::rcache_flush_begin() { impl_->rcache_flush_begin(); }
bool Cluster::rcache_flush_done() const { return impl_->rcache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_OM_ENABLE
void Cluster::ocache_flush_begin() { impl_->ocache_flush_begin(); }
bool Cluster::ocache_flush_done() const { return impl_->ocache_flush_done(); }
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
void Cluster::rtcache_flush_begin() { impl_->rtcache_flush_begin(); }
bool Cluster::rtcache_flush_done() const { return impl_->rtcache_flush_done(); }
#endif

#ifdef VX_CFG_NOC_XBAR_ENABLE
const Cpc::Ptr& Cluster::cpc(uint32_t c) const {
  return impl_->cpc(c);
}
#else
void Cluster::l2_flush_begin() {
  impl_->l2_flush_begin();
}

bool Cluster::l2_flush_done() const {
  return impl_->l2_flush_done();
}
#endif

#ifdef VX_CFG_EXT_RASTER_ENABLE
RasterCore::Ptr& Cluster::raster_core() {
  return impl_->raster_core();
}
#endif

