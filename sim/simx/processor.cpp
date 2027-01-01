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

#include "processor.h"
#include "processor_impl.h"
#include "core.h"
#include "scheduler.h"
#include "hash_place.h"
#include "ram_stats.h"
#include <launch_cycles.h>
#include <VX_types.h>
#include "traffic_taps.h"

#include <algorithm>
#include <cstdlib>
#include <execinfo.h>

using namespace vortex;

static void simx_print_backtrace() {
  void* addrs[64];
  int count = ::backtrace(addrs, int(std::size(addrs)));
  char** symbols = ::backtrace_symbols(addrs, count);
  if (symbols == nullptr)
    return;
  std::cerr << "Backtrace (" << count << " frames):" << std::endl;
  for (int i = 0; i < count; ++i) {
    std::cerr << "  " << symbols[i] << std::endl;
  }
  std::free(symbols);
}

ProcessorImpl::ProcessorImpl()
  : clusters_(VX_CFG_NUM_CLUSTERS)
{
  SimPlatform::instance().initialize();
  uint32_t workers = SIMX_NUM_WORKERS;
#ifndef SIMX_MT
  // More threads than cores spin on each other in the cycle barrier.
  if (const char* limit = std::getenv("SIMX_THREADS")) {
    workers = std::min<uint32_t>(workers, std::max(1, std::atoi(limit)));
  }
#endif
  SimPlatform::instance().set_num_workers(workers);
  SimPlatform::instance().set_quantum(SIMX_QUANTUM_CYCLES);

  static_assert(VX_CFG_NUM_SMS <= MAX_NUM_CORES, "NUM_SMS must be at most MAX_NUM_CORES");
  static_assert((VX_CFG_NUM_CLUSTERS % VX_CFG_NUM_PARTITIONS) == 0, "NUM_PARTITIONS must divide NUM_CLUSTERS");
  static_assert((NUM_SOCKETS % VX_CFG_CPCS_PER_GPC) == 0, "CPCS_PER_GPC must divide the TPCs of a GPC");
  static_assert(VX_CFG_MAX_CTAS_PER_SM >= 1 && VX_CFG_MAX_CTAS_PER_SM <= VX_CFG_NUM_WARPS && VX_CFG_MAX_CTAS_PER_SM <= 64,
                "MAX_CTAS_PER_SM must be between 1 and min(NUM_WARPS, 64)");
  static_assert(VX_CFG_MAX_CTAS_PER_SM_CLUSTER >= 1 && VX_CFG_MAX_CTAS_PER_SM_CLUSTER <= VX_CFG_MAX_CTAS_PER_SM,
                "MAX_CTAS_PER_SM_CLUSTER must be between 1 and MAX_CTAS_PER_SM");
  static_assert(VX_CFG_CLUSTER_GPC_START >= 0 && VX_CFG_CLUSTER_GPC_START < VX_CFG_NUM_CLUSTERS,
                "CLUSTER_GPC_START must name a GPC");
  static_assert(VX_CFG_DOMAIN_BOUNDARY_DELAY >= 1 && VX_CFG_DOMAIN_BOUNDARY_DELAY <= 1,
                "DOMAIN_BOUNDARY_DELAY must be 1: at least 1, at most the launch and credit edges' one register stage");

  // create kernel management unit (SimObject)
  // One launch lane, into the chip's cluster admission.
  kmu_ = Kmu::Create("kmu", 1);

  // create memory simulator
  memsim_ = Memory::Create("dram", Memory::Config{
    VX_CFG_DRAM_CHANNELS,
    VX_CFG_L3_MEM_PORTS,
    VX_CFG_MEM_BLOCK_SIZE
  });

  char sname[100];

  // Created ahead of the clusters so it ticks before their launch lanes, as the gang unit it replaces did.
  admit_ = AdmitUnit::Create("cta-admit", dlmem_cfg());

#ifdef VX_CFG_NOC_XBAR_ENABLE
  // It ticks ahead of both sides, so that an answer loses no cycle.
  port0_split_ = MemRspSplit::Create("port0-rsp");
#endif

  // create the partitions, each with its clusters (GPCs)
  for (uint32_t p = 0; p < VX_CFG_NUM_PARTITIONS; ++p) {
    snprintf(sname, 100, "partition%d", p);
    partitions_.push_back(Partition::Create(sname, p, this));
    for (uint32_t g = 0; g < partitions_.back()->num_clusters(); ++g) {
      clusters_.at(p * partitions_.back()->num_clusters() + g) = partitions_.back()->cluster(g);
    }
  }

#ifdef VX_CFG_NOC_XBAR_ENABLE
  hub_ = Hub::Create("hub", VX_CFG_NUM_SLICES);
  port0_arb_ = TxArbiter<MemReq>::Create("port0-req", ArbiterType::RoundRobin, 2, 1);
#endif

  // Launch bus: a registered, credit-gated lane from the KMU to the chip's
  // cluster admission, then one lane per GPC into its launch fan-out; each
  // GPC's gang table trades events, pending releases and grants with it.
  {
    auto slice = RegSlice<kmu_req_t>::Create("kmu-lane0", 1);
    kmu_->bus_out.at(0).bind(&slice->In);
    slice->Out.bind(&admit_->bus_in);
    admit_->credit_out.bind(&kmu_->credit_in.at(0));
  }
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    // every one of these producers sends with a registered delay: it is the GPC boundary in H100 builds
    const auto& d = this->gpc_domain(i);
    d.link(admit_->bus_out.at(i), clusters_.at(i)->kmu_bus_in());
    d.link(clusters_.at(i)->kmu_credit_out(), admit_->credit_in.at(i));
    d.link(clusters_.at(i)->gang_evt_out, admit_->evt_in.at(i));
    d.link(clusters_.at(i)->gang_relp_out(), admit_->relp_in.at(i));
    d.link(admit_->alloc_out.at(i), clusters_.at(i)->gang_alloc_in());
  }

  // create L3 cache; when L3 is enabled it is the LLC, otherwise it is a
  // transparent bypass arbiter and the L2 (or L1) is the LLC.
  l3cache_ = Cache::Create("l3cache", Cache::Config{
    !VX_CFG_L3_ENABLED,
    log2ceil(VX_CFG_L3_SIZE),  // C
    log2ceil(VX_CFG_L3_LINE_SIZE),   // L
    log2ceil(VX_CFG_L3_SECTOR_SIZE), // S
    log2ceil(VX_CFG_L2_SECTOR_SIZE), // W
    log2ceil(VX_CFG_L3_NUM_WAYS),    // A
    log2ceil(VX_CFG_L3_NUM_BANKS),   // B
    VX_CFG_XLEN,                     // address bits
    VX_CFG_L3_NUM_REQS,              // request size
    VX_CFG_L3_MEM_PORTS,             // memory ports
    VX_CFG_L3_WRITEBACK,             // write-back
    VX_CFG_L3_DIRTYBYTES,            // dirty bytes
    false,                    // write response
    VX_CFG_L3_MSHR_SIZE,             // mshr size
    VX_CFG_L3_LATENCY,               // pipeline latency
    VX_CFG_L3_REPL_POLICY,           // replacement policy
    VX_CFG_L3_ENABLED != 0,          // is_llc when L3 is the LLC
    VX_CFG_L3_ENABLED != 0,          // fence_shared
    }
  );

#if VX_CFG_EXT_A_ENABLED
  // Build-time invariant: every cache above the LLC must be write-through.
  // A write-back intermediate could absorb a store without the LLC seeing it;
  // a later SC on the same line would spuriously succeed (RVA permits
  // spurious failure, not spurious success).
#if VX_CFG_L3_ENABLED
  static_assert(!VX_CFG_DCACHE_WRITEBACK, "AMO requires write-through L1 (VX_CFG_DCACHE_WRITEBACK=0) when L3 is the LLC");
  static_assert(!VX_CFG_L2_WRITEBACK,     "AMO requires write-through L2 (VX_CFG_L2_WRITEBACK=0) when L3 is the LLC");
#elif VX_CFG_L2_ENABLED
  static_assert(!VX_CFG_DCACHE_WRITEBACK, "AMO requires write-through L1 (VX_CFG_DCACHE_WRITEBACK=0) when L2 is the LLC");
  // L1 is unconstrained when L1 itself is the LLC.
#endif

  // RVA atomicity is device-wide: every hart's AMOs and reservations must meet in one LLC instance.
  // Behind the crossbars that is the slice which holds the address.
  static_assert((VX_CFG_L3_ENABLED != 0) || (VX_CFG_NOC_XBAR_ENABLED != 0)
                || ((VX_CFG_NUM_CLUSTERS * ((VX_CFG_L2_ENABLED != 0) ? 1
                       : (NUM_SOCKETS * VX_CFG_NUM_DCACHES * VX_CFG_DCACHE_ENABLED))) == 1),
                "the A extension needs one shared last-level cache: enable L2 (one cluster) or L3 (several clusters)");

  // Non-LLC AMO passthrough: AmoProbe entries probe-and-invalidate the local
  // line then forward via mem_req_out tagged with AMO_PASSTHRU_TAG_FLAG so
  // the response routes back to core_rsp_out without installing a fill.
  // L1-only builds keep the dcache as the LLC and never enter this path.
#endif

  static_assert(VX_CFG_XLEN == 64, "DLMEM requires XLEN 64");
  static_assert(VX_CFG_LMEM_ENABLED, "DLMEM requires the local memory");
  static_assert(!VX_CFG_EXT_RASTER_ENABLED, "DLMEM does not support the raster extension");
  static_assert((VX_CFG_DLMEM_MAX_CLUSTER >= 1) && (VX_CFG_DLMEM_MAX_CLUSTER <= VX_CFG_NUM_CORES),
                "DLMEM_MAX_CLUSTER must be between 1 and the cores of a cluster");
  // The window stride is the size of the SM's array.
  static_assert((1u << VX_CFG_LMEM_LOG_SIZE) == VX_CFG_SM_SRAM_BYTES,
                "the shared-memory window follows the SM array: set VX_CFG_SM_SRAM_BYTES, not VX_CFG_LMEM_LOG_SIZE");
  // The window sits above global memory, aligned to its own size (local memory x rank field).
  static_assert(uint64_t(VX_CFG_GLOBAL_MEM_SIZE) <= uint64_t(VX_MEM_DLMEM_BASE_ADDR),
                "DLMEM requires the DLMEM window above global memory (GLOBAL_MEM_SIZE <= DLMEM_BASE_ADDR)");
  static_assert((uint64_t(VX_MEM_DLMEM_BASE_ADDR)
                 % (uint64_t(1) << (VX_CFG_LMEM_LOG_SIZE + log2ceil(VX_CFG_DLMEM_MAX_CLUSTER)))) == 0,
                "DLMEM requires DLMEM_BASE_ADDR aligned to LMEM_SIZE x 2^clog2(DLMEM_MAX_CLUSTER)");
  static_assert(VX_CFG_SOCKET_SIZE <= VX_CFG_NUM_CORES, "DLMEM requires SOCKET_SIZE <= NUM_CORES");
  // The gang unit's mirror and done events index a hardware cluster's cores
  // by the same number the global-barrier path does.
  static_assert((VX_CFG_NUM_CORES % VX_CFG_SOCKET_SIZE) == 0, "DLMEM requires NUM_CORES to be a multiple of SOCKET_SIZE");
  // A pinned beat's dest is built field-wise (cluster, socket, core), as KMU_DEST_LSB_* slice it.
  static_assert((log2ceil(VX_CFG_NUM_CLUSTERS) + log2ceil(NUM_SOCKETS) + log2ceil(VX_CFG_SOCKET_SIZE))
                  <= std::max<uint32_t>(1, log2ceil(VX_CFG_NUM_CLUSTERS * VX_CFG_NUM_CORES)),
                "DLMEM requires the KMU dest field to hold every core's field-wise dest");

  // A try_wait must time out long before the RTL scheduler's STALL_TIMEOUT
  // (VX_gpu_pkg.sv) takes every warp being asleep for a hang.
  static_assert(VX_CFG_MBAR_SUSPEND_CYCLES < (VX_DBG_STALL_TIMEOUT) / 4,
                "VX_CFG_MBAR_SUSPEND_CYCLES must stay well below the scheduler stall timeout");
#ifdef VX_CFG_EXT_FPAMO_ENABLE
  static_assert(VX_CFG_XLEN == 64, "FPAMO requires XLEN 64");
  static_assert(VX_CFG_EXT_A_ENABLED, "FPAMO requires the A extension");
  // the forms the H100 runs as CAS loops are 32-bit CAS loops in the kernel headers
  static_assert(VX_CFG_EXT_ZACAS_ENABLED, "FPAMO requires Zacas");
#endif
  static_assert(VX_CFG_EXT_A_ENABLED, "mbarriers require the A extension");

#ifdef VX_CFG_NOC_XBAR_ENABLE
  // The slices are outside of the GPCs: the crossbars' links are the crossing.
  for (uint32_t s = 0; s < VX_CFG_NUM_SLICES; ++s) {
    const uint32_t n = VX_CFG_NUM_SLICES / VX_CFG_NUM_PARTITIONS;
    auto& partition = *partitions_.at(s / n);
    // The hub's requests leave the chip on the first slice's memory port.
    if (s == 0) {
      partition.mem_req_out(0).bind(&port0_arb_->Inputs.at(0));
      bind_placed(hub_->mem_req_out(), &port0_arb_->Inputs.at(1));
      port0_arb_->Outputs.at(0).bind(&l3cache_->core_req_in.at(0), [](const TxArbiter<MemReq>::RspType& r) {
        MemReq req(r.data);
        req.tag = (req.tag << 1) | r.input;
        return req;
      });
      l3cache_->core_rsp_out.at(0).bind(&port0_split_->In);
      port0_split_->Out.at(0).bind(&partition.mem_rsp_in(0));
      port0_split_->Out.at(1).bind(&hub_->mem_rsp_in());
    } else {
      partition.mem_req_out(s % n).bind(&l3cache_->core_req_in.at(s));
      l3cache_->core_rsp_out.at(s).bind(&partition.mem_rsp_in(s % n));
    }
    partition.hub_req_end(s % n).WireOut.bind(&hub_->req_end(s).WireIn);
    hub_->req_end(s).CreditOut.bind(&partition.hub_req_end(s % n).CreditIn);
    hub_->rsp_end(s).WireOut.bind(&partition.hub_rsp_end(s % n).WireIn);
    partition.hub_rsp_end(s % n).CreditOut.bind(&hub_->rsp_end(s).CreditIn);
    for (uint32_t k = 0; k < Partition::topology().links(); ++k) {
      auto far = Partition::topology().far(s / n, k);
      partitions_.at(s / n)->link_out(s % n, k).bind(&partitions_.at(far.part)->link_in(s % n, far.link));
    }
  }
#else
  // connect L3 core interfaces; neither side registers its send, so a GPC boundary adds a stage
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    const auto& d = this->gpc_domain(i);
    for (uint32_t j = 0; j < VX_CFG_L2_MEM_PORTS; ++j) {
      uint32_t k = i * VX_CFG_L2_MEM_PORTS + j;
      snprintf(sname, 100, "cluster%d-mreq%d", i, j);
      d.stage(sname, clusters_.at(i)->mem_req_out.at(j), l3cache_->core_req_in.at(k), false);
      snprintf(sname, 100, "cluster%d-mrsp%d", i, j);
      d.stage(sname, l3cache_->core_rsp_out.at(k), clusters_.at(i)->mem_rsp_in.at(j), true);
    }
  }
#endif

#ifdef VX_CFG_VM_ENABLE
  // Device-level walker: every cluster's L2-TLB miss link folds through the
  // mux into one shared Ptw whose PTE fetches ride the LLC.
  dev_ptw_ = Ptw::Create("dev-ptw");
  dev_ptw_mux_ = PtwMux::Create("dev-ptwmux", VX_CFG_NUM_CLUSTERS);
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    const auto& d = this->gpc_domain(i);
    d.link(clusters_.at(i)->ptw_req_out(), dev_ptw_mux_->ReqIn.at(i));
    d.link(dev_ptw_mux_->RspOut.at(i), clusters_.at(i)->ptw_rsp_in());
  }
  dev_ptw_mux_->ReqOut.bind(&dev_ptw_->ReqIn);
  dev_ptw_->RspOut.bind(&dev_ptw_mux_->RspIn);
  // PTE fetches ride the LLC: the single cluster's L2 when that L2 is the
  // LLC (PTW_ON_L2), the L3's dedicated client slot otherwise.
  if constexpr (PTW_ON_L2 != 0) {
    this->gpc_domain(0).stage("cluster0-ptwreq", dev_ptw_->MemReqOut, clusters_.at(0)->ptw_mem_req_in(), true);
    this->gpc_domain(0).stage("cluster0-ptwrsp", clusters_.at(0)->ptw_mem_rsp_out(), dev_ptw_->MemRspIn, false);
  } else {
    bind_placed(dev_ptw_->MemReqOut, &l3cache_->core_req_in.at(VX_CFG_L3_PTW_IDX));
    l3cache_->core_rsp_out.at(VX_CFG_L3_PTW_IDX).bind(&dev_ptw_->MemRspIn);
  }
#endif

  // connect L3 memory interfaces
  for (uint32_t i = 0; i < VX_CFG_L3_MEM_PORTS; ++i) {
    l3cache_->mem_req_out.at(i).bind(&memsim_->mem_req_in.at(i));
    memsim_->mem_rsp_out.at(i).bind(&l3cache_->mem_rsp_in.at(i));
  }

#ifndef VX_CFG_NOC_XBAR_ENABLE   // the slices count their own (ltc.cpp)
  if (TrafficStats::on()) {
    shadow_tags_ = std::make_unique<ShadowTags>();
    for (uint32_t k = 0; k < l3cache_->core_req_in.size(); ++k) {
      const bool sm = k < VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS;
      const uint32_t gpc = k / VX_CFG_L2_MEM_PORTS, port = k % VX_CFG_L2_MEM_PORTS;
      const uint32_t unit = TrafficStats::open("l2", sm ? "sm" : "walker",
                                               sm ? "cluster" + std::to_string(gpc) + "-port" + std::to_string(port) : "walker");
      // the page walker belongs to no partition
      const int partition = sm ? int(k / VX_CFG_L2_MEM_PORTS / VX_CFG_GPCS_PER_PARTITION) : -1;
      l3cache_->core_req_in.at(k).tx_callback([this, unit, partition](const MemReq& req, uint64_t cycle) {
        uint32_t bytes = traffic::add_block(unit, cycle, req);
        if (partition >= 0) {
          shadow_tags_->access(partition, req.addr, bytes, traffic::class_of(req.op, req.flags));
        }
      });
    }
  }
#endif

  // set up memory profiling
  const bool traffic_on = TrafficStats::on();
  for (uint32_t i = 0; i < VX_CFG_L3_MEM_PORTS; ++i) {
    const uint32_t unit = traffic_on ? TrafficStats::open("dram", "l2", "channel" + std::to_string(i)) : 0;
    memsim_->mem_req_in.at(i).tx_callback([this, traffic_on, unit](const MemReq& req, uint64_t cycle){
      if (traffic_on) {
        traffic::add_block(unit, cycle, req);
      }
      perf_mem_reads_  += !req.is_write();
      perf_mem_writes_ += req.is_write();
      perf_mem_pending_reads_ += !req.is_write();
    });
    memsim_->mem_rsp_out.at(i).tx_callback([&](const MemRsp&, uint64_t cycle){
      __unused (cycle);
      --perf_mem_pending_reads_;
    });
  }

#ifndef NDEBUG
  // dump device configuration
  std::cout << "CONFIGS:"
            << " num_threads=" << VX_CFG_NUM_THREADS
            << ", num_warps=" << VX_CFG_NUM_WARPS
            << ", num_cores=" << VX_CFG_NUM_CORES
            << ", num_clusters=" << VX_CFG_NUM_CLUSTERS
            << ", socket_size=" << VX_CFG_SOCKET_SIZE
            << ", local_mem_base=0x" << std::hex << VX_MEM_LMEM_BASE_ADDR << std::dec
            << ", num_barriers=" << VX_CFG_NUM_BARRIERS
            << std::endl;
#endif
  // reset the device
  this->reset();
}

ProcessorImpl::~ProcessorImpl() {
  RamStats::finish();
  printf("PERF: cache write-back after the launches: %lu cycles, not in the cycles above\n", flush_cycles_);
  SimPlatform::instance().finalize();
  TrafficStats::finish();
}

void ProcessorImpl::attach_ram(RAM* ram) {
  ram_ = ram;
  memsim_->attach_ram(ram);
}

void ProcessorImpl::flush_caches() {
  const uint64_t start = SimPlatform::instance().cycles();
  // Cache hierarchy is drained inside-out: issue all L1 flush_begin() calls
  // up-front so icache, dcache, and graphics caches flush in parallel, then
  // tick until all surfaces report flush_done().

  // L1 surfaces: dcache + icache + graphics caches.
  for (auto& cluster : clusters_) {
    cluster->dcache_flush_begin();
    cluster->icache_flush_begin();
#ifdef VX_CFG_EXT_TEX_ENABLE
    cluster->tcache_flush_begin();
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    cluster->rcache_flush_begin();
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
    cluster->ocache_flush_begin();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    cluster->rtcache_flush_begin();
#endif
  }
  while (true) {
    bool all_done = true;
    for (auto& cluster : clusters_) {
      if (!cluster->dcache_flush_done()) { all_done = false; break; }
      if (!cluster->icache_flush_done()) { all_done = false; break; }
#ifdef VX_CFG_EXT_TEX_ENABLE
      if (!cluster->tcache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
      if (!cluster->rcache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
      if (!cluster->ocache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
      if (!cluster->rtcache_flush_done()) { all_done = false; break; }
#endif
    }
    if (all_done && this->fabric_idle())
      break;
    SimPlatform::instance().tick();
  }

  // L2 caches.
#ifdef VX_CFG_NOC_XBAR_ENABLE
  auto& l2_owners = partitions_;
#else
  auto& l2_owners = clusters_;
#endif
  for (auto& owner : l2_owners) {
    owner->l2_flush_begin();
  }
  while (true) {
    bool all_done = true;
    for (auto& owner : l2_owners) {
      if (!owner->l2_flush_done()) { all_done = false; break; }
    }
    if (all_done && SimPlatform::instance().idle())
      break;
    SimPlatform::instance().tick();
  }

  // L3 cache (single instance at processor level).
  l3cache_->flush_begin();
  while (!l3cache_->flush_done() || !SimPlatform::instance().idle()) {
    SimPlatform::instance().tick();
  }
  flush_cycles_ += SimPlatform::instance().cycles() - start;
}

int ProcessorImpl::run() {
  const uint64_t start = SimPlatform::instance().cycles();
  TrafficStats::begin(SimPlatform::instance().cycles());
  kmu_->start();
  this->forward_delegated_launch();

  bool done;
  do {
    SimPlatform::instance().tick();
    bool any_running = this->launch_running();
#ifdef VX_CFG_VM_ENABLE
    // A walk in flight holds no channel packet while it waits on memory,
    // so quiescence must ask the device walker directly.
    if (dev_ptw_->busy()) {
      any_running = true;
    }
#endif
    // A page fault kills its accesses. Most warps drain on the kill
    // responses, but one on a path that owes no response (an instruction
    // fetch) would stall forever: end the launch as soon as a fault is
    // latched and the fabric is quiet, and let the host read the report.
    bool faulted = this->mmu_fault_pending();
    // Stop only when cores are idle AND the platform holds no undelivered
    // work: cache pipelines wrap a SimChannel inside TFifo, so cache-pipe
    // state (and any in-flight cache→memory writethrough) shows up in
    // idle(), as do launch-lane CTAs and barrier hops between domains.
    done = (!any_running || faulted) && this->fabric_idle();
    perf_mem_latency_ += perf_mem_pending_reads_;
  } while (!done);
  if (shadow_tags_) {
    auto parts = shadow_tags_->take();
    for (uint32_t p = 0; p < parts.size(); ++p) {
      auto& t = parts[p];
      TrafficStats::row("shadow", p, {t.reads, t.bytes, t.hits, t.hit_bytes, t.ro_hits, t.ro_bytes, t.written_hits, t.written_bytes});
    }
  }
  TrafficStats::end(SimPlatform::instance().cycles());
  LaunchCycles::add(SimPlatform::instance().cycles() - start);

  int exitcode = 0;
  for (auto& cluster : clusters_) {
    if (!cluster->running()) {
      exitcode |= cluster->get_exitcode();
    }
  }
  return exitcode;
}

bool ProcessorImpl::mmu_fault_pending() const {
#ifdef VX_CFG_VM_ENABLE
  return dev_ptw_->fault_info().valid;
#else
  return false;
#endif
}

void ProcessorImpl::forward_delegated_launch() {
#ifdef VX_CFG_EXT_RASTER_ENABLE
  if (kmu_->launch_delegated()) {
    for (auto& cluster : clusters_) {
      cluster->raster_core()->frame_kick();
    }
  }
#endif
}

void ProcessorImpl::reset() {
  RamStats::clock_restarts();
  SimPlatform::instance().reset();
  perf_mem_pending_reads_ = 0;
  is_cycle_initialized_ = false;
}

bool ProcessorImpl::cycle() {
  // The first call starts the launch, as run() does.
  if (!is_cycle_initialized_) {
    TrafficStats::begin(SimPlatform::instance().cycles());
    kmu_->start();
    this->forward_delegated_launch();
    is_cycle_initialized_ = true;
  }
  SimPlatform::instance().tick();
  perf_mem_latency_ += perf_mem_pending_reads_;
  return this->any_running();
}

// A register access of the host holds the bus for a cycle and leaves it for one.
static constexpr uint32_t DCR_ACCESS_CYCLES = 2;

int ProcessorImpl::dcr_write(uint32_t addr, uint32_t value) {
  memsim_->host_cycles(DCR_ACCESS_CYCLES);
  // The carve-out sits past the KMU state range; the KMU stamps it on every
  // CTA message and every core latches it.
  if (addr == VX_DCR_KMU_SMEM_CONFIG) {
    kmu_->dcr_write(addr, value);
    for (auto& cluster : clusters_) {
      cluster->dcr_write(addr, value);
    }
    return 0;
  }
  // KMU DCRs route to the KMU; a DLMEM core also keeps a copy for its CSRs.
  bool is_kmu_dcr = (addr >= VX_DCR_KMU_STATE_BEGIN && addr < VX_DCR_KMU_STATE_END);
  if (is_kmu_dcr) {
    kmu_->dcr_write(addr, value);
    for (auto& cluster : clusters_) {
      cluster->dcr_write(addr, value);
    }
    return 0;
  }
#ifdef VX_CFG_VM_ENABLE
  // Device SATP for the shared walker complex, assembled from two
  // 32-bit halves and fanned out to every cluster on the high write.
  if (addr == VX_DCR_MMU_SATP_LO) {
    mmu_satp_ = (mmu_satp_ & ~uint64_t(0xFFFFFFFF)) | value;
    return 0;
  }
  if (addr == VX_DCR_MMU_FAULT_INFO) {
    // Write-to-clear: the host drops the report once it has read it.
    dev_ptw_->clear_fault();
    return 0;
  }
  if (addr == VX_DCR_MMU_SATP_HI) {
    mmu_satp_ = (mmu_satp_ & 0xFFFFFFFF) | ((uint64_t)value << 32);
    dev_ptw_->set_satp(mmu_satp_);
    for (auto& cluster : clusters_) {
      cluster->set_mmu_satp(mmu_satp_);
    }
    return 0;
  }
#endif
  for (auto& cluster : clusters_) {
    int ret = cluster->dcr_write(addr, value);
    if (ret != 0)
      return ret;
  }
  return 0;
}

int ProcessorImpl::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  memsim_->host_cycles(DCR_ACCESS_CYCLES);
  if (addr == VX_DCR_BASE_CACHE_FLUSH) {
    // Drain dirty cache lines to DRAM before the host reads back results.
    // After flush_caches() returns every dirty line has reached memsim_'s
    // backing RAM.
    this->flush_caches();
    *value = 0;
    return 0;
  }
#ifdef VX_CFG_VM_ENABLE
  if (addr == VX_DCR_MMU_FAULT_VA
   || addr == VX_DCR_MMU_FAULT_VA_HI
   || addr == VX_DCR_MMU_FAULT_INFO) {
    // The device walker owns the (single) fault latch, until the host clears it.
    *value = 0;
    const auto& f = dev_ptw_->fault_info();
    if (f.valid) {
      if (addr == VX_DCR_MMU_FAULT_INFO) {
        *value = VX_MMU_FAULT_VALID
               | (((uint32_t)f.access << VX_MMU_FAULT_ACCESS_SH) & VX_MMU_FAULT_ACCESS)
               | (f.amo ? VX_MMU_FAULT_AMO : 0u);
      } else if (addr == VX_DCR_MMU_FAULT_VA) {
        *value = (uint32_t)f.va;
      } else {
        *value = (uint32_t)(f.va >> 32);
      }
    }
    return 0;
  }
#endif
  for (auto& cluster : clusters_) {
    int ret = cluster->dcr_read(addr, tag, value);
    if (ret != 0)
      return ret;
  }
  return 0;
}

Core* ProcessorImpl::get_first_core() const {
  if (clusters_.empty()) return nullptr;
  return clusters_.at(0)->get_core(0);
}

bool ProcessorImpl::launch_running() const {
  if (kmu_->running() || admit_->busy()) return true;
  // As in Cluster::running(): the last one found running first.
  uint32_t n = clusters_.size();
  for (uint32_t i = 0, c = last_running_; i < n; ++i, c = (c + 1 == n) ? 0 : c + 1) {
    if (clusters_[c]->running()) {
      last_running_ = c;
      return true;
    }
  }
  return false;
}

bool ProcessorImpl::any_running() const {
  return this->launch_running() || !this->fabric_idle();
}

bool ProcessorImpl::fabric_idle() const {
#ifdef VX_CFG_NOC_XBAR_ENABLE
  for (auto& partition : partitions_) {
    if (partition->busy()) return false;
  }
  if (hub_->busy()) return false;
#endif
  return SimPlatform::instance().idle();
}

ProcessorImpl::PerfStats ProcessorImpl::perf_stats() const {
  ProcessorImpl::PerfStats perf;
  perf.mem_reads   = perf_mem_reads_;
  perf.mem_writes  = perf_mem_writes_;
  perf.mem_latency = perf_mem_latency_;
  perf.l3cache     = l3cache_->perf_stats();
  perf.memsim      = memsim_->perf_stats();
#ifdef VX_CFG_VM_ENABLE
  perf.ptw         = dev_ptw_->perf_stats();
#endif
  return perf;
}

///////////////////////////////////////////////////////////////////////////////

Processor::Processor()
  : impl_(new ProcessorImpl())
{}

Processor::~Processor() {
  delete impl_;
}

void Processor::attach_ram(RAM* mem) {
  impl_->attach_ram(mem);
}

void Processor::reset() {
  impl_->reset();
}

void Processor::start_kmu() {
  impl_->kmu().start();
}

bool Processor::any_running() const {
  return impl_->any_running();
}

Core* Processor::get_first_core() const {
  return impl_->get_first_core();
}

int Processor::run() {
  try {
    return impl_->run();
  } catch (const std::exception& e) {
    std::cerr << "Error: exception: " << e.what() << std::endl;
    if (std::getenv("SIMX_BACKTRACE") != nullptr) {
      simx_print_backtrace();
    }
  } catch (...) {
    std::cerr << "Error: unknown exception." << std::endl;
    if (std::getenv("SIMX_BACKTRACE") != nullptr) {
      simx_print_backtrace();
    }
  }
  return -1;
}

bool Processor::cycle() {
  return impl_->cycle();
}

void Processor::set_mem_telemetry_hook(std::function<void(const MemReq&)> hook) {
  impl_->set_mem_telemetry_hook(std::move(hook));
}

int Processor::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Processor::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}
