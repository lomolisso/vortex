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

#include "memory.h"
#include "cache.h"
#include "constants.h"
#include "cluster.h"
#include "partition.h"
#include "hub.h"
#include "kmu.h"
#include "cta_admit.h"

namespace vortex {

class ProcessorImpl {
public:
  struct PerfStats {
    Cache::PerfStats l3cache;
    Memory::PerfStats memsim;
#ifdef VX_CFG_VM_ENABLE
    Ptw::PerfStats ptw;
#endif
    uint64_t mem_reads = 0;
    uint64_t mem_writes = 0;
    uint64_t mem_latency = 0;
  };

  ProcessorImpl();
  ~ProcessorImpl();

  void attach_ram(RAM* mem);

  void reset();

  int run();

  // Single-cycle step; see Processor::cycle() doc. Lazily initializes
  // (resets + starts KMU) on the first call after construction or
  // after reset() has been invoked.
  bool cycle();

  int dcr_write(uint32_t addr, uint32_t value);

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value);

  PerfStats perf_stats() const;

  Kmu& kmu()       { return *kmu_; }

  void set_mem_telemetry_hook(Memory::PreSendHook hook) {
    memsim_->set_pre_send_hook(std::move(hook));
  }

  // Functional backing store (device physical memory). Exposed so the raster
  // early-Z stage can read the committed depth buffer synchronously during its
  // walk (a peek, not a substitute for the cycle-modeled ocache path).
  RAM* ram() const { return ram_; }

  bool any_running() const;

#ifdef VX_CFG_NOC_XBAR_ENABLE
  // The L2 that cluster (GPC) i shares with the rest of its partition.
  Cache::PerfStats l2_perf_stats(uint32_t i) const {
    return partitions_.at(i * VX_CFG_NUM_PARTITIONS / VX_CFG_NUM_CLUSTERS)->l2_perf_stats();
  }
#endif

  // A launch's work, without what the fabric still carries.
  bool launch_running() const;

  class Core* get_first_core() const;

  // Drain dirty data from caches (write-back path) all the way to DRAM.
  // Walks L1 dcaches → L2 → L3, ticking the simulator between phases so
  // each level's evictions reach the next before that level itself flushes.
  void flush_caches();

private:

  // A grid-less launch is a delegated draw launch: the KMU walks no CTAs and
  // the frame kick is forwarded to every cluster's raster engine instead.
  void forward_delegated_launch();

  // No packet is under way anywhere.
  bool fabric_idle() const;

  // True once the device walker has latched a page fault.
  bool mmu_fault_pending() const;

  // The execution domain of cluster (GPC) i, for binding the channels that leave it.
  const ExecDomain& gpc_domain(uint32_t i) const {
    uint32_t g = VX_CFG_NUM_CLUSTERS / VX_CFG_NUM_PARTITIONS;
    return partitions_.at(i / g)->gpc_domain(i % g);
  }

  Kmu::Ptr    kmu_;
  AdmitUnit::Ptr admit_;
  std::vector<Partition::Ptr> partitions_;
#ifdef VX_CFG_NOC_XBAR_ENABLE
  Hub::Ptr hub_;
  // The first slice's memory port, which the hub uses too.
  TxArbiter<MemReq>::Ptr port0_arb_;
  MemRspSplit::Ptr port0_split_;
#endif
  std::vector<Cluster::Ptr> clusters_;
  mutable uint32_t last_running_ = 0;
  Memory::Ptr memsim_;
#ifdef VX_CFG_VM_ENABLE
  uint64_t    mmu_satp_ = 0;    // assembled from the two DCR halves
  // Device-level walker: one Ptw serves every cluster's L2 TLB, its PTE
  // fetches riding the LLC.
  Ptw::Ptr    dev_ptw_;
  PtwMux::Ptr dev_ptw_mux_;
#endif
  RAM*        ram_ = nullptr;   // functional backing store (set by attach_ram)
  Cache::Ptr l3cache_;
  uint64_t perf_mem_reads_ = 0;
  uint64_t perf_mem_writes_ = 0;
  uint64_t perf_mem_latency_ = 0;
  uint64_t perf_mem_pending_reads_;
  // Tracks whether cycle() has done its first-call init (reset +
  // kmu_->start()). reset() clears it so a back-to-back kernel launch
  // via cycle() re-dispatches the KMU.
  bool is_cycle_initialized_;
  uint64_t flush_cycles_ = 0;   // spent writing back the caches after launches
};

}
