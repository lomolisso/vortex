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

#include "types.h"
#include "cache.h"
#ifdef VX_CFG_EXT_DXA_ENABLE
#include "dxa_core.h"
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
#include "tex_core.h"
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
#include "rtu_core.h"
#endif
#include "dlmem/dlmem_types.h"
#include "dlmem/dlmem_switch.h"

namespace vortex {

class Cluster;
class Core;

class Socket : public SimObject<Socket> {
public:
  struct PerfStats {
    Cache::PerfStats icache;
    Cache::PerfStats dcache;
#ifdef VX_CFG_EXT_DXA_ENABLE
    DxaCore::PerfStats dxa;
#endif
#ifdef VX_CFG_EXT_TEX_ENABLE
    TexCore::PerfStats tex;
    Cache::PerfStats   tcache;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    RtuCore::PerfStats rtu;
    Cache::PerfStats   rtcache;
#endif
  };

#ifdef VX_CFG_NOC_XBAR_ENABLE
  // What sends to the L2 through one SM's port (VX_sm_l2_port): its L1, the copy
  // engine, and at the TPC's first SM the caches that the TPC's SMs share.
  struct L2Sources {
    struct Source {
      SimChannel<MemReq>* req;
      SimChannel<MemRsp>* rsp;
    };
    std::vector<Source> srcs;
    uint32_t tma_src = 0;                    // the copy engine's, 0: none
    SimChannel<MemReq>* tma_acc = nullptr;   // hears of each of its requests taken
  };

  const L2Sources& l2_sources(uint32_t sm) const;
#else
  std::vector<SimChannel<MemReq>> mem_req_out;
  std::vector<SimChannel<MemRsp>> mem_rsp_in;
#endif

  Socket(const SimContext& ctx,
         const char* name,
         uint32_t socket_id,
         Cluster* cluster);

  ~Socket();

  uint32_t id() const { return socket_id_; }

  Cluster* cluster() const { return cluster_; }

  bool running() const;

  int get_exitcode() const;

  PerfStats perf_stats() const;

  int dcr_write(uint32_t addr, uint32_t value);

  int dcr_read(uint32_t addr, uint32_t tag, uint32_t* value);

  std::shared_ptr<Core>& core(uint32_t idx);

  // Forwarded cache flush.
  void dcache_flush_begin();
  bool dcache_flush_done() const;
  void icache_flush_begin();
  bool icache_flush_done() const;
#ifdef VX_CFG_EXT_TEX_ENABLE
  void tcache_flush_begin();
  bool tcache_flush_done() const;
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
  void rtcache_flush_begin();
  bool rtcache_flush_done() const;
#endif

#ifdef VX_CFG_EXT_DXA_ENABLE
  DxaCore::Ptr& dxa_core();
#endif

#ifdef VX_CFG_EXT_RTU_ENABLE
  RtuCore::Ptr& rtu_core();
#endif

  using DlmemReqSwitch = DlmemSocketSwitch<DlmemReqPkt>;
  using DlmemRspSwitch = DlmemSocketSwitch<DlmemRspPkt>;

  // The DLMEM network switches, whose uplinks the cluster joins to its crossbars.
  DlmemReqSwitch* dlmem_req_switch() const;
  DlmemRspSwitch* dlmem_rsp_switch() const;

protected:
  void on_reset();

private:
  uint32_t socket_id_;
  Cluster* cluster_;

  class Impl;
  Impl* impl_;

  friend class SimObject<Socket>;
};

} // namespace vortex
