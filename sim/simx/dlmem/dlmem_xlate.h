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

#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <vector>
#include "types.h"
#include "dlmem_ref.h"

namespace vortex {

// VX_dlmem_peer_tbl plus one VX_dlmem_xlate per LSU block: a single registered
// stage that rewrites the lanes of a request falling in the DLMEM window.
// As in the RTL, a request keeps the peer row current when it entered, since
// its slot may be re-admitted while a committed store waits here; the stride
// is read when it leaves. A fence, and every packet of a release (.rl) AMO or
// mbarrier arrive, leaves only once its warp's remote stores were sent, its
// remote loads and AMOs answered, and its local accesses (loads, stores, AMOs,
// LR/SC, mbarrier ops) committed by their banks. That is enough inside a CTA:
// requests of one SM for one line stay in order. If other SMs may look, it also
// waits until every store the SM sent before is performed (DlmemRelease).
// Earlier global accesses are not waited for. An mbarrier op aborts on a
// global or a remote lane.
class DlmemXlate : public SimObject<DlmemXlate> {
public:
  using Ptr = std::shared_ptr<DlmemXlate>;

  std::vector<SimChannel<LsuReq>> ReqIn;    // capacity 2: the RTL skid buffer
  std::vector<SimChannel<LsuReq>> ReqOut;
  SimChannel<dlmem_ref::RowWrite> PeerWrIn;
  std::vector<SimChannel<WtInc>>  WtIncOut; // remote lanes, in the cycle of the output fire
  std::vector<SimChannel<WtInc>>  LaccIncOut; // local-access lanes, likewise
#ifdef VX_CFG_EXT_DXA_ENABLE
  // A proxy fence goes no further: once its hold releases it, the stage
  // answers it here a cycle later, one at a time per block.
  std::vector<SimChannel<LsuRsp>> PfRspOut;
#endif
  std::vector<SimChannel<bool>> RelReqOut;   // to DlmemRelease, which ticks later

  // drained(wid): both trackers' registered drained[wid] as the RTL stage reads them.
  using DrainedQuery = std::function<bool(uint32_t)>;

  DlmemXlate(const SimContext& ctx,
             const char* name,
             const dlmem_ref::Cfg& cfg,
             uint32_t core_id,
             uint32_t num_blocks,
             bool abort_on_oob = true,
             bool abort_on_remote = true);

  // No request held or in flight toward the stage.
  bool empty() const;

  // granted(b): the release at the head of block b may go on.
  void set_granted_query(std::function<bool(uint32_t)> query) {
    granted_ = std::move(query);
  }

  // No write of the warp held here. It retires on its way in, before the
  // trackers count it.
  bool writes_drained(uint32_t wid) const {
    return writes_.at(wid) == 0;
  }

  // Installed by the owning core: the tracker is a same-domain sibling whose
  // per-warp state the RTL reads as a wire, too wide and too frequent for a channel.
  void set_drained_query(DrainedQuery query) {
    drained_ = std::move(query);
  }

protected:
  void on_reset();
  void on_tick();

private:
  using RowPtr = std::shared_ptr<const dlmem_ref::Row>;

  uint32_t translate(LsuReq& req, const dlmem_ref::Row& row);
  bool leaves_cta(const LsuReq& req, const dlmem_ref::Row& row) const;
  void translate_async(LsuReq& req, uint32_t lane, const dlmem_ref::Xlate& x);
  static uint32_t local_access_lanes(const LsuReq& req);

  dlmem_ref::Cfg cfg_;
  uint32_t my_core_;
  uint32_t num_blocks_;
  bool abort_on_oob_;
  bool abort_on_remote_;
  std::vector<RowPtr> rows_;
  std::vector<std::deque<RowPtr>> entry_rows_;  // per block, one per request in ReqIn
  std::vector<uint32_t> writes_;  // per warp, the writes in ReqIn
  uint32_t stride_;
  DrainedQuery drained_;
  std::function<bool(uint32_t)> granted_;

  friend class SimObject<DlmemXlate>;
};

} // namespace vortex
