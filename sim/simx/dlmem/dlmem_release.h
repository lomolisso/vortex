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
#include <memory>
#include <vector>
#include "types.h"
#include "dsm_release_ref.h"

namespace vortex {

// Stores into other SMs that a target reports as performed (VX_dlmem_acks).
struct DsmAck {
  uint32_t phase;
  uint32_t count;
};

// VX_dlmem_release: counts the SM's unacknowledged stores into other SMs and
// makes its releases wait for them. The requesters are the LSU blocks, each
// with one release at a time at the head of its translation stage, and the
// warps that leave their slot. Everything it tells is registered: this object
// must tick after the egress, the translation and the SFU, which read it.
class DlmemRelease : public SimObject<DlmemRelease> {
public:
  using Ptr = std::shared_ptr<DlmemRelease>;

  SimChannel<uint32_t> SentIn;              // a store left the egress; its warp
  SimChannel<DsmAck>   AckIn;
  std::vector<SimChannel<bool>> ReqIn;      // per block and waiting cycle; true: it goes on
  SimChannel<uint32_t> ExitIn;              // per waiting cycle, a warp not yet clean

  DlmemRelease(const SimContext& ctx, const char* name, uint32_t num_blocks, uint32_t num_warps)
    : SimObject<DlmemRelease>(ctx, name)
    , SentIn(this)
    , AckIn(this)
    , ReqIn(num_blocks, SimChannel<bool>(this))
    , ExitIn(this)
    , ref_(num_blocks, num_warps) {
    __assert(num_blocks < 32, "too many LSU blocks for the release requests");
  }

  uint32_t phase() const { return ref_.phase(); }
  bool granted(uint32_t b) const { return ref_.granted(b); }
  bool warp_clean(uint32_t wid) const { return ref_.warp_clean(wid); }
  bool empty() const { return ref_.idle() && SentIn.size() == 0; }

protected:
  void on_reset() { ref_.reset(); }

  void on_tick() {
    dsm_ref::ReleaseRef::In in;
    for (uint32_t b = 0; b < ReqIn.size(); ++b) {
      if (ReqIn.at(b).empty())
        continue;
      in.request |= 1u << b;
      in.leave   |= uint32_t(ReqIn.at(b).peek()) << b;
      ReqIn.at(b).pop();
    }
    if (!ExitIn.empty()) {
      in.exiting = true;
      ExitIn.pop();
    }
    if (!SentIn.empty()) {
      in.sent = true;
      in.sent_warp = SentIn.peek();
      SentIn.pop();
    }
    if (!AckIn.empty()) {
      in.ack = true;
      in.ack_phase = AckIn.peek().phase;
      in.ack_count = AckIn.peek().count;
      AckIn.pop();
    }
    const uint32_t phase = ref_.phase();
    const bool ok = ref_.eval(in);
    __assert(ok, this->name() << ": more stores acknowledged than sent");
    if (ref_.phase() != phase)
      DT(3, this->name() << " release waits for " << ref_.count(phase) << " stores of phase " << phase);
    // A release that waits asks again every cycle.
    if (ref_.idle())
      this->tick_sleep();
  }

private:
  dsm_ref::ReleaseRef ref_;

  friend class SimObject<DlmemRelease>;
};

} // namespace vortex
