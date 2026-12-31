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

#include <memory>
#include <vector>
#include "types.h"

namespace vortex {

class NocL2Bank;

// One LTC: its L2 slices and their memory controller's ports (hw/rtl/VX_ltc.sv).
class Ltc : public SimObject<Ltc> {
public:
  // A slice's request to system memory or I/O leaves here, not on its memory
  // port; today's slice sends everything to memory.
  std::vector<SimChannel<MemReq>> hub_req_out;
  std::vector<SimChannel<MemRsp>> hub_rsp_in;

  // `ltc_id` counts in the partition; `credits`: request flits a slice holds.
  Ltc(const SimContext& ctx, const char* name, uint32_t partition_id, uint32_t ltc_id, uint32_t credits);

  ~Ltc();

  uint32_t id() const { return ltc_id_; }

  NocL2Bank* slice(uint32_t i) const { return slices_.at(i).get(); }

  uint32_t num_slices() const { return uint32_t(slices_.size()); }

private:
  uint32_t ltc_id_;
  std::vector<std::unique_ptr<NocL2Bank>> slices_;

  friend class SimObject<Ltc>;
};

} // namespace vortex
