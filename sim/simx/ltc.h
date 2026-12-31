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
#include "l2_ports.h"

namespace vortex {

class L2SliceUnit;

// One LTC: its L2 slices, each with its ends of the partition links and its port
// of the memory controller (hw/rtl/l2/VX_ltc.sv).
class Ltc : public SimObject<Ltc> {
public:
  // A slice's requests to system memory and I/O leave here, not on its memory
  // port: packets of l2_ports.h, each of them is answered.
  std::vector<SimChannel<l2_ports::MemReq>> hub_req_out;
  std::vector<SimChannel<l2_ports::MemRsp>> hub_rsp_in;

  // `ltc_id` counts in the partition; `credits`: request flits a slice holds.
  Ltc(const SimContext& ctx, const char* name, uint32_t partition_id, uint32_t ltc_id, uint32_t credits);

  ~Ltc();

  uint32_t id() const { return ltc_id_; }

  L2SliceUnit* slice(uint32_t i) const { return slices_.at(i).get(); }

  uint32_t num_slices() const { return uint32_t(slices_.size()); }

private:
  uint32_t ltc_id_;
  std::vector<std::shared_ptr<L2SliceUnit>> slices_;

  friend class SimObject<Ltc>;
};

} // namespace vortex
