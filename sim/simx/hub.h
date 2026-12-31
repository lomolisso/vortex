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

#include <vector>
#include "types.h"
#include "l2_ports.h"

namespace vortex {

// The way of the L2 slices to system memory and I/O, one per chip: one lane per
// slice and direction, packets of l2_ports.h (hw/rtl/VX_hub.sv). No path to
// take them is built yet.
class Hub : public SimObject<Hub> {
public:
  std::vector<SimChannel<l2_ports::MemReq>> req_in;
  std::vector<SimChannel<l2_ports::MemRsp>> rsp_out;

  Hub(const SimContext& ctx, const char* name, uint32_t lanes);

private:
  friend class SimObject<Hub>;
};

} // namespace vortex
