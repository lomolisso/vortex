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

#include "hub.h"
#include "hier_table.h"

using namespace vortex;

Hub::Hub(const SimContext& ctx, const char* name, uint32_t lanes)
  : SimObject<Hub>(ctx, name)
  , req_in(lanes, this)
  , rsp_out(lanes, this) {
  HIER_ROW("HIER VX_hub 0 in Vortex 0: %d lanes\n", lanes);
  for (auto& lane : req_in) {
    lane.tx_callback([](const l2_ports::MemReq&, uint64_t) {
      __assert(false, "hub: a request, and no path to take it");
    });
  }
}
