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

#include <algorithm>
#include "types.h"
#include "mem_block_pool.h"
#include "noc_mem_bus.h"

namespace vortex {

// A request of noc_mem_bus.h as SimX's memory port takes it, still with its address.
inline MemReq to_mem_req(const MemBusReq& r) {
  MemReq req(r.write ? MemOp::ST : MemOp::LD, r.addr);
  req.tag      = r.tag;
  req.uuid     = r.trace;
  req.flags.io = r.io;
  if (r.write) {
    req.data = make_mem_block();
    std::copy_n(r.data.begin(), VX_CFG_MEM_BLOCK_SIZE, req.data->begin());
    for (uint32_t b = 0; b < VX_CFG_MEM_BLOCK_SIZE; ++b)
      req.byteen |= uint64_t(r.bytes[b]) << b;
  }
  return req;
}

} // namespace vortex
