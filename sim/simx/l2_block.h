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
#include "mp.h"

namespace vortex {

// One L2 block of a partition: its memory partitions (hw/rtl/l2/VX_l2_block.sv).
class L2Block : public SimObject<L2Block> {
public:
  // `block_id` counts in the partition.
  L2Block(const SimContext& ctx, const char* name, uint32_t partition_id, uint32_t block_id);

  uint32_t id() const { return block_id_; }

  const Mp::Ptr& mp(uint32_t i) const { return mps_.at(i); }

  uint32_t num_mps() const { return uint32_t(mps_.size()); }

private:
  uint32_t block_id_;
  std::vector<Mp::Ptr> mps_;

  friend class SimObject<L2Block>;
};

} // namespace vortex
