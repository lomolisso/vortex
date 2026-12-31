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

#include "l2_block.h"
#include "constants.h"
#include "hier_table.h"

using namespace vortex;

#ifdef VX_CFG_NOC_XBAR_ENABLE
L2Block::L2Block(const SimContext& ctx, const char* name, uint32_t partition_id, uint32_t block_id)
  : SimObject<L2Block>(ctx, name)
  , block_id_(block_id) {
  HIER_ROW("HIER VX_l2_block %d in VX_partition %d: %d VX_mp, %d slices\n",
           partition_id * VX_CFG_L2_BLOCKS_PER_PARTITION + block_id, partition_id, VX_CFG_MPS_PER_L2_BLOCK,
           VX_CFG_MPS_PER_L2_BLOCK * VX_CFG_LTCS_PER_MP * VX_CFG_SLICES_PER_LTC);

  char sname[100];
  for (uint32_t i = 0; i < VX_CFG_MPS_PER_L2_BLOCK; ++i) {
    const uint32_t id = block_id * VX_CFG_MPS_PER_L2_BLOCK + i;
    snprintf(sname, 100, "partition%d-mp%d", partition_id, id);
    mps_.push_back(Mp::Create(sname, partition_id, id));
  }
}
#endif
