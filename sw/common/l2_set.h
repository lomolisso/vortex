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

// Lane and set of a line in an L2 slice, the C++ form of hw/rtl/l2/VX_l2_set.sv.
// These two files are the only ones that know the functions; everything else
// asks for the place of a line and assumes nothing about it.

#include <VX_config.h>
#include <packet_ref.h>

#include <cstdlib>

namespace l2_ref {

struct Place { uint32_t lane = 0, set = 0; };

class SetHash {
public:
  enum Func : uint32_t {
    LOW_BITS  = 0,    // of the line's number within its slice, for a slice number made of low bits
    REMAINDER = 1     // of the line address, by a primitive polynomial over GF(2)
  };
  static_assert(VX_CFG_HASH_L2_SET == LOW_BITS || VX_CFG_HASH_L2_SET == REMAINDER, "VX_CFG_HASH_L2_SET names no function");

  // `sets` of one lane, `slices` of the GPU
  SetHash(uint32_t lanes, uint32_t sets, uint32_t slices, uint32_t func = VX_CFG_HASH_L2_SET)
    : lane_bits_(packet_ref::clog2(lanes)), bits_(lane_bits_ + packet_ref::clog2(sets)), slice_bits_(packet_ref::clog2(slices)), func_(func) {
    if (func > REMAINDER || bits_ == 0 || bits_ > 12)
      std::abort();
  }

  Place operator()(uint64_t line) const {
    uint32_t i = (func_ == LOW_BITS) ? uint32_t(line >> slice_bits_) & ((1u << bits_) - 1) : remainder(line, bits_);
    return {i & ((1u << lane_bits_) - 1), i >> lane_bits_};
  }

private:
  static uint32_t remainder(uint64_t line, uint32_t degree) {
    // without their leading term, one per degree
    static const uint16_t polys[] = {0, 0x1, 0x3, 0x3, 0x3, 0x5, 0x3, 0x3, 0x1d, 0x11, 0x9, 0x5, 0x53};
    uint32_t r = 0, mask = (1u << degree) - 1;
    for (uint32_t b = packet_ref::ADDR_WIDTH; b-- > 0;) {
      bool out = (r >> (degree - 1)) & 1;
      r = ((r << 1) & mask) | ((line >> b) & 1);
      if (out)
        r ^= polys[degree];
    }
    return r;
  }

  uint32_t lane_bits_, bits_, slice_bits_, func_;
};

} // namespace l2_ref
