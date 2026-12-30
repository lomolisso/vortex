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

#include <packet_ref.h>

namespace l2_ref {

// Remainder of the line address, taken as a polynomial over GF(2), by the
// primitive polynomial of this degree.
inline uint32_t set_hash(uint64_t line, uint32_t degree) {
  static const uint16_t polys[] = {0, 0x1, 0x3, 0x3, 0x3, 0x5, 0x3, 0x3, 0x1d, 0x11, 0x9, 0x5, 0x53};
  if (degree == 0)
    return 0;
  uint32_t r = 0, mask = (1u << degree) - 1;
  for (uint32_t b = packet_ref::ADDR_WIDTH; b-- > 0;) {
    bool out = (r >> (degree - 1)) & 1;
    r = ((r << 1) & mask) | ((line >> b) & 1);
    if (out)
      r ^= polys[degree];
  }
  return r;
}

} // namespace l2_ref
