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

// The SM L1's replacement LFSR, shared by the slot golden (l1_slot_ref.h).

#include <cstdint>

namespace vortex {
namespace l1_ref {

// 16-bit Galois LFSR, x^16 + x^14 + x^13 + x^11 + 1, one per bank.
constexpr uint32_t L1_LFSR_SEED = 0xACE1;
constexpr uint32_t L1_LFSR_TAPS = 0xB400;

struct L1Lfsr {
  uint32_t s = L1_LFSR_SEED;
  uint32_t next() {
    uint32_t lsb = s & 1;
    s >>= 1;
    if (lsb)
      s ^= L1_LFSR_TAPS;
    return s;
  }
};

} // namespace l1_ref
} // namespace vortex
