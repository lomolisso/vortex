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

// Sub-bank of a row of the SM array, the C++ form of hw/rtl/mem/VX_sm_sram_sub.sv.
// These two files are the only ones that know the functions; VX_CFG_HASH_SM_SRAM_SUB picks one.

#include <cstdint>
#include <cstdlib>

namespace vortex {
namespace sm_sram_sub {

class SubBank {
public:
  enum Func : uint32_t {
    LOW_BITS = 0,
    XOR_FOLD = 1    // bit i is the XOR of row bits i, i + b, i + 2b, ... with b the number of sub-bank bits
  };

  SubBank(uint32_t sub_banks, uint32_t rows, uint32_t func)
    : sub_banks_(sub_banks), bits_(0), rows_(rows), func_(func) {
    while ((1u << bits_) < sub_banks)
      ++bits_;
    if ((1u << bits_) != sub_banks || (rows & (rows - 1)) != 0 || rows < sub_banks || func > XOR_FOLD)
      std::abort();
  }

  uint32_t operator()(uint32_t row) const {
    uint32_t s = row;
    if (func_ == XOR_FOLD && bits_ != 0) {
      for (uint32_t r = row >> bits_; r != 0; r >>= bits_)
        s ^= r;
    }
    return s & (sub_banks_ - 1);
  }

  // The row inside the sub-bank: with the sub-bank it names the row, whatever the function.
  uint32_t index(uint32_t row) const { return row >> bits_; }

  uint32_t sub_banks() const { return sub_banks_; }
  uint32_t rows() const { return rows_ >> bits_; }

private:
  uint32_t sub_banks_, bits_, rows_, func_;
};

} // namespace sm_sram_sub
} // namespace vortex
