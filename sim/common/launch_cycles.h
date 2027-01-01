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

#include <cstdint>
#include <cstdio>
#include <vector>

namespace vortex {

// Cycles from the start of each launch until the GPU is idle again, for both
// simulators. `PERF: instrs=, cycles=` is the largest cycle counter of any SM;
// an SM's counter stands still while the SM is idle, so launches that run on
// different SMs are not added up there.
class LaunchCycles {
public:
  static void add(uint64_t cycles) {
    self().each_.push_back(cycles);
  }

private:
  std::vector<uint64_t> each_;

  static LaunchCycles& self() {
    static LaunchCycles s;
    return s;
  }

  // At the end of the program: a device that is never closed counts too.
  ~LaunchCycles() {
    uint64_t total = 0;
    for (auto c : each_) {
      total += c;
    }
    std::printf("PERF: launches=%zu, busy cycles=%lu, each:", each_.size(), (unsigned long)total);
    for (auto c : each_) {
      std::printf(" %lu", (unsigned long)c);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
};

}
