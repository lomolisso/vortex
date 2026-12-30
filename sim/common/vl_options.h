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

#include <verilated.h>
#ifdef SAIF_OUTPUT
#include <verilated_saif_c.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include <VX_config.h>

namespace vortex {

// Options of a run, given to a Verilated model through the environment.
// ci/blackbox.sh sets them.

// RAM_STATS=<file>: every memory adds its use counters to the file when the
// model ends (hw/rtl/libs/VX_ram_stats.sv). The variable must also be set for
// the build of the model, which has no counters otherwise. To call before the
// model's first evaluation; the model's final() writes the lines.
inline void vl_ram_stats(VerilatedContext* context) {
  auto file = std::getenv("RAM_STATS");
#ifndef RAM_STATS
  (void)context;
  if (file != nullptr && *file != '\0') {
    std::fprintf(stderr, "RAM_STATS: this simulator was built without use counters; build it with RAM_STATS set\n");
    std::exit(1);
  }
#else
  if (file == nullptr || *file == '\0') {
    // the model asks for the option, and Verilator stops when no arguments were given
    const char* argv[] = {"sim"};
    context->commandArgs(1, argv);
    return;
  }
  // a process may open the device more than once
  static bool started = false;
  if (!started) {
    started = true;
    if (auto fd = std::fopen(file, "w")) {
      std::fclose(fd);
    } else {
      std::fprintf(stderr, "RAM_STATS: cannot write %s\n", file);
      std::exit(1);
    }
  }
  auto arg = std::string("+ram_stats=") + file;
  const char* argv[] = {"sim", arg.c_str()};
  context->commandArgs(2, argv);
#endif
}

#ifdef SAIF_OUTPUT
// Switching activity of one block over a window of cycles.
//
//   SAIF_FILE    output, trace.saif
//   SAIF_BLOCK   instance path from TOP, everything below it included; all blocks
//   SAIF_START   first cycle, counted from the start of the simulation; 0
//   SAIF_STOP    first cycle after the window; the end of the run
//
// Times in the file start at 0 with the window and are in ps of the SM clock.
class SaifTrace {
public:
  template <typename Model>
  SaifTrace(VerilatedContext* context, Model* model, uint64_t start, uint64_t stop)
    : start_(cycles("SAIF_START", start))
    , stop_(cycles("SAIF_STOP", stop)) {
    context->traceEverOn(true);
    model->trace(&saif_, 99);
    saif_.set_time_unit("1ps");
    saif_.set_time_resolution("1ps");
    auto block = std::getenv("SAIF_BLOCK");
    if (block && *block) {
      saif_.dumpvars(999, block);
    }
  }

  // After each evaluation; there are two per cycle.
  void dump(uint64_t timestamp) {
    if (timestamp < start_ || done_)
      return;
    if (!saif_.isOpen()) {
      auto file = std::getenv("SAIF_FILE");
      saif_.open(file ? file : "trace.saif");
    }
    // the evaluation at stop_ ends the last cycle
    saif_.dump(uint64_t((timestamp - start_) * HALF_PERIOD_PS));
    if (timestamp >= stop_) {
      this->close();
    }
  }

  void close() {
    if (saif_.isOpen()) {
      saif_.close();
    }
    done_ = true;
  }

private:
  static constexpr uint64_t HALF_PERIOD_PS = (500000 + VX_CFG_SM_CLOCK_MHZ / 2) / VX_CFG_SM_CLOCK_MHZ;

  static uint64_t cycles(const char* name, uint64_t otherwise) {
    auto text = std::getenv(name);
    return (text && *text) ? 2 * std::strtoull(text, nullptr, 0) : otherwise;
  }

  VerilatedSaifC saif_;
  uint64_t start_;
  uint64_t stop_;
  bool     done_ = false;
};
#endif

}
