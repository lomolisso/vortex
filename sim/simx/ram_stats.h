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

#include <simobject.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace vortex {

// Use counters of one memory, the SimX side of hw/rtl/libs/VX_ram_stats.sv: with
// RAM_STATS=<file> each bank gives one line of the same form when the processor ends,
// and hw/scripts/ram_stats.py puts the two models side by side. Without the variable
// every call returns at once.
//
// `kind` is the name the table groups by; ram_stats.py maps the RTL instances to it.
// `unit` says which memory of that kind. An access is counted where the model performs
// it, per bank and cycle, and never for an attempt that has to retry. The counts run
// over all launches of the program.
class RamStats {
public:
  struct Shape {
    uint32_t    banks;
    uint32_t    words;
    uint32_t    width;       // bits
    uint32_t    mask_bits;   // write enables per word
    const char* ports    = "1R1W";
    uint32_t    latency  = 1;
    uint32_t    interval = 1;
    bool        synchronous = true;

    // the rule of RAM_IS_LARGE (VX_platform.vh): a smaller memory is built of flip-flops
    bool sram() const { return synchronous && words >= 64 && words * uint64_t(width) >= 2048; }
  };

  RamStats() = default;

  RamStats(const std::string& kind, const std::string& unit, const Shape& shape) {
    if (file() == nullptr)
      return;
    data_ = std::make_shared<Data>(Data{kind + "/" + unit, shape, std::vector<Bank>(shape.banks)});
    // a program that leaks a reference to the device never destroys the processor
    static bool once = false;
    if (!once) {
      once = true;
      all();
      std::atexit(finish);
    }
    all().push_back(data_);
  }

  explicit operator bool() const { return data_ != nullptr; }

  void read(uint32_t bank) {
    if (data_ == nullptr)
      return;
    auto& b = data_->bank.at(bank);
    ++b.reads;
    touch(b);
  }

  // `bits` are the bits written, after the mask.
  void write(uint32_t bank, uint64_t bits) {
    if (data_ == nullptr)
      return;
    auto& b = data_->bank.at(bank);
    ++b.writes;
    b.wbits += bits;
    touch(b);
  }

  // The part of an object's name that says where it is: "cluster0-socket1-core0"
  // of "cluster0-socket1-core0-sm_l1".
  static std::string place(const std::string& name) {
    return name.substr(0, name.rfind('-'));
  }

  // Before the platform's clock returns to 0 for a launch.
  static void launch() {
    before() += SimPlatform::instance().cycles();
  }

  // Writes the file and forgets the memories.
  static void finish() {
    if (file() == nullptr || all().empty())
      return;
    static bool started = false;   // a process may open the device more than once
    auto fd = std::fopen(file(), started ? "a" : "w");
    if (fd == nullptr) {
      std::fprintf(stderr, "RAM_STATS: cannot write %s\n", file());
      std::exit(1);
    }
    started = true;
    launch();
    for (auto& d : all()) {
      auto& s = d->shape;
      for (uint32_t i = 0; i < s.banks; ++i) {
        auto& b = d->bank.at(i);
        std::fprintf(fd, "@%s\t%u\t%u\t%u\t%u\t%u\t%s\t%u\t%u\t%s\t%lu\t%lu\t%lu\t%lu\t%lu\t%lu\n",
          d->name.c_str(), i, s.banks, s.words, s.width, s.mask_bits, s.ports, s.latency, s.interval,
          s.sram() ? "sram" : "flops", (unsigned long)before(), (unsigned long)b.reads,
          (unsigned long)b.writes, (unsigned long)b.enabled, (unsigned long)b.wbits,
          (unsigned long)(b.reads + b.writes - b.enabled));
      }
    }
    std::fclose(fd);
    all().clear();
    before() = 0;
  }

private:
  struct Bank {
    uint64_t reads = 0, writes = 0, enabled = 0, wbits = 0;
    uint64_t last = ~uint64_t(0);
  };
  struct Data {
    std::string       name;
    Shape             shape;
    std::vector<Bank> bank;
  };

  static const char* file() {
    static const char* f = [] {
      auto e = std::getenv("RAM_STATS");
      return (e && *e) ? e : nullptr;
    }();
    return f;
  }

  static std::vector<std::shared_ptr<Data>>& all() {
    static std::vector<std::shared_ptr<Data>> list;
    return list;
  }

  static uint64_t& before() {
    static uint64_t cycles = 0;
    return cycles;
  }

  static void touch(Bank& b) {
    uint64_t now = before() + SimPlatform::instance().cycles();
    if (b.last != now) {
      b.last = now;
      ++b.enabled;
    }
  }

  std::shared_ptr<Data> data_;
};

} // namespace vortex
