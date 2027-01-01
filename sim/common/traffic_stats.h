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

#include <VX_config.h>
#include <vx_dram_map.h>
#include <vx_hash.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace vortex {

// Accesses and bytes at every level of the memory system, one definition for both
// models: SimX calls this from its channels, the RTL from hw/rtl/libs/VX_traffic_*.sv
// through DPI. With TRAFFIC_STATS=<file> the rows go to that file, launch by launch;
// hw/scripts/traffic_stats.py prints them. docs/traffic_counters.md says what counts
// at each level, and when.
enum class TrafficClass : uint32_t { Read, Write, Atomic, Other };

class TrafficStats {
public:
  static constexpr uint32_t CLASSES = 4;
  static constexpr uint32_t SECTOR  = VX_CFG_DCACHE_SECTOR_SIZE;
  static constexpr uint32_t WINDOW  = 64;   // cycles, for the steady rates

  static bool on() { return file() != nullptr; }

  // One counted interface. `place` names the unit and, by its "cluster<n>", the
  // requesting partition ("" for a unit that serves all of them). "partition<n>" is a
  // unit of the memory side, whose packets name their requester (add_packet).
  static uint32_t open(const std::string& level, const std::string& client, const std::string& place) {
    auto& s = self();
    if (s.units.empty()) {
      // a program that leaks a reference to the device never destroys the processor
      static bool once = false;
      if (!once) {
        once = true;
        std::atexit(finish);
      }
    }
    auto u = std::make_unique<Unit>();
    u->level     = level;
    u->client    = client;
    u->place     = place;
    u->partition = partition_of(place);
    u->homed     = (level != "sm_mem") && (level != "sm2sm");
    u->placed    = (level == "l2") || (level == "dram");
    u->port      = (level == "sm_port");
    s.units.push_back(std::move(u));
    return uint32_t(s.units.size() - 1);
  }

  // An access of lanes or of one array row: the enabled bytes.
  static void add_bytes(uint32_t unit, uint64_t cycle, TrafficClass cls, uint32_t bytes) {
    count(unit, cycle, cls, bytes, bytes);
  }

  // An access of one line, block or part of it, `size` bytes with their enables;
  // returns the bytes counted.
  static uint32_t add_line(uint32_t unit, uint64_t cycle, TrafficClass cls, uint64_t addr,
                       const uint32_t* byteen, uint32_t size) {
    auto& u = *self().units.at(unit);
    uint32_t slice = u.homed ? slice_of(u.placed ? addr : vx_hash_place(addr)) : 0;
    return add(unit, cycle, cls, byteen, size, slice, u.partition >= 0 && partition_of_slice(slice) != uint32_t(u.partition));
  }

  // The same for a packet, which names the slice it goes to (counted over the GPU) and
  // who sent it: `away` if that is another partition than the line's home.
  static uint32_t add_packet(uint32_t unit, uint64_t cycle, TrafficClass cls, const uint32_t* byteen,
                             uint32_t size, uint32_t slice, bool away) {
    return add(unit, cycle, cls, byteen, size, slice, away);
  }

  // The address of a launch's arguments arrives. The copy engine then reads them
  // at once, before the start: from here on the traffic belongs to that launch.
  static void arguments(uint64_t cycle) {
    if (on() && !self().running) {
      next_launch(cycle);
      self().early = true;
    }
  }

  // A launch starts at `cycle` of the caller's clock; what follows its end (the
  // write-back of the caches) is kept apart.
  static void begin(uint64_t cycle) {
    if (on()) {
      auto& s = self();
      if (!s.early) {
        next_launch(cycle);
      }
      s.early = false;
      s.start = cycle;
    }
  }

  static void end(uint64_t cycle) {
    if (on() && self().running) {
      auto& s = self();
      std::fprintf(out(), "launch\t%u\t%lu\n", s.launch, (unsigned long)(cycle - s.start));
      flush();
      s.running = false;
      s.start = cycle;
    }
  }

  // A row of the caller's own about the launch, before its end().
  static void row(const char* kind, uint32_t unit, std::initializer_list<uint64_t> values) {
    std::fprintf(out(), "%s\t%u\t%u", kind, self().launch, unit);
    for (auto v : values) {
      std::fprintf(out(), "\t%lu", (unsigned long)v);
    }
    std::fprintf(out(), "\n");
  }

  // The device is closed: its units are gone.
  static void finish() {
    if (on()) {
      flush();
      self().units.clear();
      if (self().fd != nullptr) {
        std::fclose(self().fd);
        self().fd = nullptr;
      }
    }
  }

  // The clock of a model that has no other way to give it.
  static uint64_t& clock() {
    static uint64_t cycle = 0;
    return cycle;
  }

  // The slice of a place in memory (vx_hash_place), over the GPU.
  static uint32_t slice_of(uint64_t place) {
    return vx_dram_channel(place, log2_of(VX_CFG_DRAM_LINE_BYTES), log2_of(VX_CFG_DRAM_CHANNELS));
  }
  static uint32_t partition_of_slice(uint32_t slice) {
    return slice * VX_CFG_NUM_PARTITIONS / VX_CFG_DRAM_CHANNELS;
  }

private:
  struct Count {
    uint64_t accesses = 0, bytes = 0, wire = 0, other = 0;
    std::vector<uint64_t> window;
    std::vector<uint64_t> channel;  // DRAM: `wire` by the channel of the address
  };

  struct Unit {
    std::string level, client, place;
    int   partition = -1;
    bool  homed = false;
    bool  placed = false;  // behind the hash: its addresses are places already
    bool  port  = false;
    Count count[CLASSES];
    std::vector<uint64_t> slice = std::vector<uint64_t>(VX_CFG_DRAM_CHANNELS, 0);
  };

  struct State {
    std::vector<std::unique_ptr<Unit>> units;
    uint32_t   launch  = 0;
    bool       running = false;
    bool       early   = false;   // its arguments are there, but it has not started
    uint64_t   start   = 0;
    std::FILE* fd      = nullptr;
  };

  static State& self() {
    static State s;
    return s;
  }

  static const char* file() {
    static const char* f = [] {
      auto e = std::getenv("TRAFFIC_STATS");
      return (e && *e) ? e : nullptr;
    }();
    return f;
  }

  static void next_launch(uint64_t cycle) {
    flush();
    auto& s = self();
    ++s.launch;
    s.running = true;
    s.start = cycle;
  }

  static const char* name(uint32_t cls) {
    static const char* const names[CLASSES] = {"read", "write", "atomic", "other"};
    return names[cls];
  }

  static constexpr uint32_t log2_of(uint32_t x) {
    uint32_t n = 0;
    while ((1u << n) < x) ++n;
    return n;
  }

  static int partition_of(const std::string& place) {
    if (place.rfind("partition", 0) == 0)
      return std::atoi(place.c_str() + 9);
    if (place.rfind("cluster", 0) != 0)
      return -1;
    return std::atoi(place.c_str() + 7) / VX_CFG_GPCS_PER_PARTITION;
  }

  static Unit& count(uint32_t unit, uint64_t cycle, TrafficClass cls, uint32_t bytes, uint32_t wire) {
    auto& s = self();
    auto& u = *s.units.at(unit);
    auto& c = u.count[uint32_t(cls)];
    ++c.accesses;
    c.bytes += bytes;
    c.wire  += wire;
    if (s.running && bytes != 0) {
      uint64_t w = (cycle - s.start) / WINDOW;
      if (w >= c.window.size()) {
        c.window.resize(w + 1, 0);
      }
      c.window[w] += bytes;
    }
    return u;
  }

  static uint32_t add(uint32_t unit, uint64_t cycle, TrafficClass cls, const uint32_t* byteen,
                      uint32_t size, uint32_t slice, bool away) {
    uint32_t enabled = 0, touched = 0, full = 0;
    for (uint32_t s = 0; s < size / SECTOR; ++s) {
      uint32_t n = 0;
      for (uint32_t b = s * SECTOR; b < (s + 1) * SECTOR; ++b) {
        n += (byteen[b / 32] >> (b % 32)) & 1;
      }
      enabled += n;
      touched += (n != 0);
      full    += (n == SECTOR);
    }
    uint32_t bytes = 0;
    switch (cls) {
    // a read moves whole sectors; one without enables asks for all of them
    case TrafficClass::Read:   bytes = (touched ? touched * SECTOR : size); break;
    case TrafficClass::Write:
    case TrafficClass::Atomic: bytes = enabled; break;
    case TrafficClass::Other:  break;
    }
    uint32_t wire;
    if (self().units.at(unit)->port) {
      // the request's flits on the SM's link
      wire = SECTOR * ((cls == TrafficClass::Write) ? std::max<uint32_t>(touched + (touched != full), 1) : 1);
    } else {
      wire = (cls == TrafficClass::Other) ? 0 : (cls == TrafficClass::Read) ? bytes : touched * SECTOR;
    }
    auto& u = count(unit, cycle, cls, bytes, wire);
    if (u.homed) {
      u.slice.at(slice) += bytes;
      if (u.level == "dram") {
        auto& c = u.count[uint32_t(cls)];
        c.channel.resize(VX_CFG_DRAM_CHANNELS, 0);
        c.channel.at(slice) += wire;
      }
      if (away) {
        u.count[uint32_t(cls)].other += bytes;
      }
    }
    return bytes;
  }

  static std::FILE* out() {
    auto& s = self();
    if (s.fd == nullptr) {
      static bool started = false;   // a process may open the device more than once
      s.fd = std::fopen(file(), started ? "a" : "w");
      if (s.fd == nullptr) {
        std::fprintf(stderr, "TRAFFIC_STATS: cannot write %s\n", file());
        std::exit(1);
      }
      if (!started) {
        shape(s.fd);
      }
      started = true;
    }
    return s.fd;
  }

  // The widths and counts of the design, from which a reader derives what a level can carry.
  static void shape(std::FILE* fd) {
    #define TRAFFIC_SHAPE(x) std::fprintf(fd, "shape\t%s\t%lu\n", #x, (unsigned long)(VX_CFG_##x))
    TRAFFIC_SHAPE(NUM_PARTITIONS);
    TRAFFIC_SHAPE(GPCS_PER_PARTITION);
    TRAFFIC_SHAPE(NUM_SMS);
    TRAFFIC_SHAPE(SOCKET_SIZE);
    TRAFFIC_SHAPE(NUM_WARPS);
    TRAFFIC_SHAPE(NUM_THREADS);
    TRAFFIC_SHAPE(NUM_LSU_LANES);
    TRAFFIC_SHAPE(SM_DATAPATH_BYTES);
    TRAFFIC_SHAPE(SM_EGRESS_BYTES);
    TRAFFIC_SHAPE(SM_INGRESS_BYTES);
    TRAFFIC_SHAPE(SM2SM_FLIT_BYTES);
    TRAFFIC_SHAPE(DCACHE_SECTOR_SIZE);
    TRAFFIC_SHAPE(NUM_SLICES);
    TRAFFIC_SHAPE(L3_SECTOR_SIZE);
    TRAFFIC_SHAPE(L3_SIZE);
    TRAFFIC_SHAPE(DRAM_CHANNELS);
    TRAFFIC_SHAPE(DRAM_CHANNEL_BITS);
    TRAFFIC_SHAPE(DRAM_DATA_RATE_MTS);
    TRAFFIC_SHAPE(SM_CLOCK_MHZ);
    TRAFFIC_SHAPE(HASH_HOME);
    TRAFFIC_SHAPE(HASH_SLICE);
    TRAFFIC_SHAPE(HASH_L2_SET);
    TRAFFIC_SHAPE(HASH_L1_SET);
    TRAFFIC_SHAPE(HASH_DRAM_BANK);
    TRAFFIC_SHAPE(HASH_GRANULE);
    TRAFFIC_SHAPE(HASH_SEED);
  #ifdef VX_CFG_NOC_XBAR_ENABLE
    TRAFFIC_SHAPE(NOC_XBAR_ENABLED);
    TRAFFIC_SHAPE(L2_SECTOR_SIZE);
    TRAFFIC_SHAPE(CPCS_PER_GPC);
    TRAFFIC_SHAPE(MPS_PER_PARTITION);
    TRAFFIC_SHAPE(NOC_LANES);
    TRAFFIC_SHAPE(NOC_LINK_SER);
    TRAFFIC_SHAPE(NOC_LINK_CLK_DIV);
    TRAFFIC_SHAPE(NOC_LINK_CLK_MUL);
  #endif
    #undef TRAFFIC_SHAPE
  }

  // Cycle at which `target` bytes had passed, linear inside a window.
  static double reached(const std::vector<uint64_t>& window, double target) {
    double sum = 0;
    for (size_t w = 0; w < window.size(); ++w) {
      if (sum + window[w] >= target && window[w] != 0) {
        return WINDOW * (w + (target - sum) / window[w]);
      }
      sum += window[w];
    }
    return double(WINDOW) * window.size();
  }

  // Writes the counts since the last call and clears them.
  static void flush() {
    auto& s = self();
    const char* phase = s.running ? "run" : "after";
    std::map<std::tuple<std::string, std::string, uint32_t>, std::vector<uint64_t>> windows;
    std::map<std::string, std::vector<uint64_t>> slices;
    std::map<std::string, bool> levels;
    for (auto& p : s.units) {
      auto& u = *p;
      levels[u.level] = true;
      for (uint32_t k = 0; k < CLASSES; ++k) {
        auto& c = u.count[k];
        if (c.accesses != 0) {
          char other[24] = "-";
          if (u.homed && u.partition >= 0) {
            std::snprintf(other, sizeof(other), "%lu", (unsigned long)c.other);
          }
          std::fprintf(out(), "count\t%u\t%s\t%s\t%s\t%s\t%s\t%lu\t%lu\t%lu\t%s\n", s.launch, phase,
            u.level.c_str(), u.client.c_str(), u.place.c_str(), name(k), (unsigned long)c.accesses,
            (unsigned long)c.bytes, (unsigned long)c.wire, other);
        }
        for (size_t i = 0; i < c.channel.size(); ++i) {
          if (c.channel[i] != 0) {
            std::fprintf(out(), "channel\t%u\t%s\t%zu\t%s\t%lu\n", s.launch, phase, i, name(k), (unsigned long)c.channel[i]);
          }
        }
        auto& sum = windows[{u.level, u.client, k}];
        if (sum.size() < c.window.size()) {
          sum.resize(c.window.size(), 0);
        }
        for (size_t w = 0; w < c.window.size(); ++w) {
          sum[w] += c.window[w];
        }
        c = Count();
      }
      if (u.homed) {
        auto& sum = slices[u.level];
        sum.resize(u.slice.size(), 0);
        for (size_t i = 0; i < u.slice.size(); ++i) {
          sum[i] += u.slice[i];
          u.slice[i] = 0;
        }
      }
    }
    for (auto& [key, window] : windows) {
      uint64_t bytes = 0;
      for (auto b : window) bytes += b;
      if (bytes == 0)
        continue;
      const double from = reached(window, 0.3 * bytes), mid = reached(window, 0.55 * bytes), to = reached(window, 0.8 * bytes);
      auto rate = [&](double share, double cycles) { return cycles > 0 ? share * bytes / cycles : 0.0; };
      std::fprintf(out(), "rate\t%u\t%s\t%s\t%s\t%lu\t%.0f\t%.4f\t%.4f\t%.4f\n", s.launch,
        std::get<0>(key).c_str(), std::get<1>(key).c_str(), name(std::get<2>(key)),
        (unsigned long)bytes, to - from, rate(0.5, to - from), rate(0.25, mid - from), rate(0.25, to - mid));
    }
    for (auto& [level, sum] : slices) {
      uint64_t bytes = 0, busiest = 0;
      for (auto b : sum) {
        bytes += b;
        busiest = std::max(busiest, b);
      }
      if (bytes != 0) {
        std::fprintf(out(), "slice\t%u\t%s\t%s\t%lu\t%.1f\n", s.launch, phase, level.c_str(),
          (unsigned long)busiest, double(bytes) / sum.size());
      }
    }
    if (s.launch == 0) {
      // which levels this build counts at all
      for (auto& l : levels) {
        std::fprintf(out(), "level\t%s\n", l.first.c_str());
      }
    }
  }
};

} // namespace vortex
