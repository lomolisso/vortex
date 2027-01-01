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

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include "traffic_stats.h"

namespace vortex {

// What an L2 that also kept the lines of the other partitions would hit: per partition one
// tag array of the partition's L2 (size, ways, replacement), fed with the lines the
// partition asks of the others. It only watches: no request waits for it.
// A read fills it. A write or an atomic of another partition drops the copy, as does an
// atomic of the own one, which executes at the line's home; an own write leaves the copy
// with the new bytes and does not allocate.
class ShadowTags {
public:
  struct Totals {
    uint64_t reads = 0, bytes = 0;                    // asked of other partitions
    uint64_t hits = 0, hit_bytes = 0;                 // of those, held here already
    uint64_t ro_hits = 0, ro_bytes = 0;               // on lines nobody wrote in the launch after they came here
    uint64_t written_hits = 0, written_bytes = 0;     // on lines written later
  };

  static constexpr uint32_t LINE    = VX_CFG_L3_LINE_SIZE;
  static constexpr uint32_t SECTOR  = VX_CFG_L3_SECTOR_SIZE;
  static constexpr uint32_t WAYS    = VX_CFG_L3_NUM_WAYS;
  static constexpr uint32_t SLICES  = VX_CFG_DRAM_CHANNELS / VX_CFG_NUM_PARTITIONS;   // of one partition
  static constexpr uint32_t SETS    = std::max<uint32_t>(VX_CFG_L3_SIZE / VX_CFG_NUM_PARTITIONS / SLICES / LINE / WAYS, 1);

  ShadowTags() : parts_(VX_CFG_NUM_PARTITIONS) {
    static_assert(VX_CFG_L3_REPL_POLICY == Cache::FIFO, "the shadow tags follow a first-in first-out L2; teach them the new policy");
    for (auto& p : parts_) {
      p.sets.resize(SLICES * SETS);
    }
  }

  void access(uint32_t partition, uint64_t place, uint32_t bytes, TrafficClass cls) {
    if (cls == TrafficClass::Other)
      return;
    const uint64_t line  = place / LINE;
    const uint32_t slice = TrafficStats::slice_of(place);
    const uint32_t set   = (slice % SLICES) * SETS + (line / VX_CFG_DRAM_CHANNELS) % SETS;
    const uint32_t home  = TrafficStats::partition_of_slice(slice);
    if (cls != TrafficClass::Read) {
      for (uint32_t p = 0; p < parts_.size(); ++p) {
        auto& hits = parts_[p].lines;
        if (auto it = hits.find(line); it != hits.end()) {
          it->second.written = true;
        }
        if (p != partition || cls == TrafficClass::Atomic) {
          if (auto* w = parts_[p].sets[set].find(line)) {
            w->sectors = 0;
          }
        }
      }
      return;
    }
    if (home == partition)
      return;
    auto& part = parts_.at(partition);
    auto& t = part.totals;
    ++t.reads;
    t.bytes += bytes;
    const uint32_t sector = 1u << ((place % LINE) / SECTOR);
    auto& s = part.sets[set];
    auto& seen = part.lines[line];
    auto* w = s.find(line);
    if (w != nullptr && (w->sectors & sector) != 0) {
      ++t.hits;
      t.hit_bytes += bytes;
      ++seen.hits;
      seen.bytes += bytes;
      return;
    }
    if (w == nullptr) {
      // an empty way first, then the oldest
      auto empty = std::find_if(s.ways.begin(), s.ways.end(), [](const Way& x) { return x.sectors == 0; });
      w = (empty != s.ways.end()) ? &*empty : &s.ways[s.next++ % WAYS];
      w->line = line;
      w->sectors = 0;
    }
    w->sectors |= sector;
  }

  // The totals of the launch that ends. The flush behind it empties the L2, so these
  // arrays start the next one empty too.
  std::vector<Totals> take() {
    std::vector<Totals> out;
    for (auto& p : parts_) {
      for (auto& [line, seen] : p.lines) {
        (seen.written ? p.totals.written_hits  : p.totals.ro_hits)  += seen.hits;
        (seen.written ? p.totals.written_bytes : p.totals.ro_bytes) += seen.bytes;
      }
      p.lines.clear();
      p.sets.assign(p.sets.size(), Set());
      out.push_back(p.totals);
      p.totals = Totals();
    }
    return out;
  }

private:
  struct Way {
    uint64_t line = 0;
    uint32_t sectors = 0;
  };
  struct Set {
    std::vector<Way> ways = std::vector<Way>(WAYS);
    uint32_t next = 0;
    Way* find(uint64_t line) {
      for (auto& w : ways) {
        if (w.sectors != 0 && w.line == line)
          return &w;
      }
      return nullptr;
    }
  };
  struct Seen {
    uint64_t hits = 0, bytes = 0;
    bool written = false;
  };
  struct Part {
    std::vector<Set> sets;
    std::unordered_map<uint64_t, Seen> lines;
    Totals totals;
  };
  std::vector<Part> parts_;
};

} // namespace vortex
