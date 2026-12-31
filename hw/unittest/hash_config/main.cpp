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

// The place of a line in memory as this build is configured: address width, granule and seed
// included, which hw/unittest/hash keeps fixed. RTL and C++ agree; every line of the whole address
// range has a place inside the range, and no two the same.

#include "VVX_hash_config_top.h"
#include <vx_hash.h>
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <random>
#include <vector>

static constexpr uint32_t LINES = VX_CFG_MEM_ADDR_WIDTH - 7; // line address bits
static constexpr uint32_t SELECTS = vx_hash_log2(VX_CFG_NUM_SLICES);

static int errors = 0;
static void wrong(const char* what, uint64_t in, uint64_t got, uint64_t want) {
  if (got != want && errors++ < 10)
    std::printf("error: %s: 0x%" PRIx64 " gives 0x%" PRIx64 ", expected 0x%" PRIx64 "\n", what, in, got, want);
}

static VVX_hash_config_top top;

static uint64_t rtl(uint64_t addr, uint64_t place, bool back) {
  top.addr = addr;
  top.place_in = place;
  top.eval();
  const uint64_t* out = reinterpret_cast<const uint64_t*>(back ? &top.unplace : &top.place);
  for (uint32_t i = 0; i < 2; ++i) // narrower buses keep their offset in the line
    wrong(back ? "narrow address of a place" : "narrow place", back ? place : addr, out[i],
          out[2] | ((back ? place : addr) & (127 & ~((32ull << i) - 1))));
  return out[2];
}

int main() {
  std::mt19937_64 rnd(3);
  const uint64_t range = 1ull << LINES;

  std::vector<uint64_t> lines;
  for (uint64_t i = 0; i < 1 << 14; ++i) {
    lines.push_back(i);
    lines.push_back(range - 1 - i);          // the top of the range
    lines.push_back(rnd() & (range - 1));
  }
  for (uint32_t b = 0; b < LINES; ++b)
    for (uint32_t c = 0; c < LINES; ++c)
      lines.push_back(1ull << b | 1ull << c);
  for (uint64_t l : lines) {
    const uint64_t place = rtl(l << 7, 0, false);
    wrong("place, C++", l << 7, vx_hash_place(l << 7), place);
    wrong("place beyond the memory", l << 7, vx_hash_place(l << 7) >> VX_CFG_MEM_ADDR_WIDTH, 0);
    wrong("address of the place", place, rtl(0, place, true), l << 7);
    wrong("address of the place, C++", place, vx_hash_unplace(vx_hash_place(l << 7) + 77), (l << 7) + 77);
  }

  // Whole blocks, the last one of the range among them: 2^16 lines have 2^16 places. With the rule
  // (linear) and any block size, the places of the single address bits must also be independent,
  // which proves it for the whole range.
  for (uint32_t k = 0; k < 24; ++k) {
    const uint64_t base = (k == 0 ? 0 : k == 1 ? range - 1 : rnd() & (range - 1)) & ~0xffffull;
    std::vector<uint64_t> places;
    for (uint64_t i = 0; i < 1 << 16; ++i)
      places.push_back(rtl((base + i) << 7, 0, false));
    std::sort(places.begin(), places.end());
    wrong("lines of a block that share a place", base, places.end() - std::unique(places.begin(), places.end()), 0);
  }
  if (VX_CFG_HASH_HOME < 2 && VX_CFG_HASH_SLICE < 2) {
    uint64_t rows[64] = {};
    uint32_t rank = 0;
    for (uint32_t b = 0; b < LINES; ++b) {
      uint64_t v = rtl(1ull << (b + 7), 0, false) >> 7;
      for (uint32_t i = LINES; i-- > 0;) {
        if (!((v >> i) & 1))
          continue;
        if (rows[i] == 0) {
          rows[i] = v;
          ++rank;
          break;
        }
        v ^= rows[i];
      }
    }
    wrong("independent address bits", 0, rank, LINES);
  }

  // The home of the H100's table, worked out by hand from its first mask 0x1cbd6ab000 (two
  // partitions, complemented): one bit of the mask gives 0, two give 1, none gives 1.
  if (VX_CFG_HASH_HOME == 2 && VX_CFG_NUM_PARTITIONS == 2) {
    const struct { uint64_t addr; uint32_t home; } hand[] = {
      {0x0, 1}, {0x1000, 0}, {0x2000, 0}, {0x3000, 1}, {0x4000, 1}, {0x8000, 0}, {0xb000, 0}, {0x80000, 0}, {0x100000, 1}};
    for (auto& h : hand)
      wrong("home of the H100", h.addr, (rtl(h.addr, 0, false) >> (7 + SELECTS - 1)) & 1, h.home);
  }

  std::printf("%u partitions, %u slices, home %u, slice %u, granule 2^%u, seed %u, %u address bits: %d errors\n",
              VX_CFG_NUM_PARTITIONS, VX_CFG_NUM_SLICES, VX_CFG_HASH_HOME, VX_CFG_HASH_SLICE,
              vx_hash_log2(VX_CFG_HASH_GRANULE), VX_CFG_HASH_SEED, VX_CFG_MEM_ADDR_WIDTH, errors);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors != 0;
}
