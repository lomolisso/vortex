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

// The address functions: RTL (hw/rtl/hash) = C++ (sw/common/vx_hash.h) = model (hw/hash_golden) for
// one pair of home and slice functions on every memory tree and for all set and bank functions;
// every line has a place of its own and comes back from it. Prints how evenly rows and strides load
// the slices.

#include "VVX_hash_top.h"
#include <vx_hash.h>
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef HASH_HOME
#define HASH_HOME 1
#endif
#ifndef HASH_SLICE
#define HASH_SLICE 1
#endif

static constexpr uint32_t SHAPES = 64, KINDS = 3, SET_BITS = 13;

// Element i of a packed array port
template <typename T, typename P>
static T element(const P& port, size_t i) {
  T x;
  std::memcpy(&x, reinterpret_cast<const char*>(&port) + i * sizeof(T), sizeof(T));
  return x;
}

static int errors = 0;
static void wrong(const char* what, uint32_t shape, uint64_t in, uint64_t got, uint64_t want) {
  if (got == want)
    return;
  if (errors++ < 20)
    std::printf("error: %s, %ux%ux%u: 0x%" PRIx64 " gives 0x%" PRIx64 ", expected 0x%" PRIx64 "\n",
                what, 1 << (shape / 16), 1 << (shape / 4 % 4), 1 << (shape % 4), in, got, want);
}

static uint32_t bank_flips(uint32_t kind, uint64_t row) {
  static const uint64_t masks[KINDS][5] = {VX_HASH_DRAM_BANK_0, VX_HASH_DRAM_BANK_1, VX_HASH_DRAM_BANK_2};
  uint32_t r = 0;
  for (uint32_t i = 0; i < 5; ++i)
    r |= vx_hash_parity(row & masks[kind][i]) << i;
  return r;
}

// Busiest target over the even load, worst window of `per` requests per target.
static double busiest(const std::vector<uint32_t>& at, uint32_t targets, uint32_t per) {
  double worst = 0;
  for (size_t b = 0; b + targets * per <= at.size(); b += targets * per) {
    std::vector<uint32_t> n(targets);
    for (size_t i = b; i < b + targets * per; ++i)
      ++n[at[i]];
    worst = std::max(worst, double(*std::max_element(n.begin(), n.end())) / per);
  }
  return worst;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("usage: hash <vectors>\n");
    return 1;
  }
  const uint32_t granule = vx_hash_log2(VX_CFG_HASH_GRANULE) - 7;
  std::vector<vx_hash_t> trees;
  for (uint32_t s = 0; s < SHAPES; ++s)
    trees.push_back(vx_hash_make(1 << (s / 16), 1 << (s / 4 % 4), 1 << (s % 4), HASH_HOME, HASH_SLICE, granule, VX_CFG_HASH_SEED));

  // Lines: rows, strides and random ones
  std::mt19937_64 rnd(1);
  std::vector<uint64_t> lines;
  for (uint64_t i = 0; i < 1 << 14; ++i)
    lines.push_back(i);
  for (uint32_t k = 1; k < 30; ++k)
    for (uint64_t i = 0; i < 512; ++i)
      lines.push_back(i << k);
  for (uint32_t i = 0; i < 1 << 14; ++i)
    lines.push_back(rnd() >> (i % 2 ? 34 : 23));
  std::sort(lines.begin(), lines.end());
  lines.erase(std::unique(lines.begin(), lines.end()), lines.end());

  VVX_hash_top top;
  std::vector<std::vector<uint64_t>> places(SHAPES);
  uint32_t none = 0;
  top.line = 0; top.half = 0; top.place_in = 0;
  top.eval();
  for (uint32_t s = 0; s < SHAPES; ++s) {
    none += !trees[s].valid;
    wrong("RTL has a function", s, 0, (uint64_t(top.valid) >> s) & 1, trees[s].valid);
  }
  if (errors) {
    std::printf("FAILED!\n");
    return 1;
  }

  // One place per line. Checked first and on the RTL alone: a function that fails it is no address
  // function, whatever else agrees.
  for (uint64_t l : lines) {
    top.line = l;
    top.eval();
    for (uint32_t s = 0; s < SHAPES; ++s)
      if (trees[s].valid)
        places[s].push_back(element<uint64_t>(top.place, s) >> 1);
  }
  for (uint32_t s = 0; s < SHAPES; ++s) {
    std::map<uint64_t, uint64_t> at;
    for (size_t i = 0; i < places[s].size(); ++i) {
      auto r = at.emplace(places[s][i], lines[i]);
      if (r.second)
        continue;
      std::printf("REFUSED: home function %u with slice function %u gives lines 0x%" PRIx64 " and 0x%" PRIx64
                  " one place 0x%" PRIx64 " (%ux%ux%u)\n", HASH_HOME, HASH_SLICE, r.first->second, lines[i],
                  places[s][i], 1 << (s / 16), 1 << (s / 4 % 4), 1 << (s % 4));
      std::printf("FAILED!\n");
      return 2;
    }
  }

  for (size_t i = 0; i < lines.size(); ++i) {
    const uint64_t l = lines[i];
    top.line = l;
    top.half = i & 1;
    top.eval(); // the set functions are checked even where the pair has no tree
    for (uint32_t s = 0; s < SHAPES; ++s) {
      const auto& t = trees[s];
      if (!t.valid)
        continue;
      top.place_in = places[s][i];
      top.eval();
      const uint64_t addr = l << 7 | (i & 1) << 6;
      const uint64_t place = vx_hash_place(addr, t);
      const uint32_t home = vx_hash_home(l, t), slice = vx_hash_slice(l, t);
      wrong("home", s, l, element<uint8_t>(top.home, s), home);
      wrong("slice", s, l, element<uint8_t>(top.slice, s), slice);
      wrong("place", s, addr, element<uint64_t>(top.place, s) << 6, place);
      wrong("address of a place", s, place, element<uint64_t>(top.unplace, s) << 6, addr);
      wrong("C++ address of a place", s, place + 5, vx_hash_unplace(place + 5, t), addr + 5);
      wrong("home bits of the place", s, l, (place >> (7 + t.ls)) & ((1u << t.lp) - 1), home);
      wrong("slice bits of the place", s, l, (place >> 7) & ((1u << t.ls) - 1), slice);
    }
    for (uint32_t k = 0; k < KINDS; ++k)
      for (uint32_t b = 0; b < SET_BITS; ++b) {
        wrong("L1 set", 0, l, element<uint16_t>(top.l1_set, k * SET_BITS + b), vx_hash_l1_set(l, b, k));
        for (uint32_t n = 0; n < 4 && n <= b; ++n)
          wrong("L2 set and lane", 0, l, element<uint16_t>(top.l2_index, (k * 4 + n) * SET_BITS + b), vx_hash_l2_set(l, b, k, n));
      }
  }

  // The rule of value 1: neighbouring address bits reach every target.
#if HASH_HOME == 1 && HASH_SLICE == 1
  for (uint32_t s = 0; s < SHAPES; ++s) {
    const auto& t = trees[s];
    auto reach = [&](const char* what, uint32_t lsb, uint32_t bits, uint32_t shift, uint32_t mask) {
      const uint64_t base = (rnd() >> 23) & ~(((1ull << bits) - 1) << lsb);
      uint64_t seen[8] = {};
      for (uint64_t j = 0; j < 1ull << bits; ++j) {
        const uint64_t l = base | j << lsb;
        const uint32_t v = ((vx_hash_home(l, t) << t.ls | vx_hash_slice(l, t)) >> shift) & mask;
        seen[v / 64] |= 1ull << (v % 64);
      }
      uint32_t n = 0;
      for (uint64_t w : seen)
        n += uint32_t(__builtin_popcountll(w));
      wrong(what, s, lsb, n, mask + 1);
    };
    const uint32_t home_lsb = std::max(granule, t.ls), n = t.lp + t.ls;
    for (uint32_t i = 0; t.ls > 1 && i + t.ls <= VX_HASH_LINE_BITS; ++i)
      reach("slices reached from address bit", i, t.ls, 0, (1u << t.ls) - 1);
    for (uint32_t i = 0; t.lm > 1 && i + t.lm <= VX_HASH_LINE_BITS; ++i)
      reach("MPs reached from address bit", i, t.lm, 0, (1u << t.lm) - 1);
    for (uint32_t i = home_lsb; t.lp > 1 && i + t.lp <= VX_HASH_LINE_BITS; ++i)
      reach("partitions reached from address bit", i, t.lp, t.ls, (1u << t.lp) - 1);
    // two partitions with one slice each: one of two neighbouring bits
    const uint32_t run = n == 1 ? 2 : n;
    for (uint32_t i = home_lsb + t.lp; t.lp && i <= VX_HASH_LINE_BITS; ++i)
      if (i >= run)
        reach("partitions and slices reached from address bit", i - run, run, 0, (1u << n) - 1);
  }
#endif

  // The model's vectors
  std::ifstream in(argv[1]);
  std::string row, what;
  uint32_t vectors = 0, model_trees = 0, model_none = 0;
  while (std::getline(in, row)) {
    std::istringstream f(row);
    uint32_t h, s, p, m, l, bits;
    uint64_t x, a, b, c;
    f >> what;
    if (what == "place" || what == "none") {
      f >> h >> s >> p >> m >> l;
      if (h != HASH_HOME || s != HASH_SLICE)
        continue;
      ++model_trees;
      const uint32_t shape = vx_hash_log2(p) * 16 + vx_hash_log2(m) * 4 + vx_hash_log2(l);
      if (what == "none") {
        ++model_none;
        wrong("model has no function", shape, 0, trees[shape].valid, 0);
        continue;
      }
      f >> std::hex >> x >> a >> b >> c;
      wrong("home of the model", shape, x, vx_hash_home(x, trees[shape]), a);
      wrong("slice of the model", shape, x, vx_hash_slice(x, trees[shape]), b);
      wrong("place of the model", shape, x, vx_hash_place(x << 7, trees[shape]) >> 7, c);
    } else if (what == "l1" || what == "l2") {
      f >> h >> bits >> std::hex >> x >> a;
      if (what == "l1")
        wrong("L1 set of the model", 0, x, vx_hash_l1_set(x, bits, h), a);
      else
        wrong("L2 set of the model", 0, x, vx_hash_l2_set(x, bits, h, 0), a);
    } else {
      f >> h >> std::hex >> x >> a;
      wrong("DRAM bank of the model", 0, x, bank_flips(h, x), a);
    }
    ++vectors;
  }
  if (model_trees == 0)
    std::printf("the model does not know this pair of functions: RTL and C++ compared only\n");
  else
    wrong("trees without a function in the model", 0, 0, model_none, none);
  if (vectors == 0) {
    std::printf("error: no vectors in %s\n", argv[1]);
    ++errors;
  }

  std::printf("home function %u, slice function %u: %zu lines, %u vectors, %u of %u trees without a function, %d errors\n",
              HASH_HOME, HASH_SLICE, lines.size(), vectors, none, SHAPES, errors);
  std::printf("busiest slice over the even load, windows of 16 requests per slice (partitions x MPs x slices per MP):\n");
  std::printf("%-10s%10s%10s%10s%10s%10s%10s\n", "tree", "row", "2^k", "3", "5", "7", "19");
  for (uint32_t s : {17u, 0x07u, 0x17u, 0x1bu}) { // 2x1x2, 1x2x8, 2x2x8, 2x4x8
    const auto& t = trees[s];
    std::printf("%ux%ux%u%5s", 1 << t.lp, 1 << t.lm, 1 << (t.ls - t.lm), "");
    auto stride = [&](uint64_t w) {
      std::vector<uint32_t> at;
      for (uint64_t i = 0; i < 1 << 14; ++i)
        at.push_back(vx_hash_home(i * w, t) << t.ls | vx_hash_slice(i * w, t));
      return busiest(at, 1u << (t.lp + t.ls), 16);
    };
    if (!t.valid) {
      std::printf("  none\n");
      continue;
    }
    double pow2 = 0;
    for (uint32_t k = 1; k <= 14; ++k)
      pow2 = std::max(pow2, stride(1ull << k));
    std::printf("%10.2f%10.2f%10.2f%10.2f%10.2f%10.2f\n", stride(1), pow2, stride(3), stride(5), stride(7), stride(19));
  }

  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors != 0;
}
