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

#include <stdint.h>

// The functions that spread addresses, C++ form of hw/rtl/hash: home partition, slice, L2 lane
// and set, L1 set, DRAM bank, path between two SMs. Each takes a line address and has its own setting VX_CFG_HASH_<place>;
// 0 is always the plain low bits. docs/address_hashing.md says how to add one.

static constexpr uint32_t VX_HASH_SEL_MAX = 9;    // partition and slice bits
static constexpr uint32_t VX_HASH_LINE_BITS = 30; // line address bits in value 1: 128 GB of memory
static constexpr uint32_t VX_HASH_SET_MAX = 12;   // set bits of the remainder form

static constexpr uint32_t vx_hash_log2(uint32_t x) {
  uint32_t n = 0;
  while (x >>= 1) ++n;
  return n;
}

static constexpr uint32_t vx_hash_parity(uint64_t x) {
  x ^= x >> 32; x ^= x >> 16; x ^= x >> 8; x ^= x >> 4;
  return (0x6996 >> (x & 15)) & 1;
}

// ---- Set functions -------------------------------------------------------------------------

// XOR of the address digits
static constexpr uint32_t vx_hash_fold(uint64_t line, uint32_t bits) {
  uint64_t r = 0;
  for (; bits && line; line >>= bits) r ^= line;
  return uint32_t(r) & ((1u << bits) - 1);
}

// Sum of the address digits
static constexpr uint32_t vx_hash_sum(uint64_t line, uint32_t bits) {
  uint64_t r = 0;
  for (; bits && line; line >>= bits) r += line & ((1u << bits) - 1);
  return uint32_t(r) & ((1u << bits) - 1);
}

// Remainder of the address, as a polynomial over GF(2), by the primitive polynomial of this degree
static constexpr uint32_t vx_hash_residue(uint64_t line, uint32_t bits) {
  constexpr uint16_t polys[VX_HASH_SET_MAX + 1] = {0, 0x1, 0x3, 0x3, 0x3, 0x5, 0x3, 0x3, 0x1d, 0x11, 0x9, 0x5, 0x53};
  uint32_t r = 0;
  for (uint32_t b = 64; bits && b-- > 0;) {
    const uint32_t out = (r >> (bits - 1)) & 1;
    r = ((r << 1) & ((1u << bits) - 1)) | (uint32_t(line >> b) & 1);
    if (out)
      r ^= polys[bits];
  }
  return r;
}

static constexpr uint32_t vx_hash_l1_set(uint64_t line, uint32_t set_bits, uint32_t kind) {
  switch (kind) {
  case 1:  return vx_hash_fold(line, set_bits);
  case 2:  return vx_hash_sum(line, set_bits);
  default: return uint32_t(line) & ((1u << set_bits) - 1);
  }
}

// Path of a packet between two SMs among `paths` equal ways (the uplinks of a CPC), a power of two
static constexpr uint32_t vx_hash_sm2sm_path(uint64_t line, uint32_t target, uint32_t paths, uint32_t kind) {
  const uint32_t bits = vx_hash_log2(paths);
  switch (kind) {
  case 1:  return vx_hash_fold(line, bits) ^ vx_hash_fold(target, bits);
  default: return uint32_t(line) & (paths - 1);
  }
}

// {set, lane}. A slice number made of low bits, `slice_bits` of them, is the same for all lines of
// a slice, so the plain form starts above it.
static constexpr uint32_t vx_hash_l2_set(uint64_t line, uint32_t bits, uint32_t kind, uint32_t slice_bits) {
  switch (kind) {
  case 1:  return vx_hash_residue(line, bits);
  case 2:  return vx_hash_sum(line, bits);
  default: return uint32_t(line >> slice_bits) & ((1u << bits) - 1);
  }
}

// ---- Home partition and slice --------------------------------------------------------------
//
// Value 1: every select bit is an XOR of line address bits, column i holds the select bits that
// address bit i flips, and vx_hash_columns keeps these rules for any seed:
//  - lines in a row take the MPs in turn, and `slices` lines in a row all slices;
//  - the home partition is constant over a granule;
//  - any log2(slices) neighbouring address bits reach every slice, any log2(MPs) every MP and,
//    above the granule, any log2(slices x partitions) every slice of every partition, so rows
//    and power-of-two strides are spread evenly.
// With two targets the last rule would leave one function, the parity of all bits, which keeps
// some odd strides together. A one-bit field therefore follows only the rule of the wider field
// it belongs to, and alone, one of any two neighbouring bits counts.
//
// Value 2, derived from the H100 (its masks, for our counts): the slice adds the upper address
// bits times a step to its parities as an integer and folds in the home partition.

struct vx_hash_t {
  bool     valid;
  uint32_t lp, lm, ls;                // log2 of partitions, MPs and slices per partition
  uint32_t home_kind, slice_kind;
  uint16_t col[VX_HASH_LINE_BITS];    // value 1: {partition, slice} bits flipped by each address bit
  uint64_t sel[VX_HASH_SEL_MAX];      // parity masks over the line address: slice bits, then home bits
  uint32_t step, step_lsb;            // value 2: the slice adds (line >> step_lsb) * step
  bool     solve;                     // home and slice are inverted together through `inv`
  uint8_t  own[VX_HASH_SEL_MAX];      // address bits that home and slice restore, ascending
  uint16_t inv[VX_HASH_SEL_MAX];      // address bit own[i] from the select bits
};

// Bits [lsb, lsb + n) of columns i-n+1 ... i are independent; for n = 1, not both
// zero in columns i-1 and i.
static constexpr bool vx_hash_spread(const uint16_t* col, uint32_t i, uint32_t lsb, uint32_t n) {
  if (n == 1)
    return ((col[i] | (i ? col[i-1] : 0)) >> lsb) & 1;
  uint32_t v[VX_HASH_SEL_MAX] = {};
  for (uint32_t k = 0; k < n; ++k)
    v[k] = (col[i-k] >> lsb) & ((1u << n) - 1);
  for (uint32_t k = 0; k < n; ++k) {
    if (v[k] == 0)
      return false;
    const uint32_t low = v[k] & (0u - v[k]);
    for (uint32_t j = k + 1; j < n; ++j) {
      if (v[j] & low)
        v[j] ^= v[k];
    }
  }
  return true;
}

// Value 1: column after column, the first candidate that keeps the rules, counted from a random
// one. A column without any starts the next attempt. The home restores address bits
// home_lsb, home_lsb + 1..., the slice bits 0, 1...
static constexpr bool vx_hash_columns(uint16_t* col, uint32_t lp, uint32_t lm, uint32_t ls, uint32_t home_lsb, uint32_t seed) {
  const uint32_t n = lp + ls, smask = (1u << ls) - 1, mmask = (1u << lm) - 1;
  bool found = false;
  for (uint32_t attempt = 0; attempt < 64 && !found; ++attempt) {
    uint32_t rnd = ((seed << 6) + attempt + 1) * 0x9e3779b1u;
    found = true;
    for (uint32_t i = 0; i < VX_HASH_LINE_BITS && found; ++i) {
      rnd ^= rnd << 13; rnd ^= rnd >> 17; rnd ^= rnd << 5;
      found = false;
      for (uint32_t k = 0; k < (1u << n) && !found; ++k) {
        uint32_t c = ((rnd >> 16) ^ k) & ((1u << n) - 1);
        if (i < ls)
          c = (1u << i) | (i < lm ? 0 : (c & mmask));
        else if (i < home_lsb)
          c &= smask;
        else if (i < home_lsb + lp)
          c = (c & smask) | (1u << (ls + i - home_lsb));
        col[i] = uint16_t(c);
        const bool both = lp != 0 && i + 1 >= home_lsb + lp;
        found = (ls == 0 || i + 1 < ls || (ls == 1 && both) || vx_hash_spread(col, i, 0, ls))
             && (lm < 2 || i + 1 < lm || vx_hash_spread(col, i, 0, lm))
             && (lp < 2 || !both || vx_hash_spread(col, i, ls, lp))
             && (!both || vx_hash_spread(col, i, 0, n));
      }
    }
  }
  return found;
}

// `granule`: log2 of the lines that share a home partition in value 1, at least one line per slice.
static constexpr vx_hash_t vx_hash_make(uint32_t partitions, uint32_t mps, uint32_t slices_per_mp,
                                        uint32_t home_kind, uint32_t slice_kind, uint32_t granule, uint32_t seed) {
  constexpr uint64_t h100_home[3]  = {0x1cbd6ab000 >> 7, 0x1f0ac7000 >> 7, 0x1ac333000 >> 7};
  constexpr uint64_t h100_mp[3]    = {0xa45551100 >> 7, 0x5fdef2400 >> 7, 0x1b12264800 >> 7};
  constexpr uint64_t h100_slice[3] = {0x1ae4f92800 >> 7, 0x13ca4f4000 >> 7, 0x1d1fbda400 >> 7};
  constexpr uint8_t h100_step[7] = {1, 1, 3, 3, 7, 7, 27}; // by log2(slices per partition)

  vx_hash_t t = {};
  const uint32_t lp = t.lp = vx_hash_log2(partitions), lm = t.lm = vx_hash_log2(mps);
  const uint32_t ls = t.ls = lm + vx_hash_log2(slices_per_mp), n = lp + ls;
  const uint32_t home_lsb = home_kind == 0 || granule < ls ? ls : granule;
  t.home_kind = home_kind;
  t.slice_kind = slice_kind;
  if (lp > 3 || lm > 3 || ls - lm > 3 || home_lsb + n > VX_HASH_LINE_BITS)
    return t;
  if ((home_kind == 1 || slice_kind == 1)
   && !vx_hash_columns(t.col, lp, lm, ls, granule < ls ? ls : granule, seed))
    return t;

  for (uint32_t s = 0; s < n; ++s) {
    const uint32_t kind = s < ls ? slice_kind : home_kind;
    if (kind == 1) {
      for (uint32_t i = 0; i < VX_HASH_LINE_BITS; ++i)
        t.sel[s] |= uint64_t((t.col[i] >> s) & 1) << i;
    } else if (kind == 2) {
      t.sel[s] = s < lm ? h100_mp[s] : s < ls ? h100_slice[s - lm] : h100_home[s - ls];
    } else {
      t.sel[s] = 1ull << s;
    }
  }
  for (uint32_t s = 0; s < n; ++s)
    t.own[s] = uint8_t(s < ls ? s : home_lsb + s - ls);
  t.valid = true;
  t.solve = home_kind == 2 || slice_kind == 2;
  if (!t.solve)
    return t;

  // Value 2 has no address bits of its own: the lowest ones whose columns are independent serve.
  // Gauss-Jordan; row s starts as select bit s. The integer step needs the bits above step_lsb.
  t.step = slice_kind == 2 ? h100_step[ls] : 0;
  t.step_lsb = n + 2 > 10 ? n + 2 : 10;
  uint64_t a[VX_HASH_SEL_MAX] = {};
  uint32_t u[VX_HASH_SEL_MAX] = {};
  for (uint32_t s = 0; s < n; ++s) {
    a[s] = t.sel[s];
    u[s] = 1u << s;
  }
  uint32_t rank = 0;
  for (uint32_t i = 0; i < (t.step ? t.step_lsb : VX_HASH_LINE_BITS) && rank < n; ++i) {
    uint32_t p = rank;
    while (p < n && !((a[p] >> i) & 1)) ++p;
    if (p == n)
      continue;
    const uint64_t ra = a[p];
    const uint32_t ru = u[p];
    a[p] = a[rank]; a[rank] = ra;
    u[p] = u[rank]; u[rank] = ru;
    for (uint32_t s = 0; s < n; ++s) {
      if (s != rank && ((a[s] >> i) & 1)) {
        a[s] ^= ra;
        u[s] ^= ru;
      }
    }
    t.own[rank++] = uint8_t(i);
  }
  for (uint32_t s = 0; s < n; ++s)
    t.inv[s] = uint16_t(u[s]);
  t.valid = rank == n && home_kind <= 2 && slice_kind <= 2; // `inv` knows only the forms above
  return t;
}

static constexpr uint32_t vx_hash_parities(uint64_t line, const uint64_t* sel, uint32_t n) {
  uint32_t r = 0;
  for (uint32_t s = 0; s < n; ++s)
    r |= vx_hash_parity(line & sel[s]) << s;
  return r;
}

static constexpr uint32_t vx_hash_home(uint64_t line, const vx_hash_t& t) {
  const uint32_t par = vx_hash_parities(line, t.sel + t.ls, t.lp);
  switch (t.home_kind) {
  case 2:  return t.lp ? par ^ 1 : 0;
  default: return par;
  }
}

// {slice in the MP, MP}
static constexpr uint32_t vx_hash_slice(uint64_t line, const vx_hash_t& t) {
  const uint32_t par = vx_hash_parities(line, t.sel, t.ls);
  switch (t.slice_kind) {
  case 2:  return ((par + uint32_t(line >> t.step_lsb) * t.step) ^ (vx_hash_home(line, t) << t.lm)) & ((1u << t.ls) - 1);
  default: return par;
  }
}

// Byte address to its place in memory, {local line number, home, slice, offset in the line}. The
// local number is the line address without the bits that home and slice restore.
static constexpr uint64_t vx_hash_place(uint64_t addr, const vx_hash_t& t) {
  const uint64_t line = addr >> 7;
  uint64_t local = line;
  for (uint32_t i = t.lp + t.ls; i-- > 0;)
    local = ((local >> (t.own[i] + 1)) << t.own[i]) | (local & ((1ull << t.own[i]) - 1));
  return (((((local << t.lp) | vx_hash_home(line, t)) << t.ls) | vx_hash_slice(line, t)) << 7) | (addr & 127);
}

static constexpr uint64_t vx_hash_unplace(uint64_t place, const vx_hash_t& t) {
  const uint32_t n = t.lp + t.ls;
  const uint32_t home = uint32_t(place >> (7 + t.ls)) & ((1u << t.lp) - 1);
  const uint32_t slice = uint32_t(place >> 7) & ((1u << t.ls) - 1);
  uint64_t line = place >> (7 + n);
  for (uint32_t i = 0; i < n; ++i)
    line = ((line >> t.own[i]) << (t.own[i] + 1)) | (line & ((1ull << t.own[i]) - 1));
  if (!t.solve) {
    // From the top: the home's bits, the slice's bits above the MP's, the MP's. Each field is its
    // own address bits XOR any function of the bits above them, so the function itself, taken
    // where the field is still zero, gives the field back.
    if (t.lp)
      line |= uint64_t(home ^ vx_hash_home(line, t)) << t.own[t.ls];
    line |= ((slice ^ vx_hash_slice(line, t)) >> t.lm) << t.lm;
    line |= slice ^ vx_hash_slice(line, t);
  } else {
    const uint32_t flip = t.home_kind == 2 && t.lp ? 1 : 0;
    const uint32_t twist = t.slice_kind == 2 ? home << t.lm : 0;
    const uint32_t ring = ((slice ^ twist) - uint32_t(line >> t.step_lsb) * t.step) & ((1u << t.ls) - 1);
    const uint32_t rest = (((home ^ flip) << t.ls) | ring) ^ vx_hash_parities(line, t.sel, n);
    for (uint32_t i = 0; i < n; ++i)
      line |= uint64_t(vx_hash_parity(rest & t.inv[i])) << t.own[i];
  }
  return (line << 7) | (place & 127);
}

// log2 of the smallest aligned block of memory whose lines have their places in the same block
static constexpr uint32_t vx_hash_chunk_bits(const vx_hash_t& t) {
  const uint32_t n = t.lp + t.ls;
  return 7 + (n ? t.own[n-1] + 1 : 0);
}

// ---- DRAM bank -----------------------------------------------------------------------------

// Masks over the row number that flip bank bits 0 to 4: none, the XOR of its digits, the H100's
#define VX_HASH_DRAM_BANK_0 {0, 0, 0, 0, 0}
#define VX_HASH_DRAM_BANK_1 {0x108421ull, 0x210842ull, 0x421084ull, 0x842108ull, 0x1084210ull}
#define VX_HASH_DRAM_BANK_2 {0xe2eull, 0x1e7dull, 0x1c8full, 0x1919ull, 0xa3aull}

// ---- This build ----------------------------------------------------------------------------

#ifdef VX_CFG_HASH_SEED
static_assert(VX_CFG_HASH_HOME >= 0 && VX_CFG_HASH_HOME <= 2, "unknown VX_CFG_HASH_HOME");
static_assert(VX_CFG_HASH_SLICE >= 0 && VX_CFG_HASH_SLICE <= 2, "unknown VX_CFG_HASH_SLICE");
static_assert(VX_CFG_HASH_L2_SET >= 0 && VX_CFG_HASH_L2_SET <= 2, "unknown VX_CFG_HASH_L2_SET");
static_assert(VX_CFG_HASH_L1_SET >= 0 && VX_CFG_HASH_L1_SET <= 2, "unknown VX_CFG_HASH_L1_SET");
static_assert(VX_CFG_HASH_SM2SM_PATH >= 0 && VX_CFG_HASH_SM2SM_PATH <= 1, "unknown VX_CFG_HASH_SM2SM_PATH");

static constexpr vx_hash_t vx_hash_cfg = vx_hash_make(
  VX_CFG_NUM_PARTITIONS, VX_CFG_MPS_PER_PARTITION, VX_CFG_LTCS_PER_MP * VX_CFG_SLICES_PER_LTC,
  VX_CFG_HASH_HOME, VX_CFG_HASH_SLICE, vx_hash_log2(VX_CFG_HASH_GRANULE) - 7, VX_CFG_HASH_SEED);
// The plain low bits need no table, whatever the size of the memory tree.
static constexpr bool vx_hash_plain = VX_CFG_HASH_HOME == 0 && VX_CFG_HASH_SLICE == 0;
static_assert(vx_hash_plain || vx_hash_cfg.valid, "VX_CFG_HASH_HOME and VX_CFG_HASH_SLICE give no unique place in this memory tree");

static constexpr uint64_t vx_hash_place(uint64_t addr) { return vx_hash_plain ? addr : vx_hash_place(addr, vx_hash_cfg); }
static constexpr uint64_t vx_hash_unplace(uint64_t place) { return vx_hash_plain ? place : vx_hash_unplace(place, vx_hash_cfg); }
static constexpr uint32_t vx_hash_chunk_bits() { return vx_hash_plain ? 7 + vx_hash_log2(VX_CFG_NUM_SLICES) : vx_hash_chunk_bits(vx_hash_cfg); }
static constexpr uint32_t vx_hash_l1_set(uint64_t line, uint32_t set_bits) { return vx_hash_l1_set(line, set_bits, VX_CFG_HASH_L1_SET); }
static constexpr uint32_t vx_hash_sm2sm_path(uint64_t line, uint32_t target, uint32_t paths) { return vx_hash_sm2sm_path(line, target, paths, VX_CFG_HASH_SM2SM_PATH); }

#if VX_CFG_HASH_DRAM_BANK == 0
#define VX_HASH_DRAM_BANK VX_HASH_DRAM_BANK_0
#elif VX_CFG_HASH_DRAM_BANK == 1
#define VX_HASH_DRAM_BANK VX_HASH_DRAM_BANK_1
#elif VX_CFG_HASH_DRAM_BANK == 2
#define VX_HASH_DRAM_BANK VX_HASH_DRAM_BANK_2
#else
#error "unknown VX_CFG_HASH_DRAM_BANK"
#endif
#endif
