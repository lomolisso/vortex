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

// The L1's slot pool alone (VX_sm_l1_slots) against l1_slot_ref::L1SlotDir in every
// cycle: the same slot, the same victim, the same reason to wait. First one miss
// per cycle into a full L1, for every size of the L1: a line in every cycle, less
// only the draws that hit a line still in flight. Then random misses, borrowed
// slots, idle cycles and invalidates.

#include "vl_simulator.h"
#include "VVX_sm_l1_slots.h"
#include "VX_config.h"
#include "l1_slot_ref.h"

#include <cstdio>
#include <map>
#include <random>

using namespace vortex::l1_slot_ref;
using Dir = L1SlotDir;

static const uint32_t CARVE_KB[] = {8, 16, 32, 64, 100, 132, 164, 196, 228};

static L1SlotCfg slot_cfg(uint32_t kb) {
  L1SlotCfg c{};
  c.s_bytes = kb * 1024;
  c.sram_bytes = VX_CFG_SM_SRAM_BYTES;
  c.reserve_bytes = VX_CFG_L1_RESERVE_BYTES;
  c.row_bytes = VX_CFG_SM_DATAPATH_BYTES;
  c.valid_bytes = VX_CFG_L1_VALID_BYTES;
  c.sector_bytes = VX_CFG_DCACHE_SECTOR_SIZE;
  c.tag_sets = VX_CFG_L1_TAG_SETS;
  c.tag_ways = VX_CFG_L1_TAG_WAYS;
  c.tag_banks = VX_CFG_L1_TAG_BANKS;
  c.index_hash = VX_CFG_HASH_L1_SET;
  c.upd_depth = 6;
  c.protect_pct = VX_CFG_L1_REPL_PROTECT_PCT;
  c.mshr_lines = VX_CFG_SM_MAX_READ_LINES;
  c.max_lines = VX_CFG_L1_MAX_LINES;
  return c;
}

struct Load {
  uint32_t idle_pct, borrow_pct, store_pct, invalidates;
  uint32_t lat_min, lat_max;
};

class Bench {
public:
  Bench() : t_(sim_.operator->()) {}

  uint64_t errors() const { return errors_; }
  uint64_t checks() const { return checks_; }

  // Lines and lost cycles of the last `window` cycles.
  struct Result { uint64_t lines = 0, waits[Dir::W_N] = {}; };

  Result run(uint32_t kb, const Load& load, uint64_t cycles, uint64_t window, uint32_t seed) {
    std::mt19937 rng(seed);
    const L1SlotCfg c = slot_cfg(kb);
    dir_ = Dir();
    dir_.configure(c);
    this->clear();
    t_->cfg_lines = dir_.lines();
    t_->cfg_protect = dir_.protect();
    ticks_ = sim_.reset(ticks_);
    std::multimap<uint64_t, uint32_t> due;  // retire time -> slot
    uint64_t line = uint64_t(1) << 24, next_inv = load.invalidates ? cycles / (load.invalidates + 1) : ~0ull;
    bool have = false, cacheable = true, inv_wanted = false;
    uint32_t sectors = 0xF;
    Result res;
    for (uint64_t t = 0; t < cycles && errors_ < 20; ++t) {
      this->clear();
      if (t == next_inv) {
        inv_wanted = true;
        next_inv += cycles / (load.invalidates + 1);
      }
      const bool invalidate = inv_wanted && due.empty();
      if (!have && !inv_wanted && rng() % 100 >= load.idle_pct) {
        have = true;
        ++line;
        cacheable = rng() % 100 >= load.borrow_pct;
        sectors = (cacheable && rng() % 100 < load.store_pct) ? 0 : 1 + rng() % 15;
      }
      vortex::l1_ref::L1Lfsr peek;
      peek.s = dir_.lfsr_state();
      const uint32_t lfsr_next = peek.next();
      const bool free_avail = dir_.free_slots() != 0;
      const uint32_t young = dir_.young(), old = dir_.old(), bump = dir_.bump(), fifo = dir_.free_fifo();
      Dir::Alloc a;
      bool pool = false;
      const bool ask = have && !invalidate && dir_.open_entries() < c.mshr_lines;
      if (ask) {
        a = dir_.allocate(line, cacheable, uint32_t(t), sectors);
        pool = a.ok ? (a.kind != Dir::K_INSET) : (a.wait != Dir::W_SET_IN_FLIGHT);
        t_->pool_valid = pool;
        t_->pool_op = !free_avail ? 2 : (cacheable ? 1 : 0);
        t_->pool_set = a.set;
        t_->pool_way = (a.way == Dir::NONE) ? 0 : a.way;
        t_->lfsr_step = a.ok && a.kind == Dir::K_INSET;
        t_->open_valid = a.ok && sectors != 0;
        t_->open_slot = a.ok ? a.slot : 0;
      }
      if (invalidate) {
        t_->invalidate = 1;
        inv_wanted = false;
      }
      auto r = due.begin();
      uint32_t retired = Dir::NONE;
      if (r != due.end() && r->first <= t) {
        retired = r->second;
        due.erase(r);
        t_->retire_valid = 1;
        t_->retire_slot = retired;
      }
      t_->eval();
      this->same("young", t, t_->young_count, young);
      this->same("old", t, t_->old_count, old);
      this->same("bump", t, t_->bump_count, bump);
      this->same("free", t, t_->free_count, fifo);
      this->same("free_avail", t, t_->free_avail, free_avail);
      this->same("lfsr", t, t_->lfsr_next, lfsr_next);
      this->same("ok", t, t_->pool_ok, pool && a.ok);
      this->same("victim", t, t_->victim_valid, pool && a.ok && a.kind == Dir::K_AGE);
      if (pool && !a.ok)
        this->same("wait", t, t_->pool_wait, a.wait);
      if (pool && a.ok) {
        this->same("kind", t, t_->pool_kind, a.kind);
        this->same("slot", t, t_->pool_slot, a.slot);
        if (a.kind == Dir::K_AGE) {
          this->same("victim slot", t, t_->victim_slot, a.victim.slot);
          this->same("victim set", t, t_->victim_set, a.victim.set);
          this->same("victim way", t, t_->victim_way, a.victim.way);
        }
      }
      if (retired != Dir::NONE) {
        const uint32_t borrowed = dir_.borrowed();
        dir_.fill(retired, 0xF);
        dir_.fill_done(retired);
        dir_.replay_done(retired);
        t_->retire_borrowed = dir_.borrowed() != borrowed;
      }
      if (invalidate)
        dir_.invalidate_all();
      if (ask && t >= cycles - window) {
        if (a.ok)
          ++res.lines;
        else
          ++res.waits[a.wait];
      }
      if (a.ok) {
        have = false;
        if (sectors != 0)
          due.emplace(t + load.lat_min + rng() % (load.lat_max - load.lat_min + 1), a.slot);
      }
      dir_.tick();
      ticks_ = sim_.step(ticks_, 2);
    }
    return res;
  }

  void check(bool ok, const char* what, uint32_t kb) {
    ++checks_;
    if (!ok) {
      ++errors_;
      std::printf("ERROR carve-out %u KiB: %s\n", kb, what);
    }
  }

private:
  void clear() {
    t_->invalidate = 0;
    t_->lfsr_step = 0;
    t_->pool_valid = 0;
    t_->pool_op = 0;
    t_->pool_set = 0;
    t_->pool_way = 0;
    t_->victim_busy = 0;
    t_->open_valid = 0;
    t_->open_slot = 0;
    t_->retire_valid = 0;
    t_->retire_slot = 0;
    t_->retire_borrowed = 0;
  }

  void same(const char* what, uint64_t t, uint64_t got, uint64_t want) {
    ++checks_;
    if (got != want) {
      ++errors_;
      std::printf("ERROR cycle %lu: %s %lu, golden %lu\n", (unsigned long)t, what, (unsigned long)got, (unsigned long)want);
    }
  }

  vl_simulator<VVX_sm_l1_slots> sim_;
  VVX_sm_l1_slots* t_;
  uint64_t ticks_ = 0;
  Dir dir_;
  uint64_t errors_ = 0, checks_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench b;
  const uint64_t window = 20000;
  for (uint32_t kb : CARVE_KB) {
    const auto r = b.run(kb, Load{0, 0, 0, 0, 64, 64}, 40000, window, kb);
    const uint64_t in_flight = r.waits[Dir::W_VICTIM_IN_FLIGHT] + r.waits[Dir::W_SET_IN_FLIGHT];
    std::printf("full L1 of %4u lines, one miss per cycle: %.4f lines per cycle, %lu cycles lost to victims in flight\n",
                l1_lines(slot_cfg(kb)), double(r.lines) / window, (unsigned long)in_flight);
    b.check(r.lines + in_flight == window, "a cycle without a line and without a victim in flight", kb);
    b.check(r.lines >= window * 99 / 100, "less than 0.99 lines per cycle", kb);
  }
  uint32_t seed = 100;
  for (uint32_t kb : CARVE_KB) {
    b.run(kb, Load{0, 0, 0, 0, 1, 400}, 30000, 1, ++seed);
    b.run(kb, Load{20, 20, 20, 3, 1, 300}, 60000, 1, ++seed);
    b.run(kb, Load{5, 60, 0, 1, 20, 60}, 30000, 1, ++seed);
  }
  std::printf("%s: %lu checks, %lu errors\n", b.errors() ? "FAILED" : "PASSED", (unsigned long)b.checks(), (unsigned long)b.errors());
  return b.errors() != 0;
}
