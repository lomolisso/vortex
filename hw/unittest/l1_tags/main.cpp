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

// The L1's tag store alone (VX_sm_l1_tags) against l1_slot_ref::L1TagPortRef. A
// slot changes its line in another bank than the one that still holds the old
// tag, so the bench also keeps which line's data each slot really holds: a tag
// with valid bits that points to a slot with another line's data is an error,
// whatever the banks' queues do.

#include "vl_simulator.h"
#include "VVX_sm_l1_tags.h"
#include "VX_config.h"
#include "l1_slot_ref.h"

#include <cstdio>
#include <random>
#include <type_traits>
#include <vector>

using vortex::l1_slot_ref::L1TagPortRef;
using Ref = L1TagPortRef;

constexpr uint32_t clog2(uint32_t n) { return n <= 1 ? 0 : 1 + clog2((n + 1) / 2); }

constexpr uint32_t TB     = VX_CFG_L1_TAG_BANKS;
constexpr uint32_t ROWS   = VX_CFG_L1_TAG_SETS / TB;
constexpr uint32_t WAYS   = VX_CFG_L1_TAG_WAYS;
constexpr uint32_t VB     = VX_CFG_DCACHE_LINE_SIZE / VX_CFG_L1_VALID_BYTES;
constexpr uint32_t SLOTS  = VX_CFG_L1_MAX_LINES;
constexpr uint32_t TB_W   = clog2(TB);
constexpr uint32_t ROW_W  = clog2(ROWS);
constexpr uint32_t WAY_W  = clog2(WAYS);
constexpr uint32_t SLOT_W = clog2(SLOTS);
constexpr uint32_t TAG_W  = VX_CFG_MEM_ADDR_WIDTH - clog2(VX_CFG_DCACHE_LINE_SIZE);
constexpr uint32_t UPD_DEPTH = 6, ALLOC_DEPTH = 2;  // VX_gpu_pkg L1_TAG_UPD_DEPTH, L1_TAG_ALLOC_DEPTH
constexpr uint64_t ALL_WORDS = (VB == 64) ? ~0ull : ((1ull << VB) - 1);

static_assert(TB > 1 && ROWS > 1, "the bench needs several banks and rows");

template <typename T>
static void put(T& sig, uint32_t lsb, uint32_t width, uint64_t value) {
  for (uint32_t i = 0; i < width; ++i) {
    const uint64_t v = (value >> i) & 1;
    const uint32_t n = lsb + i;
    if constexpr (std::is_integral_v<T>)
      sig = T((uint64_t(sig) & ~(1ull << n)) | (v << n));
    else
      sig[n / 32] = (sig[n / 32] & ~(1u << (n % 32))) | (uint32_t(v) << (n % 32));
  }
}

template <typename T>
static uint64_t get(const T& sig, uint32_t lsb, uint32_t width) {
  uint64_t v = 0;
  for (uint32_t i = 0; i < width; ++i) {
    const uint32_t n = lsb + i;
    if constexpr (std::is_integral_v<T>)
      v |= ((uint64_t(sig) >> n) & 1) << i;
    else
      v |= uint64_t((sig[n / 32] >> (n % 32)) & 1) << i;
  }
  return v;
}

struct Slot {
  enum State { FREE, OPEN, RESIDENT } state = FREE;
  uint32_t bank = 0, row = 0, way = 0;
  uint64_t line = 0;
  uint64_t due = 0;
};

// What the tag stage and the fill do in one cycle: at most one action and one fill.
struct Act {
  enum Kind { NONE, NEW, WORDS } kind = NONE;
  uint32_t bank = 0, row = 0, way = 0, slot = 0;  // NEW: the new line's place
  uint64_t line = 0, words = 0;
  bool set = true;                                // WORDS: a store's, else an atomic's
  bool victim = false;                            // NEW: the slot's old line is elsewhere
  uint64_t due = 0;
  int fill = -1;
  bool invalidate = false;
};

class Bench {
public:
  Bench() : t_(sim_.operator->()), ref_(TB, ROWS, WAYS, UPD_DEPTH, ALLOC_DEPTH), slot_(SLOTS), owner_(SLOTS, 0) {
    this->clear();
    ticks_ = sim_.reset(ticks_);
  }

  uint64_t errors() const { return errors_; }
  uint64_t checks() const { return checks_; }
  uint64_t now() const { return now_; }
  Ref& ref() { return ref_; }
  Slot& slot(uint32_t s) { return slot_[s]; }
  std::mt19937& rng() { return rng_; }
  uint64_t new_line() { return ((uint64_t(rng_()) << 32 | ++lines_) & ((1ull << TAG_W) - 1)); }

  void check(bool ok, const char* what) {
    ++checks_;
    if (!ok && ++errors_ < 40)
      std::printf("ERROR cycle %lu: %s\n", (unsigned long)now_, what);
  }

  void fill_row(int bank, uint32_t row) { look_[bank] = row; }

  std::vector<Ref::Written> cycle(const Act& a) {
    this->clear();
    t_->eval();
    this->check_lookups();
    std::vector<Look> next(TB);
    bool quiet = !ref_.invalidating() && !a.invalidate;
    std::vector<std::vector<uint32_t>> touched(TB);
    uint32_t victim_slot = rng_() % SLOTS, fill_slot = rng_() % SLOTS;
    // the slot's old line, before this cycle's action
    const Slot old = slot_[a.slot];
    if (a.kind == Act::NEW && a.victim)
      victim_slot = a.slot;
    if (a.fill >= 0)
      fill_slot = a.fill;
    put(t_->al_q_slot, 0, SLOT_W, victim_slot);
    put(t_->al_q_slot, SLOT_W, SLOT_W, fill_slot);
    const bool hold_v = ref_.alloc_holds(victim_slot), hold_f = ref_.alloc_holds(fill_slot);
    std::vector<bool> room(TB), qroom(TB), qroom2(TB), in_row(TB);
    for (uint32_t b = 0; b < TB; ++b) {
      if (look_[b] < 0)
        look_[b] = rng_() % ROWS;
      const uint32_t r = look_[b];
      if (quiet) {
        put(t_->lk_valid, b, 1, 1);
        put(t_->lk_row, b * ROW_W, ROW_W, r);
        next[b].valid = true;
        next[b].row = r;
        for (uint32_t w = 0; w < WAYS; ++w)
          next[b].ways[w] = ref_.way(b, r, w);
        next[b].stale = ref_.alloc_in_row(b, r);
      }
      room[b] = ref_.can_alloc(b);
      qroom[b] = ref_.can_push(b, 1);
      qroom2[b] = ref_.can_push(b, 2);
    }
    const bool none = ref_.alloc_empty(), busy = ref_.invalidating();
    if (a.kind == Act::WORDS) {
      const Slot& s = slot_[a.slot];
      this->update(0, s.bank, Ref::Update{s.row, s.way, a.words, a.set, false, Ref::LOOKUP});
      touched[s.bank].push_back(s.row);
    }
    if (a.kind == Act::NEW) {
      if (a.victim) {
        this->update(1, old.bank, Ref::Update{old.row, old.way, ALL_WORDS, false, true, Ref::VICTIM});
        touched[old.bank].push_back(old.row);
      }
      t_->al_push = 1;
      t_->al_bank = a.bank;
      t_->al_row = a.row;
      t_->al_way = a.way;
      t_->al_tag = a.line;
      t_->al_slot = a.slot;
      t_->al_vmask = a.words;
      touched[a.bank].push_back(a.row);
      auto& s = slot_[a.slot];
      s = Slot{a.words ? Slot::RESIDENT : Slot::OPEN, a.bank, a.row, a.way, a.line, a.due};
      if (a.words)
        owner_[a.slot] = a.line;
    }
    if (a.fill >= 0) {
      auto& s = slot_[a.fill];
      this->update(2, s.bank, Ref::Update{s.row, s.way, ALL_WORDS, true, false, Ref::FILL});
      s.state = Slot::RESIDENT;
      owner_[a.fill] = s.line;
    }
    t_->inval_start = a.invalidate;
    t_->eval();
    this->check(t_->inval_busy == busy, "inval_busy");
    this->check(t_->al_empty == none, "al_empty");
    this->check(get(t_->al_q_hit, 0, 1) == hold_v && get(t_->al_q_hit, 1, 1) == hold_f, "al_q_hit");
    for (uint32_t s = 0; s < 3; ++s)
      this->check(!get(t_->up_valid, s, 1) || get(t_->up_ready, s, 1), "an update with room is refused");
    for (uint32_t b = 0; b < TB; ++b) {
      this->check(get(t_->al_room, b, 1) == room[b], "al_room");
      this->check(get(t_->q_room, b, 1) == qroom[b] && get(t_->q_room2, b, 1) == qroom2[b], "q_room");
      if (next[b].valid) {
        for (uint32_t r : touched[b])
          next[b].stale = next[b].stale || r == next[b].row;
        this->check(get(t_->lk_stale, b, 1) == next[b].stale, "lk_stale");
      }
    }
    if (a.invalidate) {
      ref_.invalidate_all();
      for (auto& s : slot_)
        s.state = Slot::FREE;
    }
    const auto written = ref_.tick();
    if (a.kind == Act::NEW)
      ref_.push_alloc(a.bank, Ref::Alloc{a.row, a.way, a.line, a.slot, a.words});
    for (uint32_t b = 0; b < TB; ++b) {
      const bool upd = written[b].grant == Ref::G_UPDATE;
      this->check(get(t_->wr_valid, b, 1) == upd, "wr_valid");
      this->check(!upd || get(t_->wr_src, b * 2, 2) == uint32_t(written[b].update.src), "wr_src");
    }
    look_next_ = next;
    std::fill(look_.begin(), look_.end(), -1);
    ticks_ = sim_.step(ticks_, 2);
    ++now_;
    return written;
  }

  void idle(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i)
      this->cycle(Act{});
  }

  // Everything filled and every queue empty.
  void settle() {
    for (;;) {
      Act a;
      bool open = false;
      for (uint32_t s = 0; s < SLOTS; ++s) {
        if (slot_[s].state == Slot::OPEN) {
          open = true;
          if (this->may_fill(s))
            a.fill = s;
        }
      }
      this->cycle(a);
      if (!open)
        break;
    }
    this->idle(3 * (UPD_DEPTH + ALLOC_DEPTH));
  }

  bool may_fill(uint32_t s) const { return ref_.can_push(slot_[s].bank, 2) && !ref_.alloc_holds(s); }

  int free_way(uint32_t bank, uint32_t row) const {
    for (uint32_t w = 0; w < WAYS; ++w) {
      if (!ref_.way(bank, row, w).valid)
        return int(w);
    }
    return -1;
  }

  Act new_in(uint32_t bank, uint32_t row, uint32_t slot, uint64_t words) {
    Act a;
    a.kind = Act::NEW;
    a.bank = bank;
    a.row = row;
    a.way = this->free_way(bank, row);
    a.slot = slot;
    a.line = this->new_line();
    a.words = words;
    a.victim = slot_[slot].state != Slot::FREE;
    return a;
  }

private:
  struct Look {
    bool valid = false, stale = false;
    uint32_t row = 0;
    Ref::Way ways[WAYS];
  };

  void check_lookups() {
    for (uint32_t b = 0; b < look_next_.size(); ++b) {
      const Look& l = look_next_[b];
      if (!l.valid || l.stale)
        continue;
      for (uint32_t w = 0; w < WAYS; ++w) {
        const uint32_t n = b * WAYS + w;
        const bool v = get(t_->rd_valid, n, 1);
        this->check(v == l.ways[w].valid, v ? "a cleared tag is still seen" : "a tag is missing");
        if (!v)
          continue;
        const uint64_t line = get(t_->rd_tag, n * TAG_W, TAG_W), words = get(t_->rd_vmask, n * VB, VB);
        const uint32_t s = uint32_t(get(t_->rd_slot, n * SLOT_W, SLOT_W));
        this->check(words == 0 || (s < SLOTS && owner_[s] == line), "a hit on a slot that holds another line's data");
        if (l.ways[w].valid) {
          this->check(line == l.ways[w].line && s == l.ways[w].slot, "tag or slot differ");
          this->check(words == l.ways[w].vmask, "valid bits differ");
        }
      }
    }
  }

  void update(uint32_t src, uint32_t bank, const Ref::Update& u) {
    put(t_->up_valid, src, 1, 1);
    put(t_->up_bank, src * TB_W, TB_W, bank);
    put(t_->up_row, src * ROW_W, ROW_W, u.row);
    put(t_->up_way, src * WAY_W, WAY_W, u.way);
    put(t_->up_mask, src * VB, VB, u.mask);
    put(t_->up_set, src, 1, u.set);
    put(t_->up_inval, src, 1, u.inval);
    ref_.push_update(bank, u);
  }

  void clear() {
    t_->inval_start = 0;
    t_->lk_valid = 0;
    t_->up_valid = 0;
    t_->al_push = 0;
  }

  vl_simulator<VVX_sm_l1_tags> sim_;
  VVX_sm_l1_tags* t_;
  uint64_t ticks_ = 0, now_ = 0, lines_ = 0;
  Ref ref_;
  std::vector<Slot> slot_;
  std::vector<uint64_t> owner_;
  std::vector<int> look_ = std::vector<int>(TB, -1);
  std::vector<Look> look_next_;
  std::mt19937 rng_{1};
  uint64_t errors_ = 0, checks_ = 0;
};

// The old tag's bank is held busy by store hits and fills, the new line's bank is
// free, and the slot takes the new line's data at once: by a store's own words or by
// a fill in the first cycle that may bring it. Every cycle looks at both rows.
static void old_tag_waits(Bench& b, uint32_t bank, uint32_t other, bool store) {
  b.cycle([] { Act a; a.invalidate = true; return a; }());
  b.idle(ROWS + 2);
  const uint32_t victim = 0, hit = 1, first = 2, opens = 12;
  b.cycle(b.new_in(bank, 3, victim, ALL_WORDS));
  b.idle(2);
  b.cycle(b.new_in(bank, 4, hit, ALL_WORDS));
  b.idle(2);
  for (uint32_t i = 0; i < opens; ++i) {
    b.cycle(b.new_in(bank, 5 + i % 3, first + i, 0));
    b.idle(2);
  }
  uint32_t filled = 0;
  uint64_t taken = 0, data = 0, cleared = 0;
  const uint32_t new_row = 6;
  for (uint32_t t = 0; t < 40; ++t) {
    b.fill_row(bank, 3);
    b.fill_row(other, new_row);
    Act a;
    if (taken == 0 && b.ref().queued(bank) == UPD_DEPTH - 1) {
      a = b.new_in(other, new_row, victim, store ? ALL_WORDS : 0);
      taken = b.now();
      if (store)
        data = b.now();
    } else if (t < 20 && b.ref().can_push(bank, 1)) {
      a.kind = Act::WORDS;
      a.slot = hit;
      a.words = 1ull << (t % VB);
      a.set = t % 2;
    }
    if (taken != 0 && taken != b.now() && !store && data == 0 && b.may_fill(victim)) {
      a.fill = victim;
      data = b.now();
    } else if (filled < opens && b.may_fill(first + filled) && taken != b.now()) {
      a.fill = first + filled++;
    }
    const uint64_t now = b.now();
    for (const auto& w : b.cycle(a)) {
      if (w.grant == Ref::G_UPDATE && w.update.src == Ref::VICTIM)
        cleared = now;
    }
  }
  b.check(taken != 0 && data != 0 && cleared != 0, "the case did not happen");
  b.check(cleared >= data + 2, "the old tag was cleared before the slot changed: nothing tested");
  b.settle();
}

// One slot changes its line as often as the rules allow, each time in the next bank,
// while store hits take one of the banks in most cycles (in all of them the bank's
// allocations would wait for ever: updates go first).
static void same_slot_again(Bench& b, bool store) {
  b.cycle([] { Act a; a.invalidate = true; return a; }());
  b.idle(ROWS + 2);
  b.cycle(b.new_in(0, 0, 1, ALL_WORDS));
  b.idle(2);
  uint32_t changes = 0, held = 0, bank = 0;
  for (uint32_t t = 0; t < 8000; ++t) {
    const Slot& s = b.slot(0);
    b.fill_row(s.bank, s.row);
    Act a;
    if (s.state == Slot::OPEN) {
      if (b.may_fill(0))
        a.fill = 0;
    }
    const bool idle = s.state != Slot::OPEN;
    if (idle && b.ref().alloc_holds(0))
      ++held;
    const uint32_t next = (bank + 1) % TB;
    if (idle && !b.ref().alloc_holds(0) && b.ref().can_alloc(next)
        && (s.state == Slot::FREE || b.ref().can_push(s.bank, 1)) && b.rng()() % 4 != 0) {
      a = b.new_in(next, b.rng()() % 2, 0, store ? ALL_WORDS : 0);
      bank = next;
      ++changes;
    } else if (b.ref().can_push(0, 1) && !b.ref().alloc_holds(1) && b.rng()() % 4 != 0) {
      a.kind = Act::WORDS;
      a.slot = 1;
      a.words = b.rng()() & ALL_WORDS;
      a.set = b.rng()() % 2;
    }
    b.cycle(a);
  }
  b.check(changes > 500, "the slot changed its line too rarely");
  b.check(!store || held > 100, "the slot's own allocation was never still queued");
  b.settle();
}

struct Load {
  uint32_t new_pct, store_pct, words_pct;  // of the cycles: a new line (a store's), a store hit or atomic
  uint32_t lat_max, rows, one_bank_pct, invalidate_every;
};

static void random_load(Bench& b, const Load& l, uint32_t cycles) {
  auto& rng = b.rng();
  uint64_t refused = 0, inval_queued = 0, inval_waits = 0;
  bool want = false;
  for (uint32_t t = 0; t < cycles && b.errors() < 40; ++t) {
    Act a;
    if (b.ref().invalidating()) {
      b.cycle(a);
      continue;
    }
    if (l.invalidate_every && t % l.invalidate_every == l.invalidate_every - 1)
      want = true;
    int due = -1;
    bool open = false;
    for (uint32_t s = 0; s < SLOTS; ++s) {
      if (b.slot(s).state == Slot::OPEN) {
        open = true;
        if (b.slot(s).due <= b.now() && b.may_fill(s) && (due < 0 || rng() % 4 == 0))
          due = int(s);
      }
    }
    a.fill = due;
    const uint32_t bank = (rng() % 100 < l.one_bank_pct) ? 0 : rng() % TB;
    const uint32_t row = rng() % l.rows, x = rng() % 100;
    if (want) {
      // the L1 waits for its fills and for the queued allocations, not for the updates
      if (!open && b.ref().alloc_empty()) {
        for (uint32_t k = 0; k < TB; ++k)
          inval_queued += b.ref().queued(k) != 0;
        a.fill = -1;
        a.invalidate = true;
        want = false;
      } else {
        ++inval_waits;
      }
    }
    if (!a.invalidate && !want && x < l.new_pct) {
      if (!b.ref().can_alloc(bank)) {
        ++refused;
      } else {
        const uint64_t words = (rng() % 100 < l.store_pct) ? (rng() | 1) & ALL_WORDS : 0;
        const int way = b.free_way(bank, row);
        int s = -1;
        if (way < 0) {
          // the set is full: one of its own ways and that way's slot
          const auto& w = b.ref().way(bank, row, rng() % WAYS);
          if (b.slot(w.slot).state == Slot::RESIDENT && !b.ref().alloc_holds(w.slot) && int(w.slot) != a.fill) {
            Act n;
            n.kind = Act::NEW;
            n.bank = bank;
            n.row = row;
            n.way = b.slot(w.slot).way;
            n.slot = w.slot;
            n.line = b.new_line();
            n.words = words;
            n.fill = a.fill;
            n.due = b.now() + 1 + rng() % l.lat_max;
            a = n;
          }
        } else {
          for (uint32_t k = 0; k < 8 && s < 0; ++k) {
            const uint32_t c = rng() % SLOTS;
            const Slot& q = b.slot(c);
            if (int(c) != a.fill && !b.ref().alloc_holds(c)
                && (q.state == Slot::FREE || (q.state == Slot::RESIDENT && b.ref().can_push(q.bank, 1))))
              s = int(c);
          }
          if (s >= 0) {
            Act n = b.new_in(bank, row, s, words);
            n.fill = a.fill;
            n.due = b.now() + 1 + rng() % l.lat_max;
            a = n;
          }
        }
      }
    } else if (!a.invalidate && x < l.new_pct + l.words_pct) {
      for (uint32_t k = 0; k < 8 && a.kind == Act::NONE; ++k) {
        const uint32_t c = rng() % SLOTS;
        const Slot& q = b.slot(c);
        if (q.state == Slot::RESIDENT && !b.ref().alloc_holds(c) && b.ref().can_push(q.bank, 1) && int(c) != a.fill) {
          a.kind = Act::WORDS;
          a.slot = c;
          a.words = rng() & ALL_WORDS;
          a.set = rng() % 3 != 0;
          if (a.words == 0)
            a.words = 1;
        }
      }
    }
    for (uint32_t k = 0; k < TB; ++k)
      b.fill_row(k, rng() % l.rows);
    b.cycle(a);
  }
  if (l.invalidate_every) {
    b.check(inval_queued != 0, "no invalidate met queued updates");
    b.check(inval_waits != 0, "no invalidate had to wait");
  }
  std::printf("random: %u cycles, a new line waited %lu times for its bank's queue\n", cycles, (unsigned long)refused);
  b.settle();
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench b;
  b.idle(ROWS + 4);
  for (uint32_t bank = 0; bank < TB; ++bank) {
    for (uint32_t other = 0; other < TB; ++other) {
      if (other == bank)
        continue;
      old_tag_waits(b, bank, other, false);
      old_tag_waits(b, bank, other, true);
    }
  }
  std::printf("old tag's clear held back: %lu errors\n", (unsigned long)b.errors());
  same_slot_again(b, false);
  same_slot_again(b, true);
  std::printf("one slot again and again: %lu errors\n", (unsigned long)b.errors());
  random_load(b, Load{100, 0, 0, 1, ROWS, 0, 0}, 40000);
  random_load(b, Load{70, 30, 25, 60, ROWS, 0, 3000}, 60000);
  random_load(b, Load{50, 50, 45, 3, 4, 50, 400}, 60000);
  random_load(b, Load{60, 80, 40, 1, 2, 70, 150}, 60000);
  std::printf("%s: %lu checks, %lu errors\n", b.errors() ? "FAILED" : "PASSED", (unsigned long)b.checks(), (unsigned long)b.errors());
  return b.errors() != 0;
}
