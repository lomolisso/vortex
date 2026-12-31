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

// Decision stage of one lane of an L2 slice: tags, sector states, replacement
// and miss entries. The C++ form of hw/rtl/l2/VX_l2_decide.sv, which passes one
// operation per cycle; here an operation takes effect when it is in D2.

#include <VX_config.h> // before packet_ref.h, whose address map takes its settings from it
#include <packet_ref.h>

#include <cassert>
#include <vector>

namespace vortex {

// Free places of a table as in VX_l2_free.sv: the next one is found a cycle
// ahead, so it is never the one on offer.
class L2Free {
public:
  explicit L2Free(uint32_t size) : free_(size, true) {}

  bool     valid() const { return valid_; }
  uint32_t index() const { assert(valid_); return index_; }
  uint32_t take() { taken_ = true; return this->index(); }
  void     give(uint32_t i) { given_.push_back(i); }

  // A tick changes nothing.
  bool still() const { return valid_ && !taken_ && given_.empty(); }

  void tick() {
    uint32_t other = 0;
    while (other < free_.size() && (!free_[other] || (valid_ && other == index_)))
      ++other;
    for (uint32_t i : given_)
      free_[i] = true;
    given_.clear();
    if (taken_)
      free_[index_] = false;
    if (taken_ || !valid_) {
      valid_ = (other < free_.size());
      index_ = other;
    }
    taken_ = false;
  }

private:
  std::vector<bool> free_;
  std::vector<uint32_t> given_;
  uint32_t index_ = 0;
  bool     valid_ = false, taken_ = false;
};

///////////////////////////////////////////////////////////////////////////////

class L2Decide {
public:
  using Home = packet_ref::Home;

  // VX_l2_pkg::l2_kind_e
  enum Kind : uint32_t { LOOK = 0, AGAIN = 1, FILL = 2, WALK = 3, MARK = 4 };

  struct Op {
    Kind     kind = LOOK;
    uint32_t set = 0, way = 0;          // look and walk; walk
    uint64_t addr = 0;                  // look
    Home     home;
    uint32_t ent = 0;                   // again, fill
    uint32_t smask = 0, need = 0;       // need: sectors that have to be there
    bool     store = false, nokeep = false;
  };

  struct Result {
    bool     go = false, wait = false;  // takes effect now, or joins the waiting requests of `ent`
    bool     enters = false;            // took an entry
    bool     last = false;              // and here one ends
    bool     miss = false;              // put a new line into a way
    bool     evict = false;
    uint32_t set = 0, way = 0, ent = 0;
    uint32_t fetch = 0, dirty = 0;
    uint64_t evict_addr = 0;
    Home     evict_home;
  };

  L2Decide(uint32_t sets, uint32_t ways, uint32_t entries, uint32_t fetch_bytes)
    : ways_(ways), per_block_(fetch_bytes / packet_ref::SECTOR_SIZE)
    , sets_(sets, Set(ways)), ents_(entries), free_(entries) {}

  // ways of this set that a miss holds
  uint32_t busy(uint32_t set) const {
    uint32_t n = 0;
    for (auto& w : sets_[set].way)
      n += (w.ent >= 0);
    return n;
  }

  // Whether some of these sectors, or of the blocks fetched for them, are on
  // the way. A request waits for whole blocks: with the last one the entry ends.
  bool     coming(uint32_t ent, uint32_t smask) const { return ents_[ent].coming & this->blocks(smask); }
  uint32_t used() const { return used_; }
  bool     idle() const { return used_ == 0 && free_.still(); }
  void     tick() { free_.tick(); }

  Result pass(const Op& op) {
    Result r;
    if (op.kind == MARK)
      return r;
    bool look = (op.kind == LOOK), again = (op.kind == AGAIN), fill = (op.kind == FILL);
    r.set = (again || fill) ? ents_[op.ent].set : op.set;
    Set& set = sets_[r.set];

    int way = -1;
    if (look) {
      for (uint32_t w = 0; w < ways_; ++w) {
        if (set.way[w].used() && set.way[w].addr == op.addr)
          way = w;
      }
    } else {
      way = (op.kind == WALK) ? op.way : ents_[op.ent].way;
    }

    if (op.kind == WALK) {
      Way& w = set.way[way];
      r.way = way;
      this->evict(w, r);
      w.there = w.dirty = 0;
      return r;
    }

    r.miss = (way < 0);
    uint32_t there = r.miss ? 0 : set.way[way].there;
    Entry* e = (!r.miss && set.way[way].ent >= 0) ? &ents_[set.way[way].ent] : nullptr;
    uint32_t held = e ? e->held : 0;
    r.wait  = look && ((held & op.smask) || (op.need & ~there));
    r.go    = (look && !r.wait) || again;
    // A held sector is on its way, or a waiting store fills all of it: a fetch
    // of its own would come after that store and undo it. What is fetched beside
    // the needed sectors is held as well.
    uint32_t lacks = look ? ~(there | held) : 0;
    r.fetch = this->blocks(op.need & lacks) & lacks;

    if (r.miss) {
      way = this->victim(set);
      Way& w = set.way[way];
      this->evict(w, r);
      w = Way();
      w.addr = op.addr;
      w.home = op.home;
    }
    Way& w = set.way[way];
    r.way = way;
    if (r.fetch && !e) {
      r.enters = true;
      w.ent = free_.take();
      e = &ents_[w.ent];
      *e = Entry();
      e->set = r.set;
      e->way = way;
      ++used_;
    }
    r.ent = look ? (e ? uint32_t(w.ent) : 0) : op.ent;

    if (e) {
      e->coming = (e->coming | r.fetch) & ~(fill ? op.smask : 0);
      e->held |= r.wait ? (op.smask | r.fetch) : 0;
      e->waiting += r.wait;
      if (again && --e->waiting == 0) {
        assert(e->coming == 0);
        r.last = true;
        free_.give(w.ent);
        w.ent = -1;
        --used_;
      }
    }
    if (fill || (r.go && op.store))
      w.there |= op.smask;
    if (r.go && op.store)
      w.dirty |= op.smask;
    // A line that is not to be kept goes first, unless others had it before.
    if (!fill && (r.miss || !op.nokeep))
      this->order(set, way, op.nokeep);
    return r;
  }

private:
  struct Way {
    uint64_t addr = 0;
    Home     home;
    uint32_t there = 0, dirty = 0;
    int      ent = -1;
    bool used() const { return there != 0 || ent >= 0; }
  };

  struct Set {
    std::vector<Way> way;
    uint32_t older = 0;                 // tree, bit n-1 of node n: the older half is the upper one
    explicit Set(uint32_t ways) : way(ways) {}
  };

  struct Entry {
    uint32_t set = 0, way = 0;
    uint32_t coming = 0;                // sectors on the way
    uint32_t held = 0;                  // sectors for which a waiting request comes first
    uint32_t waiting = 0;               // requests, until they pass again
  };

  // all sectors of the blocks that hold one of these
  uint32_t blocks(uint32_t smask) const {
    uint32_t all = 0, block = (1u << per_block_) - 1;
    for (uint32_t s = 0; s < packet_ref::SECTORS; s += per_block_)
      all |= ((smask >> s) & block) ? (block << s) : 0;
    return all;
  }

  void evict(const Way& w, Result& r) {
    r.evict      = (w.dirty != 0);
    r.dirty      = w.dirty;
    r.evict_addr = w.addr;
    r.evict_home = w.home;
  }

  // An empty way, else down the tree past the ways that a miss holds.
  uint32_t victim(const Set& s) const {
    for (uint32_t w = 0; w < ways_; ++w) {
      if (!s.way[w].used())
        return w;
    }
    std::vector<bool> shut(2 * ways_);
    for (uint32_t w = 0; w < ways_; ++w)
      shut[ways_ + w] = (s.way[w].ent >= 0);
    for (uint32_t n = ways_ - 1; n >= 1; --n)
      shut[n] = shut[2 * n] && shut[2 * n + 1];
    assert(!shut[1]);
    uint32_t n = 1;
    while (n < ways_) {
      bool up = (((s.older >> (n - 1)) & 1) || shut[2 * n]) && !shut[2 * n + 1];
      n = 2 * n + up;
    }
    return n - ways_;
  }

  // Makes the way the next one to go, or the last.
  void order(Set& s, uint32_t way, bool first) {
    for (uint32_t n = way + ways_; n > 1; n /= 2) {
      bool older = ((n & 1) == uint32_t(first));
      uint32_t bit = 1u << (n / 2 - 1);
      s.older = older ? (s.older | bit) : (s.older & ~bit);
    }
  }

  uint32_t ways_, per_block_;           // sectors of a block
  std::vector<Set>   sets_;
  std::vector<Entry> ents_;
  L2Free   free_;
  uint32_t used_ = 0;
};

} // namespace vortex
