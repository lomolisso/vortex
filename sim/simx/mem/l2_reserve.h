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
#include <vector>

namespace vortex {

// The reservations of a lane. A station holds one, of a line of its sets, and
// refuses it to other harts, else nobody's store-conditional may ever succeed.
//
// Of the harts that have failed the one with the lowest ticket is marked: it
// waits for the station. The hart that had the station last comes after all
// others. A free station is open to everybody until the marked hart has failed
// once more, and from then on is kept for it: kept from the start, it would
// stand idle until that hart comes back. The marked hart takes a held one when
// it has failed 15 times more, because the holder may have left. That count is 0
// whenever a hart takes the station, so a holder that is still there finishes. A
// holder that reads again instead of storing, while a hart waits, gives it up.
//
// The mark ends when its hart takes the station, and all harts are dealt new
// tickets then, or when a hart takes it and nobody waits. A hart that takes it
// before the marked one leaves the tickets alone, because that one keeps its
// place by them. They are random because a fixed order can fall into step with
// the harts: a few fast ones then take the station whenever a slow one would be
// next.
//
// The marked hart may have left too. If it has not failed again it keeps nobody
// out. Else its mark ends when the lane counts 2^span failures without one of
// its own. The span grows each time, and so exceeds what one try takes however
// many harts there are. It is short again when a marked hart takes the station
// and has seen nobody else fail.
//
// A program that ends may leave a station held or marked for a hart that never
// comes back. The flush after it clears them all, or a hart of the next program
// that tries only once would fail for no reason of its own.
// The RTL form is hw/rtl/l2/VX_l2_reserve.sv.
class L2Reserve {
public:
  explicit L2Reserve(uint32_t stations) : stations_(stations) {}

  void load_reserved(uint32_t set, uint64_t addr, uint64_t hart) {
    auto& st = this->at(set);
    bool own = st.valid && st.hart == hart;
    if (own && st.marked) {
      st.valid = false;
      return;
    }
    bool open = !st.valid && (!st.marked || st.fails == 0);
    bool due  = st.marked && st.mark == hart && (!st.valid || st.fails == HELD);
    if (own || open || due) {
      if (!own && (due || !st.marked))
        st.deal = draw_;
      st.valid = true;
      st.addr = addr;
      st.hart = hart;
    }
    if (due) {
      st.marked = false;
      if (st.alone)
        st.span = FIRST;
    }
  }

  // Whether it fails.
  bool store_conditional(uint32_t set, uint64_t addr, uint64_t hart) {
    auto& st = this->at(set);
    if (st.valid && st.hart == hart) {
      st.valid = false;
      if (st.addr == addr)
        return false;
    }
    bool over = st.marked && st.age == 2;
    ++failures_;
    draw_ = (draw_ >> 1) ^ ((draw_ & 1) ? 0x80200003u : 0);
    for (auto& s : stations_) {
      bool passes = (failures_ & ((1u << s.span) - 1)) == 0;
      s.age = std::min(s.age + passes, 2u);
    }
    if (st.marked && st.mark == hart) {
      st.fails = std::min(st.fails + 1, HELD);
      st.age = 0;
    } else if (!st.marked || over || this->before(st, hart)) {
      if (over)
        st.span = std::min(st.span + 1, SPANS - 1);
      if (!st.marked || over)
        st.fails = 0;
      st.age = 0;
      st.marked = true;
      st.mark = hart;
      st.alone = true;
    } else {
      st.alone = false;
    }
    return true;
  }

  // Of anybody, and any other atomic.
  void store(uint32_t set, uint64_t addr) {
    auto& st = this->at(set);
    st.valid = st.valid && st.addr != addr;
  }

  void clear() {
    for (auto& st : stations_) {
      st.valid = st.marked = false;
      st.span = FIRST;
    }
  }

private:
  static constexpr uint32_t HELD  = 15;   // failures that take a held station
  static constexpr uint32_t FIRST = 3;    // the shortest span
  static constexpr uint32_t SPANS = 24;   // width of the count of failures
  static constexpr uint32_t TICKET = 10;  // bits

  struct Station {
    bool     valid = false;
    uint64_t addr = 0, hart = 0;    // the holder, or the last one
    uint32_t deal = 0;              // the draw the tickets are from
    bool     marked = false;
    uint64_t mark = 0;
    bool     alone = false;         // nobody else has failed since the mark was set
    uint32_t fails = 0;             // of marked harts since a hart last took the station, but the first
    uint32_t span = FIRST;          // 2^span failures of the lane end the mark
    uint32_t age = 0;               // how often they have passed since the marked hart failed
  };

  Station& at(uint32_t set) { return stations_[set % stations_.size()]; }

  // Each bit is the parity of a random half of the number's bits, so tickets
  // are spread evenly also for harts with numbers alike.
  static uint32_t ticket(uint32_t deal, uint64_t hart) {
    uint32_t t = 0;
    for (uint32_t i = 0; i < TICKET; ++i)
      t |= uint32_t(__builtin_parityll(hart & (deal >> i)) ^ ((deal >> (31 - i)) & 1)) << i;
    return t;
  }

  // Whether a hart comes before the marked one.
  static bool before(const Station& st, uint64_t hart) {
    return hart != st.hart
        && (st.mark == st.hart || ticket(st.deal, hart) < ticket(st.deal, st.mark));
  }

  std::vector<Station> stations_;
  uint32_t failures_ = 0;
  uint32_t draw_ = 1;               // steps with every failure, comes back after 2^32 - 1
};

} // namespace vortex
