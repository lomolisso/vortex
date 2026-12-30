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

#include <array>
#include <cstdint>
#include <deque>
#include <utility>

// Golden model of a credited link (hw/rtl/noc/VX_link.sv, sim/simx/mem/noc_link.h):
// one sender, wires that cannot stall, one receiver. SimX runs TxRef and RxRef
// themselves; the RTL bench compares the hardware with LinkRef every cycle.
//
// Settings are independent: a flit crosses in `ser` phits, the link clock is
// the core clock divided by clk_div or multiplied by clk_mul (synchronous,
// phase aligned), and `stages` flops each way run on the link clock. A slow
// link starts a phit only at a link edge, a cycle that divides by clk_div.
//
// Timing, in core cycles with T = ser * clk_div / clk_mul: a flit sent from
// cycle t on is in the receiver's buffer at t + T + stages. A flit taken from
// the buffer in cycle p frees a credit the sender can use at the first link
// edge from p on, plus one link cycle and the stages back.

namespace link_ref {

constexpr uint32_t MAX_CLASSES = 4;

inline uint32_t pow2_up(uint32_t v) {
  uint32_t p = 1;
  while (p < v)
    p <<= 1;
  return p;
}

struct LinkCfg {
  uint32_t classes = 1;
  uint32_t ser     = 1;
  uint32_t clk_div = 1;
  uint32_t clk_mul = 1;
  uint32_t stages  = 0;
  std::array<uint32_t, MAX_CLASSES> credits{};   // flits of buffer per class
  std::array<uint32_t, MAX_CLASSES> max_len{};   // flits of the longest packet per class

  uint32_t flit_cycles() const { return ser * clk_div / clk_mul; }
  uint32_t wire_cycles() const { return stages * clk_div / clk_mul; }
  // From a flit's start to the start its credit allows, if it is taken at once.
  uint32_t round_trip() const { return this->flit_cycles() + clk_div + 2 * this->wire_cycles(); }

  // Buffer that keeps a link busy with packets of up to `len` flits.
  uint32_t full_rate_credits(uint32_t len) const {
    uint32_t t = this->flit_cycles();
    return pow2_up((this->round_trip() + t - 1) / t + len - 1);
  }

  // nullptr, or why no such link can be built.
  const char* refused() const {
    if (classes < 1 || classes > MAX_CLASSES)
      return "1 to 4 classes";
    if (ser < 1 || clk_div < 1 || clk_mul < 1)
      return "serialisation and clock ratio must be at least 1";
    if (clk_div != 1 && clk_mul != 1)
      return "the link clock is a multiple or a fraction of the core clock";
    if (ser % clk_mul != 0 || stages % clk_mul != 0)
      return "a flit and the wires must take whole core cycles";
    for (uint32_t c = 0; c < classes; ++c) {
      if (max_len[c] < 1 || credits[c] < max_len[c])
        return "fewer credits than the longest packet: its tail would never leave";
      if ((credits[c] & (credits[c] - 1)) != 0)
        return "credits must be a power of two";
    }
    return nullptr;
  }
};

// The sending end: round robin per flit over the classes that have a flit and
// a credit. A flit occupies its input until its last cycle on the wires.
class TxRef {
public:
  struct Cycle {
    int start;   // class whose flit starts this cycle, or -1
    int done;    // class whose input is taken this cycle, or -1
  };

  explicit TxRef(const LinkCfg& cfg) : cfg_(cfg) { this->reset(); }

  void reset() {
    credits_ = cfg_.credits;
    last_ = cfg_.classes - 1;
    cur_  = -1;
    left_ = 0;
  }

  // A returned credit counts from the cycle it is added in.
  void credit(uint32_t c) { ++credits_[c]; }

  Cycle tick(uint64_t now, uint32_t valid) {
    Cycle r{-1, -1};
    if (cur_ < 0 && now % cfg_.clk_div == 0) {
      for (uint32_t k = 1; k <= cfg_.classes; ++k) {
        uint32_t c = (last_ + k) % cfg_.classes;
        if (((valid >> c) & 1) && credits_[c] != 0) {
          --credits_[c];
          last_ = c;
          cur_  = int(c);
          left_ = cfg_.flit_cycles();
          r.start = cur_;
          break;
        }
      }
    }
    if (cur_ >= 0 && --left_ == 0) {
      r.done = cur_;
      cur_ = -1;
    }
    return r;
  }

  bool idle() const { return cur_ < 0; }

  // No flit on the wires or in the receiver's buffer, and no credit on its
  // way back: whatever was sent has been taken.
  bool empty() const { return this->idle() && credits_ == cfg_.credits; }

  uint32_t credits(uint32_t c) const { return credits_[c]; }

private:
  LinkCfg cfg_;
  std::array<uint32_t, MAX_CLASSES> credits_;
  uint32_t last_;
  int      cur_;
  uint32_t left_;
};

// The receiving end: a buffer per class that shows its head once the whole
// packet is there, so a slow link never holds what follows it in mid-packet.
class RxRef {
public:
  explicit RxRef(const LinkCfg& cfg) : cfg_(cfg) { this->reset(); }

  void reset() {
    for (auto& f : tail_)
      f.clear();
    packets_.fill(0);
    owed_.fill(0);
    sent_.fill(0);
  }

  // An arrived flit can be taken in the cycle it is pushed in.
  void push(uint32_t c, bool tail) {
    tail_[c].push_back(tail);
    packets_[c] += tail;
  }

  bool valid(uint32_t c) const { return packets_[c] != 0; }

  // The head of class c leaves; at most one per class and cycle.
  void pop(uint32_t c) {
    packets_[c] -= tail_[c].front();
    tail_[c].pop_front();
    ++owed_[c];
  }

  // Whether the credit wire of class c takes a credit from this cycle on: one
  // per link cycle, for a flit taken by now. May be asked again after a pop.
  bool credit(uint64_t now, uint32_t c) {
    if (owed_[c] == 0 || now % cfg_.clk_div != 0 || sent_[c] == now + 1)
      return false;
    --owed_[c];
    sent_[c] = now + 1;
    return true;
  }

  // From a credit's first cycle on the wires to the cycle it counts in.
  uint32_t credit_cycles() const { return cfg_.clk_div + cfg_.wire_cycles(); }

  // Credits still have to go out.
  bool owes() const {
    for (uint32_t c = 0; c < cfg_.classes; ++c) {
      if (owed_[c] != 0)
        return true;
    }
    return false;
  }

private:
  LinkCfg cfg_;
  std::array<std::deque<bool>, MAX_CLASSES> tail_;
  std::array<uint32_t, MAX_CLASSES> packets_;
  std::array<uint32_t, MAX_CLASSES> owed_;   // credits not yet on the wires
  std::array<uint64_t, MAX_CLASSES> sent_;   // cycle of the last credit, plus 1
};

// A whole link, one call per core cycle from reset on.
template <typename Data>
class LinkRef {
public:
  struct Flit {
    Data data{};
    bool head = false;
    bool tail = false;
  };

  struct In {
    uint32_t valid = 0;               // per class; held until taken
    std::array<Flit, MAX_CLASSES> flit;
    uint32_t out_ready = 0;
  };

  struct Out {
    bool empty = false;               // at the start of the cycle, see TxRef::empty
    uint32_t in_ready = 0;            // per class: the input is taken this cycle
    uint32_t valid = 0;
    std::array<Flit, MAX_CLASSES> flit;
  };

  explicit LinkRef(const LinkCfg& cfg) : cfg_(cfg), tx_(cfg), rx_(cfg) {}

  Out tick(const In& in) {
    Out out;
    while (!credit_.empty() && credit_.front().first == now_) {
      for (uint32_t c = 0; c < cfg_.classes; ++c) {
        if ((credit_.front().second >> c) & 1)
          tx_.credit(c);
      }
      credit_.pop_front();
    }
    while (!wire_.empty() && wire_.front().due == now_) {
      auto& w = wire_.front();
      rx_.push(w.cls, w.flit.tail);
      buf_[w.cls].push_back(w.flit);
      wire_.pop_front();
    }

    out.empty = tx_.empty();
    auto s = tx_.tick(now_, in.valid);
    if (s.start >= 0)
      wire_.push_back({now_ + cfg_.flit_cycles() + cfg_.wire_cycles(), uint32_t(s.start), in.flit[s.start]});
    if (s.done >= 0)
      out.in_ready = 1u << s.done;

    for (uint32_t c = 0; c < cfg_.classes; ++c) {
      if (rx_.valid(c)) {
        out.valid |= 1u << c;
        out.flit[c] = buf_[c].front();
      }
    }
    uint32_t wires = 0;
    for (uint32_t c = 0; c < cfg_.classes; ++c) {
      if ((out.valid & in.out_ready) >> c & 1) {
        rx_.pop(c);
        buf_[c].pop_front();
      }
      if (rx_.credit(now_, c))
        wires |= 1u << c;
    }
    if (wires != 0)
      credit_.emplace_back(now_ + rx_.credit_cycles(), wires);
    ++now_;
    return out;
  }

  uint64_t now() const { return now_; }

private:
  struct Wire {
    uint64_t due;
    uint32_t cls;
    Flit     flit;
  };

  LinkCfg cfg_;
  TxRef   tx_;
  RxRef   rx_;
  uint64_t now_ = 0;
  std::deque<Wire> wire_;
  std::deque<std::pair<uint64_t, uint32_t>> credit_;
  std::array<std::deque<Flit>, MAX_CLASSES> buf_;
};

} // namespace link_ref
