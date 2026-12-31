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

#include <cstdint>
#include <vector>
#include "packet_ref.h"

// Golden of VX_noc_fence_join: at the edge of an SM, one fence of the SM
// becomes one fence per home that holds something it must wait for, and their
// acknowledgements become the one answer.

namespace fence_ref {

struct Cfg {
  uint32_t homes   = 1;   // slices of all partitions
  uint32_t entries = 4;   // fences that may be open
};

inline bool is_fence(uint32_t op) {
  return op == packet_ref::FENCE || op == packet_ref::FLUSH || op == packet_ref::INV;
}

// Both halves decide on the state at the start of a cycle: call the request
// half first, then answer() and answered(), then acked().
class JoinRef {
public:
  explicit JoinRef(const Cfg& cfg) : cfg_(cfg) { this->reset(); }

  void reset() {
    written_.assign(cfg_.homes, false);
    todo_.assign(cfg_.homes, false);
    entries_.assign(cfg_.entries, Entry{});
    head_ = count_ = 0;
    copying_ = false;
  }

  // Request half. While copies of a fence are left, nothing else goes on.
  bool copying() const { return copying_; }
  bool can_take() const { return !copying_ && count_ < cfg_.entries; }

  // The entry of the copies leaving now, and the home of the next one.
  uint32_t entry() const { return last_; }
  uint32_t copy_home() const {
    uint32_t h = 0;
    while (!todo_.at(h))
      ++h;
    return h;
  }

  // A packet that is no fence went on.
  void passed(uint32_t op, uint32_t home) {
    if (packet_ref::has_payload(op))
      written_.at(home) = true;
  }

  // Returns the entry in which the caller keeps what the answer needs.
  uint32_t take(uint32_t op, uint64_t now) {
    last_ = (head_ + count_) % cfg_.entries;
    ++count_;
    if (op == packet_ref::FENCE) {
    #ifdef NOC_TEST_FENCE_ONE_HOME   // a broken join, which a test must notice
      todo_.at(0) = true;
    #else
      todo_ = written_;
    #endif
    } else {
      todo_.assign(cfg_.homes, true);
    }
    written_.assign(cfg_.homes, false);
    copying_ = this->left();
    entries_.at(last_) = {0, now, copying_};
    return last_;
  }

  void copied() {
    todo_.at(this->copy_home()) = false;
    ++entries_.at(last_).open;
    if (!this->left()) {
      copying_ = false;
      entries_.at(last_).copying = false;
    }
  }

  // Reply half: the fences are answered in their order.
  bool answer(uint64_t now) const {
    auto& e = entries_.at(head_);
    return count_ != 0 && e.taken < now && !e.copying && e.open == 0;
  }
  uint32_t answer_entry() const { return head_; }

  void answered() {
    head_ = (head_ + 1) % cfg_.entries;
    --count_;
  }

  void acked(uint32_t entry) { --entries_.at(entry).open; }

  bool idle() const { return count_ == 0; }

private:
  struct Entry {
    uint32_t open = 0;       // copies without an acknowledgement
    uint64_t taken = 0;
    bool     copying = false;
  };

  bool left() const {
    for (bool b : todo_) {
      if (b)
        return true;
    }
    return false;
  }

  Cfg cfg_;
  std::vector<bool>  written_;   // homes written since the last fence
  std::vector<bool>  todo_;
  std::vector<Entry> entries_;
  uint32_t head_ = 0, count_ = 0, last_ = 0;
  bool copying_ = false;
};

} // namespace fence_ref
