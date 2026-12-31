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

#include <assert.h>
#include <stdint.h>
#include <memory>
#include <ostream>
#include <vector>
#include <bitvector.h>

namespace vortex {

enum class ArbiterType {
  Priority,
  RoundRobin,
  GTO
};

inline std::ostream &operator<<(std::ostream &os, const ArbiterType& type) {
  switch (type) {
  case ArbiterType::Priority:   os << "Priority"; break;
  case ArbiterType::RoundRobin: os << "RoundRobin"; break;
  case ArbiterType::GTO:        os << "GTO"; break;
  default: assert(false);
  }
  return os;
}

// An arbitration policy. As in the RTL arbiters, whose state moves on
// grant_valid && grant_ready, choosing a winner changes nothing: a winner whose
// output is blocked keeps its turn, and accept() records the one that went.
class IArbiterImpl {
public:
  IArbiterImpl() {}
  virtual ~IArbiterImpl() {}
  virtual uint32_t choose(const BitVector<>& requests) const = 0;
  virtual void accept(uint32_t winner) = 0;
  virtual void reset() = 0;
};

class PriorityArbiter : public IArbiterImpl {
public:
  PriorityArbiter(uint32_t size) : size_(size) {}

  uint32_t choose(const BitVector<>& requests) const override {
    assert(requests.size() == size_);
    for (uint32_t i = 0; i < size_; ++i) {
      if (requests.test(i))
        return i;
    }
    return -1;
  }

  void accept(uint32_t) override {}

  void reset() override {}

private:
  uint32_t size_;
};

class RoundRobinArbiter : public IArbiterImpl {
public:
  RoundRobinArbiter(uint32_t size) : size_(size) {
    this->reset();
  }

  uint32_t choose(const BitVector<>& requests) const override {
    assert(requests.size() == size_);
    for (uint32_t i = 0; i < size_; ++i) {
      uint32_t idx = (next_ + i) % size_;
      if (requests.test(idx))
        return idx;
    }
    return -1;
  }

  void accept(uint32_t winner) override {
    next_ = (winner + 1) % size_;
  }

  void reset() override {
    next_ = 0;
  }

private:
  uint32_t size_;
  uint32_t next_; // first to be asked
};

// The arbiter of VX_scoreboard. The last one granted wins whenever it asks. Else it
// is round robin among up to 8 and the least recently granted among more; a win of
// the last one granted does not move that order.
class GTOArbiter : public IArbiterImpl {
public:
  GTOArbiter(uint32_t size) : size_(size) {
    this->reset();
  }

  uint32_t choose(const BitVector<>& requests) const override {
    assert(requests.size() == size_);
    if (last_grant_ < size_ && requests.test(last_grant_))
      return last_grant_;
    for (uint32_t g : order_) {
      if (requests.test(g))
        return g;
    }
    return -1;
  }

  void accept(uint32_t winner) override {
    if (winner == last_grant_)
      return;
    if (size_ > 8) {
      for (uint32_t i = 0; i < size_; ++i) {
        if (order_.at(i) == winner) {
          order_.erase(order_.begin() + i);
          break;
        }
      }
      order_.push_back(winner);
    } else {
      for (uint32_t j = 0; j < size_; ++j) {
        order_.at(j) = (winner + 1 + j) % size_;
      }
    }
    last_grant_ = winner;
  }

  void reset() override {
    order_.resize(size_);
    for (uint32_t i = 0; i < size_; ++i) {
      order_.at(i) = (size_ > 8) ? (size_ - 1 - i) : i;
    }
    last_grant_ = -1u;
  }

private:
  uint32_t size_;
  std::vector<uint32_t> order_; // who wins next, first to last
  uint32_t last_grant_;
};

// Owns its state and cannot be copied: a container filled with copies of one
// arbiter would let them share it.
class Arbiter {
public:
  Arbiter(ArbiterType type = ArbiterType::Priority, uint32_t size = 0) {
    switch (type) {
    case ArbiterType::Priority:
      impl_ = std::make_unique<PriorityArbiter>(size);
      break;
    case ArbiterType::RoundRobin:
      impl_ = std::make_unique<RoundRobinArbiter>(size);
      break;
    case ArbiterType::GTO:
      impl_ = std::make_unique<GTOArbiter>(size);
      break;
    default:
      assert(false);
    }
  }

  // The winner, -1 without a request.
  uint32_t choose(const BitVector<>& requests) const {
    return impl_->choose(requests);
  }

  // The chosen one went.
  void accept(uint32_t winner) {
    impl_->accept(winner);
  }

  void reset() {
    impl_->reset();
  }

private:
  std::unique_ptr<IArbiterImpl> impl_;
};

// The arbitration of VX_stream_arb with more inputs than outputs. Input i leaves
// by output i % O. The outputs share one arbiter over the rows of O inputs: every
// output offers its input of the winning row, and the turn moves once an output
// that can take a packet sees a winner, whether or not the row had one for it.
class StreamArbiter {
public:
  StreamArbiter(ArbiterType type, uint32_t num_inputs, uint32_t num_outputs)
    : num_inputs_(num_inputs)
    , num_outputs_(num_outputs)
    , num_rows_((num_inputs + num_outputs - 1) / num_outputs)
    , arbiter_(type, num_rows_)
  {}

  uint32_t num_rows() const { return num_rows_; }

  uint32_t input_of(uint32_t row, uint32_t output) const {
    return row * num_outputs_ + output;
  }

  // valid(i): input i has a packet; ready(o): output o can take one;
  // send(i, o): input i's packet leaves by output o.
  template <typename Valid, typename Ready, typename Send>
  void arbitrate(const Valid& valid, const Ready& ready, const Send& send) {
    BitVector<> requests(num_rows_);
    for (uint32_t i = 0; i < num_inputs_; ++i) {
      if (valid(i))
        requests.set(i / num_outputs_);
    }
    if (!requests.any())
      return;
    uint32_t row = arbiter_.choose(requests);
    bool any_ready = false;
    for (uint32_t o = 0; o < num_outputs_; ++o) {
      if (!ready(o))
        continue;
      any_ready = true;
      uint32_t i = this->input_of(row, o);
      if (i < num_inputs_ && valid(i))
        send(i, o);
    }
    if (any_ready)
      arbiter_.accept(row);
  }

  void reset() {
    arbiter_.reset();
  }

private:
  uint32_t num_inputs_;
  uint32_t num_outputs_;
  uint32_t num_rows_;
  Arbiter arbiter_;
};

} // namespace vortex
