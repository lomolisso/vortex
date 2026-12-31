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

// The RTL slices and links under the cases of part_cases.h, with SimX's beside
// them (part_lockstep.h). Slice and links of the RTL are one model, taken once
// per slice of the GPU.

#include "VVX_part_slice_top.h"

#include <part_lockstep.h>

#include <memory>

using namespace part_bench;

namespace {

// A slice with its ends of the links.
class Box : public RtlSlice<VVX_part_slice_top, true> {
public:
  Box(const Shape& shape, const Node& self) : RtlSlice(shape, self), words_((this->setting(8) + 31) / 32) {}

  uint32_t setting(uint32_t i) {
    t_->eval();
    return t_->setting[i];
  }

  void eval() { t_->eval(); }

  // What the other end sends; true if it was something else before.
  bool connect(uint32_t link, const Box& far, uint32_t far_link) {
    const uint32_t* from = &far.t_->link_out[far_link * words_];
    uint32_t* to = &t_->link_in[link * words_];
    if (std::equal(from, from + words_, to))
      return false;
    std::copy_n(from, words_, to);
    return true;
  }

  uint64_t part_counter(uint32_t i) const { return get(t_->part_perf, i * 64, 64); }

private:
  uint32_t words_;                   // of a link's wires in one direction
};

// All of them, with the wires between them.
class Boxes {
public:
  explicit Boxes(const Shape& shape) : shape_(shape), topology_{shape.parts} {
    for (uint32_t i = 0; i < shape.parts * shape.part_slices; ++i)
      boxes_.push_back(std::make_unique<Box>(shape, Node{i / shape.part_slices, SLICE, i % shape.part_slices}));
  }

  uint32_t info(uint32_t i) { return boxes_[0]->info(i); }
  uint32_t setting(uint32_t i) { return boxes_[0]->setting(i); }
  uint64_t counter(uint32_t i, uint32_t c) const { return boxes_[i]->counter(c); }
  uint64_t part_counter(uint32_t i, uint32_t c) const { return boxes_[i]->part_counter(c); }

  void reset() {
    for (auto& b : boxes_)
      b->reset();
  }

  bool eval(const std::vector<In>& in, std::vector<Out>& out) {
    for (uint32_t i = 0; i < boxes_.size(); ++i)
      boxes_[i]->drive(in[i]);
    // A wire without flops passes a cycle's credits and flits on in that cycle.
    bool changed = true;
    for (uint32_t passes = 0; changed && passes <= 5; ++passes) {
      for (auto& b : boxes_)
        b->eval();
      changed = false;
      for (uint32_t i = 0; i < boxes_.size(); ++i) {
        for (uint32_t k = 0; k < topology_.links(); ++k) {
          auto end = topology_.far(i / shape_.part_slices, k);
          changed |= boxes_[i]->connect(k, *boxes_[end.part * shape_.part_slices + i % shape_.part_slices], end.link);
        }
      }
    }
    for (uint32_t i = 0; i < boxes_.size(); ++i)
      out[i] = boxes_[i]->read();
    return !changed;
  }

  void tick() {
    for (auto& b : boxes_)
      b->tick();
  }

private:
  Shape    shape_;
  PartTopology topology_;
  std::vector<std::unique_ptr<Box>> boxes_;
};

} // namespace

int main(int argc, char** argv) { return run_bench<Lockstep<Boxes, SimxSystem>>(argc, argv); }
