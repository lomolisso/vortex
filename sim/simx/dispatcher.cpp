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

#include "dispatcher.h"
#include "core.h"

using namespace vortex;

Dispatcher::Dispatcher(const SimContext& ctx, const char* name, Core* core, uint32_t queue_size, bool out_buf, uint32_t block_size, uint32_t num_lanes)
  : SimObject<Dispatcher>(ctx, name)
  // the queue's output register holds one instruction more
  , Inputs(VX_CFG_ISSUE_WIDTH, SimChannel<instr_trace_t*>(this, queue_size + 1))
  , Outputs(block_size, SimChannel<instr_trace_t*>(this, out_buf ? 2 : 1))
  , core_(core)
  , queue_size_(queue_size)
  , out_buf_(out_buf)
  , block_size_(block_size)
  , num_lanes_(num_lanes)
  , num_blocks_(VX_CFG_ISSUE_WIDTH / block_size)
  , num_packets_(VX_CFG_NUM_THREADS / num_lanes)
  , batch_idx_(0)
  , last_batch_(num_blocks_ - 1)
  , block_pids_(block_size, 0)
  , released_(VX_CFG_ISSUE_WIDTH, 0)
{}

Dispatcher::~Dispatcher() {}

void Dispatcher::on_reset() {
  this->tick_wake();
  batch_idx_ = 0;
  last_batch_ = num_blocks_ - 1;
  for (auto& bp : block_pids_) {
    bp = 0;
  }
  std::fill(released_.begin(), released_.end(), 0);
}

static bool has_active(const ThreadMask& tmask, uint32_t first, uint32_t count) {
  for (uint32_t t = first; t < first + count; ++t) {
    if (tmask.test(t))
      return true;
  }
  return false;
}

// A packet narrower than 4 lanes splits a group of 4 threads, which WGATHER
// and DXA combine: their packets are all issued, active or not. As in the RTL,
// the split happens first at the SIMD width, where an inactive slice of at
// least 4 lanes is still skipped, then at the unit's lane count.
bool Dispatcher::is_issued(const instr_trace_t* trace, uint32_t pid) const {
  if (has_active(trace->tmask, pid * num_lanes_, num_lanes_))
    return true;
  if (num_lanes_ >= 4)
    return false;
  bool all_pkts = (std::get_if<WgatherType>(&trace->op_type) != nullptr);
#ifdef VX_CFG_EXT_DXA_ENABLE
  all_pkts = all_pkts || (std::get_if<DxaType>(&trace->op_type) != nullptr);
#endif
  if (!all_pkts)
    return false;
  if (VX_CFG_SIMD_WIDTH < 4)
    return true;
  uint32_t simd_first = (pid * num_lanes_) / VX_CFG_SIMD_WIDTH * VX_CFG_SIMD_WIDTH;
  return has_active(trace->tmask, simd_first, VX_CFG_SIMD_WIDTH);
}

void Dispatcher::on_tick() {
  // The next batch: the first one with an instruction after the last one taken,
  // looked up before this cycle's pops as the RTL's arbiter does.
  uint32_t next_batch = num_blocks_;
  for (uint32_t k = 1; k <= num_blocks_ && next_batch == num_blocks_; ++k) {
    const uint32_t batch = (last_batch_ + k) % num_blocks_;
    for (uint32_t b = 0; b < block_size_; ++b) {
      if (!Inputs.at(batch * block_size_ + b).empty()) {
        next_batch = batch;
        break;
      }
    }
  }

  // process inputs
  uint32_t block_sent = 0;
  for (uint32_t b = 0; b < block_size_; ++b) {
    uint32_t i = batch_idx_ * block_size_ + b;
    auto& input = Inputs.at(i);
    if (input.empty()) {
      ++block_sent;
      continue;
    }

    // check output buffer capacity — outputs are sized NUM_BLOCKS;
    // input[batch_idx*block_size + b] aggregates onto output[b].
    auto& output = Outputs.at(b);
    if (output.full())
      continue;

    auto trace = input.peek();

    // check if trace should be split
    auto new_trace = trace;
    if (num_packets_ != 1) {
      auto block_pid = block_pids_.at(b);
      // check if current block has already been processed
      if (block_pid == -1) {
        ++block_sent;
        continue;
      }
      // Compute the total number of packets we'll emit on the first call
      // for this trace (block_pid==0). Each SIMD group with any active
      // lane gets one packet; sparse divergent tmasks emit fewer than
      // num_packets_. Commit uses num_pkts to defer the scoreboard
      // release until every packet's writeback has applied — without it,
      // an eop packet that completes ahead of its peers (cache responses
      // arrive out of order) would release the destination while some
      // lanes are still stale.
      if (block_pid == 0) {
        uint32_t n_pkts = 0;
        for (uint32_t p = 0; p < num_packets_; ++p) {
          n_pkts += this->is_issued(trace, p);
        }
        trace->num_pkts = n_pkts == 0 ? 1 : n_pkts;
      }
      // calculate current packet start and end
      int start(-1), end(-1);
      for (uint32_t p = block_pid; p < num_packets_; ++p) {
        if (!this->is_issued(trace, p))
          continue;
        if (start == -1)
          start = p;
        end = p;
      }
      if (start == -1) {
        start = end = 0;
      }

      // issue partial trace
      if (start != end) {
        auto trace_alloc = core_->trace_pool().allocate(1);
        new_trace = new (trace_alloc) instr_trace_t(*trace);
        block_pids_.at(b) = start + 1;
      } else {
        block_pids_.at(b) = -1; // mark block as processed
        input.pop();
        ++block_sent;
      }
      ThreadMask tmask(VX_CFG_NUM_THREADS);
      for (int j = start * num_lanes_, n = j + num_lanes_; j < n; ++j) {
        tmask[j] = trace->tmask[j];
      }
      new_trace->tmask = tmask;
      new_trace->pid = start;
      new_trace->sop = trace->sop && (0 == block_pid);
      new_trace->eop = trace->eop && (start == end);
    } else {
      // issue the trace
      input.pop();
      ++block_sent;
    }
    DT(3, this->name() << "-pipeline dispatch: " << *new_trace);
    output.send(new_trace, out_buf_ ? 1 : 0);
    released_.at(i) = new_trace->eop;
  }

  // advance to next batch once all blocks in the current batch have been processed
  if (block_sent == block_size_) {
    if (next_batch != num_blocks_) {
      batch_idx_ = next_batch;
      last_batch_ = next_batch;
    }
    for (auto& bp : block_pids_) {
      bp = 0;
    }
    for (auto& input : Inputs) {
      if (input.size() != 0)
        return;
    }
    this->tick_sleep();
  }
};
