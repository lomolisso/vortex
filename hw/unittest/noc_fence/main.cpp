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

// VX_noc_fence_join between an SM and homes that take their packets in order
// but each at its own pace. Every cycle its outputs equal fence_ref::JoinRef's,
// and, without the golden, the answer of a fence finds every older write done.

#include "vl_simulator.h"
#include "VVX_noc_fence_top.h"

#include <cstdio>
#include <deque>
#include <map>
#include <random>
#include <vector>

#include <VX_config.h>
#include "fence_ref.h"

using namespace packet_ref;

struct Pkt {
  uint32_t op, home, tag, smask, trace, len;
};

struct Rsp {
  bool ack;
  uint32_t tag, smask, data;
};

class Bench {
public:
  Bench() : t_(sim_.operator->()), rng_(7) {
    ticks_ = sim_.reset(0);
    t_->eval();
    homes_ = t_->homes;
    ref_ = fence_ref::JoinRef({homes_, t_->entries});
    asked_.resize(t_->entries);
    at_home_.resize(homes_);
    done_.assign(homes_, 0);
    std::printf("noc_fence: %u homes, %u open fences\n", homes_, uint32_t(t_->entries));
  }

  // Chances out of 16: the SM offers a packet, it is a fence, it is a write, the
  // network is ready, a home finishes its first packet, the SM takes a reply.
  // Home `slow` finishes one in 64 cycles.
  void run(uint32_t packets, uint32_t p_send, uint32_t p_fence, uint32_t p_write, uint32_t p_net, uint32_t p_home, uint32_t p_sm, int slow) {
    uint32_t left = packets, quiet = 0;
    const uint64_t begin = cycle_, fences = fences_;
    while (left || valid_ || !this->empty()) {
      if (!valid_ && left && chance(p_send)) {
        --left;
        this->make(p_fence, p_write);
      }
      const uint64_t moved = moved_;
      this->cycle(p_net, p_home, p_sm, slow);
      quiet = (moved_ == moved) ? quiet + 1 : 0;
      if (quiet > 5000) {
        this->check(false, "nothing moves any more");
        return;
      }
    }
    t_->eval();
    this->check(!t_->busy, "busy with nothing open");
    std::printf("  %u packets, %lu fences: %lu cycles\n", packets, (unsigned long)(fences_ - fences), (unsigned long)(cycle_ - begin));
  }

  int result() const {
    std::printf("noc_fence: %lu checks, %lu errors\n", (unsigned long)checks_, (unsigned long)errors_);
    return errors_ ? 1 : 0;
  }

private:
  bool chance(uint32_t p) { return rng_() % 16 < p; }

  void check(bool ok, const char* what) {
    ++checks_;
    if (!ok && ++errors_ <= 20)
      std::printf("ERROR: cycle %lu: %s\n", (unsigned long)cycle_, what);
  }

  bool empty() const {
    if (!ref_.idle() || !back_.empty())
      return false;
    for (auto& q : at_home_)
      if (!q.empty())
        return false;
    return true;
  }

  void make(uint32_t p_fence, uint32_t p_write) {
    Pkt p;
    if (chance(p_fence)) {
      p.op = (rng_() % 4) ? uint32_t(FENCE) : (rng_() % 2) ? uint32_t(FLUSH) : uint32_t(INV);
    } else if (chance(p_write)) {
      p.op = (rng_() % 4) ? uint32_t(WR) : (rng_() % 2) ? uint32_t(AT) : uint32_t(AT_RET);
    } else {
      p.op = RD;
    }
    p.home  = rng_() % homes_;
    p.tag   = rng_() & 0xfff;
    p.smask = 1 + rng_() % 15;
    p.trace = ++trace_;
    p.len   = has_payload(p.op) ? 1 + rng_() % 5 : 1;
    pkt_ = p;
    seq_ = 0;
    valid_ = true;
  }

  void cycle(uint32_t p_net, uint32_t p_home, uint32_t p_sm, int slow) {
    const uint32_t ps = t_->part_slices;
    const uint32_t index = 1;
    const bool out_ready = chance(p_net), sm_ready = chance(p_sm);
    t_->in_valid = valid_;
    t_->in_head  = seq_ == 0;
    t_->in_tail  = seq_ + 1 == pkt_.len;
    t_->in_op    = pkt_.op;
    t_->in_part  = pkt_.home / ps;
    t_->in_slice = pkt_.home % ps;
    t_->in_index = index;
    t_->in_tag   = pkt_.tag;
    t_->in_smask = pkt_.smask;
    t_->in_trace = pkt_.trace;
    t_->in_data  = pkt_.trace * 7 + seq_;
    t_->out_ready = out_ready;
    t_->sm_ready  = sm_ready;
    const bool rsp = !back_.empty();
    t_->rsp_valid = rsp;
    if (rsp) {
      t_->rsp_ack   = back_.front().ack;
      t_->rsp_tag   = back_.front().tag;
      t_->rsp_smask = back_.front().smask;
      t_->rsp_data  = back_.front().data;
    }
    t_->eval();

    this->check(t_->busy == !ref_.idle(), "busy");
    const bool fence = fence_ref::is_fence(pkt_.op);
    bool in_fire = false;
    if (ref_.copying()) {
      auto& a = asked_.at(ref_.entry());
      const uint32_t home = ref_.copy_home();
      this->check(!t_->in_ready, "a packet passes a fence that is being copied");
      this->check(t_->out_valid && t_->out_head && t_->out_tail, "no copy");
      this->check(t_->out_op == a.op && t_->out_part * ps + t_->out_slice == home && t_->out_dst == home % ps, "the copy's home");
      this->check(t_->out_tag == ref_.entry() && t_->out_smask == 0 && t_->out_trace == a.trace && t_->out_index == index, "the copy's fields");
      if (out_ready) {
        at_home_.at(home).push_back({a.op, home, ref_.entry(), 0, a.trace, 1});
        ref_.copied();
        ++moved_;
      }
    } else if (valid_ && fence) {
      this->check(!t_->out_valid, "a fence that goes on itself");
      this->check(t_->in_ready == ref_.can_take(), "a fence taken or not");
      if (ref_.can_take()) {
        const uint32_t e = ref_.take(pkt_.op, cycle_);
        asked_.at(e) = pkt_;
        older_.push_back(sent_);
        sent_.clear();
        in_fire = true;
      }
    } else {
      this->check(t_->out_valid == valid_, "a packet that does not pass");
      if (valid_) {
        this->check(t_->in_ready == out_ready, "ready");
        this->check(t_->out_op == pkt_.op && t_->out_tag == pkt_.tag && t_->out_smask == pkt_.smask && t_->out_trace == pkt_.trace
                 && t_->out_part * ps + t_->out_slice == pkt_.home && t_->out_data == t_->in_data
                 && t_->out_head == t_->in_head && t_->out_tail == t_->in_tail, "a packet changed");
        if (out_ready) {
          if (seq_ == 0)
            ref_.passed(pkt_.op, pkt_.home);
          if (seq_ + 1 == pkt_.len) {
            at_home_.at(pkt_.home).push_back(pkt_);
            if (has_payload(pkt_.op))
              sent_.push_back({pkt_.home, ++count_[pkt_.home]});
          }
          in_fire = true;
        }
      }
    }

    const bool answer = ref_.answer(cycle_);
    if (answer) {
      auto& a = asked_.at(ref_.answer_entry());
      this->check(t_->sm_valid && t_->sm_op == DATA && t_->sm_tag == a.tag && t_->sm_smask == a.smask
               && t_->sm_trace == a.trace && t_->sm_index == index, "the answer of a fence");
      if (sm_ready) {
        for (auto& w : older_.front())
          this->check(done_[w.first] >= w.second, "a fence answered before an older write is done");
        older_.pop_front();
        ref_.answered();
        ++fences_;
        ++moved_;
      }
    } else {
      this->check(t_->sm_valid == (rsp && !back_.front().ack), "a reply");
      if (rsp && !back_.front().ack)
        this->check(t_->sm_op == DATA && t_->sm_tag == back_.front().tag && t_->sm_smask == back_.front().smask && t_->sm_data == back_.front().data, "a reply changed");
    }
    if (rsp) {
      const bool ack = back_.front().ack;
      const bool go = ack || (sm_ready && !answer);
      this->check(t_->rsp_ready == go, "the network's reply taken or not");
      if (go) {
        if (ack)
          ref_.acked(back_.front().tag);
        back_.pop_front();
        ++moved_;
      }
    }
    if (in_fire) {
      ++moved_;
      if (++seq_ == pkt_.len)
        valid_ = false;
    }

    // Homes finish their packets in order; the answers mix.
    for (uint32_t h = 0; h < homes_; ++h) {
      auto& q = at_home_[h];
      if (q.empty() || !(int(h) == slow ? rng_() % 64 == 0 : chance(p_home)))
        continue;
      Pkt p = q.front();
      q.pop_front();
      ++moved_;
      if (has_payload(p.op))
        ++done_[h];
      if (fence_ref::is_fence(p.op)) {
        back_.push_back({true, p.tag, 0, 0});
      } else if (p.op == RD || p.op == AT_RET) {
        back_.push_back({false, p.tag, p.smask, p.trace});
      }
    }
    ticks_ = sim_.step(ticks_, 2);
    ++cycle_;
  }

  vl_simulator<VVX_noc_fence_top> sim_;
  VVX_noc_fence_top* t_;
  std::mt19937 rng_;
  fence_ref::JoinRef ref_{{1, 2}};
  uint32_t homes_ = 0;
  std::vector<Pkt> asked_;
  std::vector<std::deque<Pkt>> at_home_;
  std::deque<Rsp> back_;
  std::vector<std::pair<uint32_t, uint64_t>> sent_;               // writes in order: home, its how-manyeth
  std::deque<std::vector<std::pair<uint32_t, uint64_t>>> older_;  // per open fence
  std::vector<uint64_t> done_;
  std::map<uint32_t, uint64_t> count_;
  Pkt pkt_{};
  uint32_t seq_ = 0, trace_ = 0;
  bool valid_ = false;
  uint64_t ticks_ = 0, cycle_ = 0, moved_ = 0, fences_ = 0, checks_ = 0, errors_ = 0;
};

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench b;
  b.run(4000, 16, 0, 8, 16, 16, 16, -1);
  b.run(4000, 16, 2, 8, 16, 16, 16, -1);
  b.run(4000, 16, 4, 12, 16, 8, 16, 1);
  b.run(4000, 12, 8, 8, 6, 4, 6, -1);
  b.run(4000, 16, 16, 0, 16, 16, 16, -1);
  b.run(4000, 16, 3, 16, 16, 1, 16, 0);
  b.run(4000, 5, 3, 8, 16, 16, 2, -1);
  return b.result();
}
