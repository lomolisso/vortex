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
#include <cstdlib>
#include <deque>
#include <optional>
#include <utility>
#include <vector>
#include "packet_ref.h"

// Golden of an SM's port to the L2 (hw/rtl/noc/VX_sm_l2_port.sv), run inside
// SimX and compared with both models every cycle.

namespace sm_l2_port_ref {

struct Cfg {
  uint32_t srcs    = 1;     // the L1, the copy engine, the caches that serve several SMs
  uint32_t entries = 256;   // requests that wait for an answer
};

constexpr uint32_t REQ_DEPTH = 2;
constexpr uint32_t RSP_DEPTH = 2;

// What a source asks of the L2: something about one line.
struct Ask {
  uint32_t op = packet_ref::RD;     // RD, WR, AT_RET, FENCE, FLUSH
  uint64_t line = 0;
  packet_ref::ByteMask bytes;       // of a fence or flush: unused
  uint32_t warp = 0, thread = 0;
  uint32_t aop = 0, esize = 0, ekind = 0;
};

inline bool answered(uint32_t op) {
  return op != packet_ref::WR && op != packet_ref::AT;
}

// The packet's header as it leaves the SM: the CPC adds home and dst.
inline packet_ref::ReqHdr header(const Ask& a, const packet_ref::Node& self) {
  packet_ref::ReqHdr h;
  h.op   = a.op;
  h.rqst = self;
  h.ret  = self;
  h.addr = a.line;
  h.aux.warp   = a.warp;
  h.aux.thread = a.thread;
  if (a.op == packet_ref::FENCE || a.op == packet_ref::FLUSH) {
    h.scope = packet_ref::SCOPE_GPU;
    h.smask = (1u << packet_ref::SECTORS) - 1;
    return h;
  }
  auto c = packet_ref::code_bytes(a.bytes);
  h.smask = c.smask;
  if (a.op == packet_ref::RD)
    return h;
  h.bytes = c.bytes;
  h.aux.first = c.first;
  h.aux.last  = c.last;
  if (a.op == packet_ref::AT_RET) {
    h.aux.aop   = a.aop;
    h.aux.esize = a.esize;
    h.aux.ekind = a.ekind;
  }
  return h;
}

// VX_allocator: the next entry is a register, renewed when it is used.
class TagRef {
public:
  explicit TagRef(uint32_t n) : used_(n) {}

  void reset() {
    used_.assign(used_.size(), false);
    next_ = 0;
    full_ = false;
  }

  bool full() const { return full_; }
  uint32_t next() const { return next_; }

  void edge(bool acquire, int release) {
    if ((acquire && full_) || (release >= 0 && !used_.at(release)))
      std::abort();
    if (release >= 0)
      used_[release] = false;
    if (acquire)
      used_[next_] = true;
    if (!acquire && release < 0)
      return;
    uint32_t free = 0;
    while (free < used_.size() && used_[free])
      ++free;
    if (acquire || full_)
      next_ = free % used_.size();
    full_ = (free == used_.size());
  }

  bool none() const { return std::none_of(used_.begin(), used_.end(), [](bool u) { return u; }); }

private:
  std::vector<bool> used_;
  uint32_t next_ = 0;
  bool     full_ = false;
};

// The queries tell this cycle's outputs, which depend on earlier cycles only;
// push(), take_req(), arrive() and take_rsp() note what this cycle does, edge()
// ends it. `Req` is what the reply will need of its request.
template <typename Req, typename Rsp>
class PortRef {
public:
  struct Entry {
    uint32_t src = 0;
    packet_ref::ReqHdr hdr;
    Req req;
  };
  struct Answer {
    Entry to;
    Rsp   rsp;
  };

  explicit PortRef(const Cfg& c) : cfg_(c), tags_(c.entries), table_(c.entries) {}

  void reset() {
    tags_.reset();
    fifo_.clear();
    buf_.clear();
    stage_.reset();
    push_.reset();
    arrive_.reset();
    take_req_ = take_rsp_ = false;
    seq_ = tag_ = rr_last_ = 0;
  }

  // The source whose request enters the queue in this cycle, or -1.
  int pick(const std::vector<bool>& valid) const {
    if (fifo_.size() >= REQ_DEPTH)
      return -1;
    for (uint32_t k = 1; k <= cfg_.srcs; ++k) {
      uint32_t s = (rr_last_ + k) % cfg_.srcs;
      if (valid.at(s))
        return s;
    }
    return -1;
  }

  void push(uint32_t src, const packet_ref::ReqHdr& hdr, Req req) {
    push_ = Entry{src, hdr, std::move(req)};
  }

  // The flit towards the L2.
  bool req_valid() const {
    return !fifo_.empty() && (seq_ != 0 || !answered(fifo_.front().hdr.op) || !tags_.full());
  }
  const Entry& req() const { return fifo_.front(); }
  uint32_t seq() const { return seq_; }
  uint32_t len() const {
    auto& h = fifo_.front().hdr;
    return packet_ref::req_len(h.op, h.smask, h.bytes);
  }
  uint32_t tag() const {
    return !answered(fifo_.front().hdr.op) ? 0 : (seq_ == 0) ? tags_.next() : tag_;
  }
  void take_req() { take_req_ = true; }

  // The reply lane.
  bool rsp_ready() const { return buf_.size() < RSP_DEPTH; }
  void arrive(uint32_t tag, Rsp rsp) { arrive_.emplace(tag, std::move(rsp)); }

  // The answer in front of its taker.
  const std::optional<Answer>& answer() const { return stage_; }
  void take_rsp() { take_rsp_ = true; }

  void edge() {
    bool acquire = false;
    int  release = -1;
    if (take_req_) {
      acquire = (seq_ == 0) && answered(fifo_.front().hdr.op);
      if (acquire) {
        tag_ = tags_.next();
        table_.at(tag_) = fifo_.front();
      }
      if (++seq_ == this->len()) {
        fifo_.pop_front();
        seq_ = 0;
      }
    }
    if (push_) {
      rr_last_ = push_->src;
      fifo_.push_back(std::move(*push_));
    }
    if (take_rsp_)
      stage_.reset();
    if (!stage_ && !buf_.empty()) {
      release = buf_.front().first;
      stage_ = Answer{table_.at(release), std::move(buf_.front().second)};
      buf_.pop_front();
    }
    if (arrive_)
      buf_.push_back(std::move(*arrive_));
    tags_.edge(acquire, release);
    push_.reset();
    arrive_.reset();
    take_req_ = take_rsp_ = false;
  }

  // Nothing would change without a new input.
  bool req_idle() const { return fifo_.empty() && !push_ && !take_req_; }
  bool rsp_idle() const { return buf_.empty() && !stage_ && !arrive_ && !take_rsp_; }

  // No request and no answer, here or on its way.
  bool empty() const { return this->req_idle() && this->rsp_idle() && tags_.none(); }

private:
  Cfg    cfg_;
  TagRef tags_;
  std::vector<Entry> table_;
  std::deque<Entry>  fifo_;
  std::deque<std::pair<uint32_t, Rsp>> buf_;
  std::optional<Answer> stage_;
  uint32_t seq_ = 0, tag_ = 0, rr_last_ = 0;

  std::optional<Entry> push_;
  std::optional<std::pair<uint32_t, Rsp>> arrive_;
  bool take_req_ = false, take_rsp_ = false;
};

} // namespace sm_l2_port_ref
