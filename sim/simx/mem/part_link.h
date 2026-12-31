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

// The links between GPU partitions, cycle by cycle as hw/rtl/noc/
// VX_part_port.sv and VX_part_wires.sv. Requests whose home is elsewhere leave
// through the slice they entered and reach their home on its second input;
// replies go straight to the crossbar of the partition they are for. Slices,
// crossbars and counters do not know which links there are: that is
// PartTopology, and VX_part_pkg.sv in RTL.

#include <VX_config.h>
#include <l2_ports.h>
#include <link_ref.h>

#include <algorithm>
#include <cassert>
#include <deque>
#include <functional>
#include <vector>

namespace vortex {

// Here slice s of each partition has a link of its own to slice s of every
// other one, with the same number at both ends, and nothing passes through a
// third partition.
struct PartTopology {
  struct End { uint32_t part, link; };

  uint32_t parts;

  uint32_t links() const { return parts - 1; }                                  // of one slice
  uint32_t turns() const { return this->links() > 1 ? 2 * this->links() : 1; }  // packets for which a far buffer has room beside a round trip, as VX_part_pkg
  uint32_t link(uint32_t from, uint32_t to) const { return (from ^ to) - 1; }   // that a packet takes
  End far(uint32_t part, uint32_t link) const { return {part ^ (link + 1), link}; }
};

struct PartLinkConfig {
  struct Way {
    uint32_t ser, clk_div, clk_mul, stages;
    uint32_t credits;                     // 0: a round trip and room for PartTopology::turns() packets

    link_ref::LinkCfg link(uint32_t max_len, uint32_t turns) const {
      link_ref::LinkCfg c;
      c.ser = ser;
      c.clk_div = clk_div;
      c.clk_mul = clk_mul;
      c.stages = stages;
      c.max_len[0] = max_len;
      c.credits[0] = credits ? credits : c.full_rate_credits(turns * max_len);
      return c;
    }
  };

  Way req{VX_CFG_PARTLINK_REQ_SER, VX_CFG_PARTLINK_REQ_CLK_DIV, VX_CFG_PARTLINK_REQ_CLK_MUL, VX_CFG_PARTLINK_REQ_STAGES, VX_CFG_PARTLINK_REQ_CREDITS};
  Way rsp{VX_CFG_PARTLINK_RSP_SER, VX_CFG_PARTLINK_RSP_CLK_DIV, VX_CFG_PARTLINK_RSP_CLK_MUL, VX_CFG_PARTLINK_RSP_STAGES, VX_CFG_PARTLINK_RSP_CREDITS};
  uint32_t rsp_bytes = VX_CFG_PARTLINK_RSP_BYTES;

  link_ref::LinkCfg req_link(const PartTopology& t) const { return req.link(packet_ref::REQ_MAX_LEN, t.turns()); }
  link_ref::LinkCfg rsp_link(const PartTopology& t) const { return rsp.link(packet_ref::LINE_SIZE / rsp_bytes, t.turns()); }
};

// What left one slice over one link, since the last reset.
struct PartLinkPerf {
  struct Way {
    uint64_t flits = 0;
    uint64_t bytes = 0;                   // of data and byte masks; a flit that is all header has none
    uint64_t waits = 0;                   // cycles in which a flit was at the link and not taken: all but the last of its own on the wires, and those without a credit

    bool operator==(const Way& o) const { return flits == o.flits && bytes == o.bytes && waits == o.waits; }
  };
  Way req, rsp;
};

// What one slice gave to the links for one requester's and one home's
// partition: requests where they leave the requester's side, replies at home.
struct PartFlow {
  uint64_t requests = 0, request_bytes = 0;
  uint64_t replies = 0, reply_bytes = 0;

  bool operator==(const PartFlow& o) const {
    return requests == o.requests && request_bytes == o.request_bytes && replies == o.replies && reply_bytes == o.reply_bytes;
  }
};

// Whose packet goes next, in turns; it stays until its last flit is taken,
// VX_part_merge.sv. `valid`: a bit per input.
class PartMerge {
public:
  explicit PartMerge(uint32_t inputs) : inputs_(inputs) {}

  int next(uint32_t valid) const {
    if (lock_ >= 0)
      return ((valid >> lock_) & 1) ? lock_ : -1;
    for (uint32_t i = 0; i < inputs_; ++i) {
      uint32_t k = (next_ + i) % inputs_;
      if ((valid >> k) & 1)
        return k;
    }
    return -1;
  }

  int pick(uint32_t valid) {
    int k = this->next(valid);
    if (k >= 0) {
      lock_ = k;
      next_ = (k + 1) % inputs_;
    }
    return k;
  }

  void taken(bool tail) {
    if (tail)
      lock_ = -1;
  }

private:
  uint32_t inputs_, next_ = 0;
  int      lock_ = -1;
};

// One slice's ends of the links, VX_part_port.sv.
class PartPort {
public:
  using ReqFlit = l2_ports::ReqFlit;
  using RspFlit = l2_ports::RspFlit;

  // A line, or part of one, that another partition is the home of has arrived.
  // I/O addresses are among them. Called for all of them and nowhere else.
  struct Foreign {
    uint32_t part, slice;                 // where it goes on to its SMs
    uint32_t requester, home;             // partitions
    uint64_t line;
    uint32_t smask;
    uint32_t op;                          // of the request
  };
  std::function<void(const Foreign&)> on_foreign;

  // What one link carries to its far end: a flit, or credits for the flits
  // that come the other way.
  struct Beat {
    enum What { REQ, RSP, REQ_CREDIT, RSP_CREDIT } what;
    ReqFlit req;
    RspFlit rsp;
  };

  PartPort(const PartLinkConfig& config, const packet_ref::Shape& shape, uint32_t part, uint32_t slice)
    : config_(config), shape_(shape), topology_{shape.parts}, part_(part), slice_(slice), sectors_(config.rsp_bytes / packet_ref::SECTOR_SIZE)
    , req_(topology_.links(), Lane<ReqFlit>(config.req_link(topology_))), rsp_(topology_.links(), Lane<RspFlit>(config.rsp_link(topology_)))
    , perf_(topology_.links()), flows_(shape.parts * shape.parts), req_in_(topology_.links()), rsp_in_(topology_.links()) {
    assert((shape.parts & (shape.parts - 1)) == 0 && "the partition count is a power of two");
    assert(!config.req_link(topology_).refused() && !config.rsp_link(topology_).refused());
  }

  // One cycle: show(), the slice's eval(), offer(), its eval() again, now with
  // everything that it waits for, taken(), its tick(), tick().

  // What the links bring to the slice.
  void show(l2_ports::In& in) const {
    using namespace l2_ports;
    in.req_valid[LINK] = staged_;
    if (staged_)
      in.req[LINK] = stage_;
    if (sectors_ == packet_ref::SECTORS) {
      int k = rsp_in_.next(valid(rsp_));
      in.lrsp_valid = (k >= 0);
      if (k >= 0)
        in.lrsp = rsp_[k].head();
    } else {
      in.lrsp_valid = joined_;
      if (joined_)
        in.lrsp = line_;
    }
  }

  // What the slice sends, and whether it leaves in this cycle.
  void offer(const l2_ports::Out& out, l2_ports::In& in) {
    using namespace l2_ports;
    in.fwd_ready = false;
    if (out.fwd_valid) {
      const auto& f = out.fwd;
      assert(f.hdr.dst.part != part_ && "a request that belongs here was sent away");
      uint32_t k = topology_.link(part_, f.hdr.dst.part);
      in.fwd_ready = req_[k].send(now_, f, perf_[k].req);
      if (in.fwd_ready) {
        bool data = has_payload(f.hdr.op) ? f.hdr.smask != 0 : f.hdr.op == RD_PUSH;
        perf_[k].req.bytes += data ? SECTOR_SIZE : 0;
        auto& flow = flows_[f.hdr.rqst.part * shape_.parts + f.hdr.home.part];
        flow.requests += f.tail;
        flow.request_bytes += data ? SECTOR_SIZE : 0;
      }
    }
    in.rsp_ready[LINK] = false;
    if (out.rsp_valid[LINK]) {
      const auto& f = out.rsp[LINK];
      assert(f.hdr.dst.part != part_ && "a reply to this partition was sent away");
      uint32_t k = topology_.link(part_, f.hdr.dst.part);
      RspFlit piece = f;
      uint32_t rest = 0;
      if (sectors_ != SECTORS) {
        uint32_t blocks = cutting_ ? uncut_ : this->blocks_of(f.hdr);
        uint32_t b = kth_sector(blocks, 0);
        rest = blocks & (blocks - 1);
        piece.head = !cutting_;
        piece.tail = (rest == 0);
        std::copy_n(&f.data[b * config_.rsp_bytes], config_.rsp_bytes, piece.data.begin());
      }
      if (rsp_[k].send(now_, piece, perf_[k].rsp)) {
        cutting_ = (rest != 0);
        uncut_ = rest;
        in.rsp_ready[LINK] = !cutting_;
        if (in.rsp_ready[LINK]) {
          uint32_t bytes = has_line(f.hdr.op) ? sectors_of(f.hdr.smask) * SECTOR_SIZE : 0;
          perf_[k].rsp.bytes += bytes;
          auto& flow = flows_[f.hdr.dst.part * shape_.parts + part_];
          ++flow.replies;
          flow.reply_bytes += bytes;
        }
      }
    }
  }

  // What the slice took.
  void taken(const l2_ports::Out& out) {
    using namespace l2_ports;
    // A slice decodes in front of its input register, so it gets its requests
    // from a register.
    int k = req_in_.pick(valid(req_));
    if (!staged_ || out.req_ready[LINK]) {
      staged_ = (k >= 0);
      if (k >= 0) {
        stage_ = req_[k].head();
        req_[k].pop();
        req_in_.taken(stage_.tail);
      }
    }
    k = rsp_in_.pick(valid(rsp_));
    if (sectors_ == SECTORS) {
      if (k >= 0 && out.lrsp_ready) {
        this->arrived(rsp_[k].head());
        rsp_[k].pop();
        rsp_in_.taken(true);
      }
    } else {
      if (joined_ && out.lrsp_ready) {
        this->arrived(line_);
        joined_ = false;
        unjoined_ = 0;
      }
      if (k >= 0 && !joined_) {
        const auto& f = rsp_[k].head();
        uint32_t blocks = f.head ? this->blocks_of(f.hdr) : unjoined_;
        uint32_t b = kth_sector(blocks, 0);
        line_.hdr = f.hdr;
        line_.trace = f.trace;
        line_.asked = f.asked;
        line_.head = line_.tail = true;
        std::copy_n(f.data.begin(), config_.rsp_bytes, &line_.data[b * config_.rsp_bytes]);
        unjoined_ = blocks & (blocks - 1);
        joined_ = f.tail;
        rsp_in_.taken(f.tail);
        rsp_[k].pop();
      }
    }
  }

  // The clock edge. Calls leave(link, beat, cycles) for all that this cycle
  // put on the wires; arrive() has to get it at topology().far() that many
  // cycles later, after that end's tick of the cycle before.
  template <typename Leave>
  void tick(Leave&& leave) {
    for (uint32_t k = 0; k < topology_.links(); ++k) {
      Beat b{};
      b.what = Beat::REQ;
      if (uint32_t cycles = req_[k].leaves(b.req))
        leave(k, b, cycles);
      b.what = Beat::RSP;
      if (uint32_t cycles = rsp_[k].leaves(b.rsp))
        leave(k, b, cycles);
      b.what = Beat::REQ_CREDIT;
      if (uint32_t cycles = req_[k].credit(now_))
        leave(k, b, cycles);
      b.what = Beat::RSP_CREDIT;
      if (uint32_t cycles = rsp_[k].credit(now_))
        leave(k, b, cycles);
    }
    ++now_;
  }

  void arrive(uint32_t link, const Beat& b) {
    switch (b.what) {
    case Beat::REQ:        req_[link].arrive(b.req); break;
    case Beat::RSP:        rsp_[link].arrive(b.rsp); break;
    case Beat::REQ_CREDIT: req_[link].credited(); break;
    case Beat::RSP_CREDIT: rsp_[link].credited(); break;
    }
  }

  // Nothing is in it and nothing is on its way out: until something arrives or
  // the slice sends, each cycle does no more than skip(1).
  bool idle() const {
    auto still = [](const auto& lane) { return lane.idle(); };
    return !staged_ && !joined_ && std::all_of(req_.begin(), req_.end(), still) && std::all_of(rsp_.begin(), rsp_.end(), still);
  }
  void skip(uint64_t cycles) { now_ += cycles; }

  const PartTopology& topology() const { return topology_; }
  const PartLinkPerf& perf(uint32_t link) const { return perf_[link]; }
  const PartFlow& flow(uint32_t requester, uint32_t home) const { return flows_[requester * shape_.parts + home]; }

private:
  // Both ends that a slice has of one link and one kind of flit: the sender to
  // its far end and the receiver from it.
  template <typename Flit>
  class Lane {
  public:
    explicit Lane(const link_ref::LinkCfg& cfg) : cfg_(cfg), tx_(cfg), rx_(cfg) {}

    // At most once per cycle; true if the flit leaves its producer now.
    bool send(uint64_t now, const Flit& f, PartLinkPerf::Way& perf) {
      auto s = tx_.tick(now, 1);
      if (s.start >= 0) {
        out_ = f;
        started_ = true;
      }
      if (s.done < 0) {
        ++perf.waits;
        return false;
      }
      ++perf.flits;
      return true;
    }

    bool valid() const { return rx_.valid(0); }
    const Flit& head() const { return buffer_.front(); }

    void pop() {
      rx_.pop(0);
      buffer_.pop_front();
    }

    // Cycles until the flit that this cycle put on the wires is at the far
    // end, 0 if there is none.
    uint32_t leaves(Flit& f) {
      if (!started_)
        return 0;
      started_ = false;
      f = out_;
      return cfg_.flit_cycles() + cfg_.wire_cycles();
    }
    uint32_t credit(uint64_t now) { return rx_.credit(now, 0) ? rx_.credit_cycles() : 0; }

    void arrive(const Flit& f) {
      rx_.push(0, f.tail);
      buffer_.push_back(f);
    }
    void credited() { tx_.credit(0); }

    bool idle() const { return buffer_.empty() && !started_ && tx_.idle() && !rx_.owes(); }

  private:
    link_ref::LinkCfg cfg_;
    link_ref::TxRef  tx_;
    link_ref::RxRef  rx_;
    Flit             out_;
    bool             started_ = false;
    std::deque<Flit> buffer_;
  };

  template <typename Lanes>
  static uint32_t valid(const Lanes& lanes) {
    uint32_t v = 0;
    for (uint32_t k = 0; k < lanes.size(); ++k)
      v |= uint32_t(lanes[k].valid()) << k;
    return v;
  }

  static bool has_line(uint32_t op) { return op == packet_ref::DATA || op == packet_ref::PUSH; }

  uint32_t blocks_of(const packet_ref::RspHdr& h) const {
    uint32_t out = 0;
    for (uint32_t s = 0; has_line(h.op) && s < packet_ref::SECTORS; ++s)
      out |= ((h.smask >> s) & 1) << (s / sectors_);
    return std::max(out, 1u);
  }

  void arrived(const RspFlit& f) const {
    if (on_foreign && has_line(f.hdr.op))
      on_foreign({part_, slice_, f.asked.rqst.part, f.asked.home.part, f.asked.addr, f.hdr.smask, f.asked.op});
  }

  PartLinkConfig config_;
  packet_ref::Shape shape_;
  PartTopology topology_;
  uint32_t part_, slice_;
  uint32_t sectors_;                      // of a reply flit
  uint64_t now_ = 0;
  std::vector<Lane<ReqFlit>> req_;        // by link
  std::vector<Lane<RspFlit>> rsp_;
  std::vector<PartLinkPerf>  perf_;
  std::vector<PartFlow>      flows_;      // requester, home
  PartMerge req_in_, rsp_in_;
  bool     staged_ = false;
  ReqFlit  stage_;
  // Replies on links narrower than a line.
  bool     cutting_ = false, joined_ = false;
  uint32_t uncut_ = 0, unjoined_ = 0;     // blocks still to come
  RspFlit  line_;
};

} // namespace vortex
