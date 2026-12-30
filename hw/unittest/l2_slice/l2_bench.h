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

// Drives one L2 slice and checks everything it does. The slice reports when a
// request takes its place in the order of its line; the golden memory runs the
// request at that moment, and the reply has to match what it gave. The order
// itself is checked too: requests of one input to one sector stay in order, a
// fence answers after everything its SM sent before.

#include <l2_ports.h>

#include <cstdio>
#include <deque>
#include <memory>
#include <random>

namespace l2_bench {

using namespace l2_ports;

using Rng = std::mt19937_64;

inline bool chance(Rng& rng, double p) {
  return p > 0 && (p >= 1 || std::uniform_real_distribution<double>(0, 1)(rng) < p);
}

inline bool operator==(const ReqFlit& a, const ReqFlit& b) {
  Shape w{256, 64, 64, 16, 18, 32};
  return a.head == b.head && a.tail == b.tail && a.data == b.data && a.trace == b.trace
      && values(w, a.hdr) == values(w, b.hdr);
}

inline bool operator==(const RspFlit& a, const RspFlit& b) {
  Shape w{256, 64, 64, 16, 18, 32};
  return a.head == b.head && a.tail == b.tail && a.data == b.data && a.trace == b.trace
      && values(w, a.hdr) == values(w, b.hdr);
}

inline bool operator==(const MemReq& a, const MemReq& b) {
  Shape w{256, 64, 64, 16, 18, 32};
  return a.head == b.head && a.tail == b.tail && a.data == b.data && a.bytes == b.bytes
      && values(w, a.hdr) == values(w, b.hdr);
}

struct Report {
  uint64_t checks = 0;
  uint32_t errors = 0;
  std::string where;

  bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++errors <= 20)
      std::printf("ERROR %s: %s\n", where.c_str(), what.c_str());
    return ok;
  }
};

///////////////////////////////////////////////////////////////////////////////

struct Packet {
  uint64_t       id = 0;
  uint32_t       side = XBAR;
  l2_ref::Access a;
  Push           push;
  bool           io = false, foreign = false;
  std::vector<ReqFlit> flits;

  uint64_t born = 0;           // cycle its head was accepted
  uint32_t todo = 0;           // sectors that have no place in the order yet
  uint32_t io_todo = 0;        // sectors the device has not seen yet
  uint32_t io_open = 0;        // and those it has not answered
  Line     expect{};

  bool settled() const { return todo == 0 && io_todo == 0 && io_open == 0; }
  bool answered() const {
    switch (a.hdr.op) {
    case WR: case AT: return a.hdr.ackw;
    default:          return true;
    }
  }
};

inline std::vector<ReqFlit> flits_of(const Shape& w, const Packet& p) {
  const auto& h = p.a.hdr;
  std::vector<ReqFlit> out(req_len(h.op, h.smask, h.bytes));
  for (uint32_t i = 0; i < out.size(); ++i) {
    auto& f = out[i];
    f.hdr   = h;
    f.head  = (i == 0);
    f.tail  = (i + 1 == out.size());
    f.trace = p.id;
    uint32_t mask_flit = has_mask_flit(h.op, h.bytes) && h.smask;
    if (mask_flit && i == 0) {
      for (uint32_t b = 0; b < LINE_SIZE; ++b)
        f.data[b / 8] |= uint8_t(p.a.mask[b]) << (b % 8);
    } else if (has_payload(h.op) && h.smask) {
      uint32_t s = kth_sector(h.smask, i - mask_flit);
      std::copy_n(&p.a.data[s * SECTOR_SIZE], SECTOR_SIZE, f.data.begin());
    } else if (h.op == RD_PUSH) {
      auto bits = pack(w, p.push);
      std::memcpy(f.data.data(), bits.data(), bits.size() * 4);
    }
  }
  return out;
}

// Where requests come from. A packet needs its header (without tag, dst and
// bytes), mask, data and push; the bench does the rest.
class Gen {
public:
  virtual ~Gen() {}
  virtual bool next(uint32_t side, Packet& p) = 0;     // false: nothing now
  virtual bool finished() const = 0;
  virtual void reply(const Packet&, const Line&) {}
};

struct Env {
  double   idle = 0;                 // chance per cycle that an input pauses
  double   rsp_stall[SIDES] = {};
  double   fwd_stall = 0;
  double   mem_stall = 0;            // the memory refuses a request
  uint32_t mem_reads = 0;            // it takes nothing, writes neither, while so many reads are open; 0: no limit
  double   lrsp = 0;                 // a reply arrives from another partition
  double   mem_rate = 25.6;          // bytes per cycle, reads and writes
  uint32_t mem_latency = 327;        // 200 ns at 1635 MHz
  uint32_t mem_jitter = 0;           // answers of different lines overtake
};

struct Counts {
  uint64_t cycles = 0;
  uint64_t flits[SIDES] = {};        // accepted
  uint64_t rsp[SIDES] = {};
  uint64_t rd_lines = 0, rd_sectors = 0, wr_sectors = 0, at_sectors = 0;
  uint64_t fwd_flits = 0;
  uint64_t mem_rd = 0, mem_wr = 0;   // bytes

  Counts operator-(const Counts& o) const {
    Counts c = *this;
    c.cycles -= o.cycles;
    for (uint32_t i = 0; i < SIDES; ++i) {
      c.flits[i] -= o.flits[i];
      c.rsp[i] -= o.rsp[i];
    }
    c.rd_lines -= o.rd_lines;
    c.rd_sectors -= o.rd_sectors;
    c.wr_sectors -= o.wr_sectors;
    c.at_sectors -= o.at_sectors;
    c.fwd_flits -= o.fwd_flits;
    c.mem_rd -= o.mem_rd;
    c.mem_wr -= o.mem_wr;
    return c;
  }
};

///////////////////////////////////////////////////////////////////////////////

class Bench {
public:
  Report& rep;
  Rng     rng;
  Env     env;
  Counts  count;
  l2_ref::Golden golden;
  uint64_t latency = UINT64_MAX;     // shortest from a request's first flit to its reply

  Bench(Slice& slice, Report& r, uint64_t seed)
    : rep(r), rng(seed), slice_(slice), w_(slice.shape()), self_(slice.self()), port_(slice.mem_bytes()) {
    slice_.reset();
  }

  bool idle() const {
    return live_.empty() && !cur_[0] && !cur_[1] && lrsp_.empty() && mem_out_.empty();
  }

  // Runs until the generator has finished and everything is answered, or for
  // `cycles` cycles. False if the slice got stuck.
  bool run(Gen& gen, uint64_t cycles = 0) {
    uint64_t end = cycles ? count.cycles + cycles : UINT64_MAX;
    while (count.cycles < end) {
      if (cycles == 0 && gen.finished() && this->idle())
        return true;
      this->cycle(gen);
      if (count.cycles - moved_ > 20000) {
        rep.check(false, "stuck, " + std::to_string(live_.size()) + " requests open");
        uint32_t n = 0;
        for (auto& l : live_) {
          if (++n <= 8)
            std::printf("  %s, open sectors %x\n", this->name(*l.second).c_str(), l.second->todo);
        }
        return false;
      }
      if (rep.errors > 20)
        return false;
    }
    return true;
  }

  // The memory below has to hold all that was ever written. Call when idle,
  // after a flush.
  void compare_memory() {
    golden.mem.each([&](uint64_t line, const Line& want) {
      rep.check(mem_.at(line) == want, "memory differs after the flush, line " + hex(line));
    });
  }

  // The host changes memory behind the slice, which holds nothing now.
  void host_write(uint64_t line) {
    Line v = l2_ref::initial(rng());
    golden.mem.at(line) = v;
    mem_.at(line) = v;
  }

private:
  using Ptr = std::shared_ptr<Packet>;

  struct Pending {
    uint64_t due;
    MemRsp   rsp;
    uint64_t trace;
    bool     io;
    uint64_t read = 0;               // which read of memory it answers
  };

  static std::string hex(uint64_t v) {
    char s[32];
    std::snprintf(s, sizeof(s), "0x%llx", (unsigned long long)v);
    return s;
  }

  std::string name(const Packet& p) const {
    static const char* ops[] = {"RD", "RD_PUSH", "WR", "AT", "AT_RET", "FENCE", "INV", "FLUSH"};
    const auto& h = p.a.hdr;
    return std::string(ops[h.op & 7]) + " " + std::to_string(p.id) + " of SM " + std::to_string(h.rqst.part) + "."
         + std::to_string(h.rqst.index) + ", line " + hex(h.addr) + ", sectors " + hex(h.smask) + ", accepted in cycle "
         + std::to_string(p.born) + ", now " + std::to_string(count.cycles);
  }

  static uint32_t sm_key(const Node& n) { return (n.part << 16) | (n.kind << 12) | n.index; }

  void cycle(Gen& gen) {
    In in;
    this->offer(gen, in);
    Out out = slice_.eval(in);
    this->watch_held(in, out);
    this->watch_requests(in, out);
    this->watch_commits(out);
    this->watch_replies(gen, in, out);
    this->watch_forward(in, out);
    this->watch_memory(in, out);
    slice_.tick();
    ++count.cycles;
  }

  void offer(Gen& gen, In& in) {
    for (uint32_t i = 0; i < SIDES; ++i) {
      if (!cur_[i]) {
        Packet p;
        p.side = i;
        if (!chance(rng, env.idle) && gen.next(i, p))
          cur_[i] = this->complete(p);
      }
      // Once offered, a flit stays until it is taken.
      if (cur_[i] && (held_req_[i] || !chance(rng, env.idle))) {
        in.req_valid[i] = held_req_[i] = true;
        in.req[i] = cur_[i]->flits[at_[i]];
      }
      in.rsp_ready[i] = !chance(rng, env.rsp_stall[i]);
    }
    in.fwd_ready = !chance(rng, env.fwd_stall);
    if (lrsp_.empty() && chance(rng, env.lrsp)) {
      RspFlit f;
      f.head = f.tail = true;
      f.trace = (uint64_t(1) << 40) + ++last_lrsp_;
      f.hdr.op = chance(rng, 0.8) ? DATA : ACK;
      f.hdr.dst = {self_.part, SM, uint32_t(rng() % w_.part_sms)};
      f.hdr.tag = rng() % (1u << std::min(w_.tag_width, 31u));
      f.hdr.smask = (f.hdr.op == DATA) ? 1 + rng() % 15 : 0;
      f.data = l2_ref::initial(rng());
      lrsp_.push_back(f);
      lrsp_new_ = true;
    }
    if (lrsp_new_) {
      in.lrsp_valid = true;
      in.lrsp = lrsp_.back();
    }
    // A read is open until the slice has taken its last flit.
    in.mem_req_ready = (mem_busy_ < double(count.cycles) + 64) && !chance(rng, env.mem_stall)
                    && (env.mem_reads == 0 || reading_.size() < env.mem_reads);
    if (mem_offer_ < 0) {
      for (uint32_t k = 0; k < mem_out_.size() && k < 64; ++k) {
        if (mem_out_[k].due <= count.cycles) {
          mem_offer_ = k;
          break;
        }
      }
    }
    if (mem_offer_ >= 0) {
      in.mem_rsp_valid = true;
      in.mem_rsp = mem_out_[mem_offer_].rsp;
    }
  }

  Ptr complete(Packet& p) {
    auto& h = p.a.hdr;
    p.id = ++last_id_;
    p.foreign = !(h.home == Home{self_.part, self_.index});
    h.dst = self_;
    h.ret = h.rqst;
    h.tag = p.id & ((uint64_t(1) << w_.tag_width) - 1);
    if (has_payload(h.op)) {
      if (h.bytes != BYTES_MASK) {
        auto c = code_bytes(p.a.mask);
        h.smask = c.smask;
        h.bytes = c.bytes;
        h.aux.first = c.first;
        h.aux.last = c.last;
      }
    }
    p.flits = flits_of(w_, p);
    return std::make_shared<Packet>(p);
  }

  // Valid outputs keep their value until they are taken.
  template <typename T>
  void hold(bool valid, bool ready, const T& now, std::unique_ptr<T>& before, const char* what) {
    if (before)
      rep.check(valid && now == *before, std::string(what) + " changed while it waited, cycle " + std::to_string(count.cycles));
    if (valid && !ready)
      before = std::make_unique<T>(now);
    else
      before.reset();
  }

  void watch_held(const In& in, const Out& out) {
    for (uint32_t i = 0; i < SIDES; ++i)
      this->hold(out.rsp_valid[i], in.rsp_ready[i], out.rsp[i], held_rsp_[i], "a reply");
    this->hold(out.fwd_valid, in.fwd_ready, out.fwd, held_fwd_, "a forwarded request");
    this->hold(out.mem_req_valid, in.mem_req_ready, out.mem_req, held_mem_, "a memory request");
  }

  void watch_requests(const In& in, const Out& out) {
    for (uint32_t i = 0; i < SIDES; ++i) {
      if (!in.req_valid[i] || !out.req_ready[i])
        continue;
      moved_ = count.cycles;
      ++count.flits[i];
      held_req_[i] = false;
      Ptr p = cur_[i];
      if (at_[i] == 0)
        this->accept(p);
      if (++at_[i] == p->flits.size()) {
        at_[i] = 0;
        cur_[i].reset();
      }
    }
  }

  void accept(Ptr p) {
    const auto& h = p->a.hdr;
    p->born = count.cycles;
    live_[p->id] = p;
    if (p->foreign) {
      foreign_[p->side].push_back(p);
      return;
    }
    if (p->io) {
      p->io_todo = p->io_open = h.smask;
      io_[p->side].push_back(p);
    } else {
      p->todo = h.smask;
      if (p->todo)
        by_line_[h.addr].push_back(p);
    }
    auto& sent = by_sm_[sm_key(h.rqst)];
    while (!sent.empty() && sent.front()->settled())
      sent.pop_front();
    sent.push_back(p);
    this->retire(p);
  }

  // What its SM sent before p has taken effect.
  void check_behind(const Packet& p, const char* what) {
    auto& q = by_sm_[sm_key(p.a.hdr.rqst)];
    while (!q.empty() && q.front()->settled())
      q.pop_front();
    for (auto& e : q) {
      if (e->id >= p.id)    // p itself may have left the queue
        break;
      if (!rep.check(e->settled(), std::string(what) + " before an earlier request took effect: " + this->name(p) + ", after " + this->name(*e)))
        break;
    }
  }

  void watch_commits(const Out& out) {
    for (auto& c : out.commit) {
      if (!c.valid)
        continue;
      auto it = live_.find(c.trace);
      if (!rep.check(it != live_.end(), "an unknown request took effect: " + std::to_string(c.trace)))
        continue;
      Ptr p = it->second;
      const auto& h = p->a.hdr;
      moved_ = count.cycles;
      if (!rep.check((c.smask & ~p->todo) == 0, "took effect twice, or sectors nobody asked for: " + this->name(*p)))
        continue;
      if (h.op == FENCE || h.op == INV || h.op == FLUSH)
        this->check_behind(*p, "read");
      auto& line = by_line_[h.addr];
      for (auto& e : line) {
        if (e->id == p->id)
          break;
        rep.check(e->side != p->side || (e->todo & c.smask) == 0, this->name(*p) + " overtook " + this->name(*e));
      }
      bool legal;
      Line got = golden.run(p->a, c.smask, c.sc_fail, legal);
      rep.check(legal, "store-conditional without a reservation: " + this->name(*p));
      for (uint32_t s = 0; s < SECTORS; ++s) {
        if ((c.smask >> s) & 1)
          std::copy_n(&got[s * SECTOR_SIZE], SECTOR_SIZE, &p->expect[s * SECTOR_SIZE]);
      }
      uint32_t n = sectors_of(c.smask);
      if (h.op == WR)
        count.wr_sectors += n;
      if (p->a.is_atomic())
        count.at_sectors += n;
      if (h.op == WR || p->a.is_atomic())
        stored_[h.addr] = count.cycles;
      p->todo &= ~c.smask;
      if (p->todo == 0) {
        line.erase(std::find(line.begin(), line.end(), p));
        if (line.empty())
          by_line_.erase(h.addr);
      }
      this->retire(p);
    }
  }

  void retire(Ptr p) {
    if (p->settled() && !p->answered() && !p->foreign)
      live_.erase(p->id);
  }

  void watch_replies(Gen& gen, const In& in, const Out& out) {
    if (in.lrsp_valid && out.lrsp_ready) {
      lrsp_new_ = false;
    }
    for (uint32_t i = 0; i < SIDES; ++i) {
      if (!out.rsp_valid[i] || !in.rsp_ready[i])
        continue;
      const auto& f = out.rsp[i];
      ++count.rsp[i];
      if (f.trace >> 40 == 0 && live_.count(f.trace))
        latency = std::min(latency, count.cycles - live_[f.trace]->born);
      if (f.trace >> 40) {
        rep.check(i == XBAR && !lrsp_.empty() && f == lrsp_.front(), "a reply of another partition was changed");
        if (!lrsp_.empty())
          lrsp_.pop_front();
        continue;       // no sign that the slice itself still moves
      }
      moved_ = count.cycles;
      auto it = live_.find(f.trace);
      if (!rep.check(it != live_.end(), "a reply nobody waits for: " + std::to_string(f.trace)))
        continue;
      Ptr p = it->second;
      this->check_reply(*p, f, i);
      if (f.hdr.op != ACK) {
        ++count.rd_lines;
        count.rd_sectors += sectors_of(f.hdr.smask);
      }
      live_.erase(it);
      gen.reply(*p, f.data);
    }
  }

  void check_reply(const Packet& p, const RspFlit& f, uint32_t side) {
    const auto& h = p.a.hdr;
    auto who = [&] { return this->name(p); };
    bool data = (h.op == RD || h.op == AT_RET || ((h.op == FENCE || h.op == INV || h.op == FLUSH) && h.smask));
    uint32_t op = (h.op == RD_PUSH) ? PUSH : data ? DATA : ACK;
    const Node& dst = (op == PUSH) ? p.push.group : h.ret;
    rep.check(p.answered(), "a reply that was not wanted: " + who());
    rep.check(f.head && f.tail && f.hdr.op == op && f.hdr.dst == dst && f.hdr.status == 0, "wrong reply header: " + who());
    rep.check(side == (dst.part == self_.part ? XBAR : LINK), "the reply left on the wrong side: " + who());
    if (op == PUSH)
      rep.check(f.hdr.rmask == p.push.rmask && values(w_, f.hdr.ux) == values(w_, p.push.ux), "receivers or place changed: " + who());
    else
      rep.check(f.hdr.tag == h.tag, "wrong tag: " + who());
    rep.check(p.settled(), "answered before it took effect: " + who());
    if (op != ACK) {
      rep.check(f.hdr.smask == h.smask, "wrong sectors: " + who());
      for (uint32_t s = 0; s < SECTORS; ++s) {
        if ((h.smask >> s) & 1)
          rep.check(std::memcmp(&f.data[s * SECTOR_SIZE], &p.expect[s * SECTOR_SIZE], SECTOR_SIZE) == 0,
                    "wrong data in sector " + std::to_string(s) + ": " + who());
      }
    }
    if (h.op == FENCE || h.op == INV || h.op == FLUSH)
      this->check_behind(p, "answered");
    if (h.op == FLUSH) {
      golden.mem.each([&](uint64_t line, const Line& want) {
        auto s = stored_.find(line);
        if (s == stored_.end() || s->second >= p.born)
          return;
        rep.check(mem_.at(line) == want && !unacked_.count(line), "memory is not up to date, line " + hex(line) + ": " + who());
      });
    }
  }

  void watch_forward(const In& in, const Out& out) {
    if (!out.fwd_valid || !in.fwd_ready)
      return;
    moved_ = count.cycles;
    ++count.fwd_flits;
    if (!fwd_) {
      auto it = live_.find(out.fwd.trace);
      if (!rep.check(it != live_.end() && it->second->foreign, "forwarded what belongs here: " + std::to_string(out.fwd.trace)))
        return;
      fwd_ = it->second;
      fwd_at_ = 0;
      auto& q = foreign_[fwd_->side];
      rep.check(q.front() == fwd_, "forwarded out of order: " + this->name(*fwd_));
      q.erase(std::find(q.begin(), q.end(), fwd_));
    }
    ReqFlit want = fwd_->flits[fwd_at_];
    want.hdr.dst = {want.hdr.home.part, SLICE, want.hdr.home.slice};
    rep.check(out.fwd == want, "changed on its way: " + this->name(*fwd_));
    if (++fwd_at_ == fwd_->flits.size()) {
      live_.erase(fwd_->id);
      fwd_.reset();
    }
  }

  /////////////////////////////////////////////////////////////////////////////
  // Memory. A request takes effect when it is accepted; its answer comes when
  // the latency is over and its bytes have had their turn on the data bus.

  void watch_memory(const In& in, const Out& out) {
    if (in.mem_rsp_valid && out.mem_rsp_ready) {
      moved_ = count.cycles;
      Pending done = mem_out_[mem_offer_];
      mem_out_.erase(mem_out_.begin() + mem_offer_);
      mem_offer_ = -1;
      if (done.rsp.hdr.op == ACK && !done.io) {
        if (--unacked_[done.trace] == 0)
          unacked_.erase(done.trace);
      }
      if (done.io)
        this->io_answered(done);
      if (done.read && --reading_.at(done.read) == 0)
        reading_.erase(done.read);
    }
    if (!out.mem_req_valid || !in.mem_req_ready)
      return;
    moved_ = count.cycles;
    const auto& f = out.mem_req;
    const auto& h = f.hdr;
    rep.check(h.home == Home{self_.part, self_.index} && h.rqst == self_ && h.dst.kind == MEM, "memory request with a wrong header");
    rep.check(h.op == RD || h.op == WR, "memory request of kind " + std::to_string(h.op));
    if (f.head)
      mem_todo_ = h.smask;
    uint32_t block = this->next_block(mem_todo_);
    uint32_t bytes = port_;
    if (h.op == RD) {
      rep.check(f.head && f.tail && h.smask, "a read of memory with several flits, or of nothing");
      bytes = sectors_of(h.smask) * SECTOR_SIZE;
      count.mem_rd += bytes;
    } else {
      bytes = sectors_of(mem_todo_ & this->block_mask(block)) * SECTOR_SIZE;
      mem_todo_ &= ~this->block_mask(block);
      rep.check(f.tail == (mem_todo_ == 0), "a write to memory of the wrong length");
      count.mem_wr += bytes;
    }
    mem_busy_ = std::max(mem_busy_, double(count.cycles)) + bytes / env.mem_rate;
    bool io = l2_ref::is_io(h.addr, h.smask);
    if (h.op == RD) {
      Line data = io ? this->io_read(f) : mem_.at(h.addr);
      for (uint32_t s = h.smask; s;) {
        uint32_t b = this->next_block(s);
        Pending r;
        r.rsp.hdr = this->answer(h, DATA);
        r.rsp.hdr.smask = h.smask & this->block_mask(b);
        r.read = count.cycles + 1;             // one request per cycle: its name
        ++reading_[r.read];
        std::copy_n(&data[b * port_], port_, r.rsp.data.begin());
        this->schedule(r, f.trace, io);
        s &= ~this->block_mask(b);
      }
    } else {
      if (io)
        this->io_write(f, block);
      Line& line = mem_.at(h.addr);
      for (uint32_t b = 0; b < port_; ++b) {
        uint32_t at = block * port_ + b;
        rep.check(!f.bytes[b] || l2_ref::in_sectors(at, h.smask), "wrote bytes outside its sectors");
        if (!io && l2_ref::in_sectors(at, h.smask))
          rep.check(f.bytes[b], "part of a sector written back");
        if (f.bytes[b] && !io)
          line[at] = f.data[b];
      }
      if (f.tail) {
        rep.check(h.ackw, "a write nobody will hear about");
        Pending r;
        r.rsp.hdr = this->answer(h, ACK);
        if (!io)
          ++unacked_[h.addr];
        this->schedule(r, io ? f.trace : h.addr, io);
      }
    }
  }

  uint32_t block_mask(uint32_t block) const {
    uint32_t per = port_ / SECTOR_SIZE;
    return ((1u << per) - 1) << (block * per);
  }

  uint32_t next_block(uint32_t smask) const {
    return smask ? kth_sector(smask, 0) / (port_ / SECTOR_SIZE) : 0;
  }

  RspHdr answer(const ReqHdr& h, uint32_t op) const {
    RspHdr r;
    r.op = op;
    r.dst = h.ret;
    r.tag = h.tag;
    return r;
  }

  void schedule(Pending r, uint64_t trace, bool io) {
    r.trace = trace;
    r.io = io;
    uint64_t jitter = env.mem_jitter ? rng() % env.mem_jitter : 0;
    r.due = std::max(uint64_t(mem_busy_), count.cycles + env.mem_latency) + jitter;
    mem_out_.push_back(r);
  }

  /////////////////////////////////////////////////////////////////////////////
  // I/O: every access counts, exactly once, in the order of its input, with
  // the bytes that were asked for. A read gives another value each time.

  Packet* io_front(const MemReq& f, uint32_t smask) {
    for (auto& q : io_) {
      for (auto& p : q) {
        if (p->id != f.trace)
          continue;
        for (auto& e : q) {
          if (e == p)
            break;
          rep.check(e->io_todo == 0, this->name(*p) + " overtook I/O " + this->name(*e));
        }
        rep.check((smask & ~p->io_todo) == 0 && (f.hdr.smask & ~p->a.hdr.smask) == 0 && p->a.hdr.addr == f.hdr.addr && p->a.hdr.op == f.hdr.op,
                  "I/O done twice or changed: " + this->name(*p));
        return p.get();
      }
    }
    rep.check(false, "I/O nobody asked for, line " + hex(f.hdr.addr));
    return nullptr;
  }

  void io_trim() {
    for (auto& q : io_) {
      while (!q.empty() && q.front()->io_todo == 0)
        q.pop_front();
    }
  }

  Line io_read(const MemReq& f) {
    Line v = l2_ref::initial(0x10000000000ull + ++io_reads_);
    if (Packet* p = this->io_front(f, f.hdr.smask)) {
      p->io_todo &= ~f.hdr.smask;
      for (uint32_t b = 0; b < LINE_SIZE; ++b) {
        if (l2_ref::in_sectors(b, f.hdr.smask))
          p->expect[b] = v[b];
      }
    }
    this->io_trim();
    return v;
  }

  void io_write(const MemReq& f, uint32_t block) {
    uint32_t smask = f.hdr.smask & this->block_mask(block);
    if (Packet* p = this->io_front(f, smask)) {
      for (uint32_t b = 0; b < port_; ++b) {
        uint32_t at = block * port_ + b;
        bool want = p->a.mask[at] && l2_ref::in_sectors(at, f.hdr.smask);
        rep.check(f.bytes[b] == want && (!want || f.data[b] == p->a.data[at]), "I/O write changed: " + this->name(*p));
      }
      p->io_todo &= ~smask;
      io_wrote_[f.trace] |= smask;
    }
    this->io_trim();
  }

  void io_answered(const Pending& done) {
    auto it = live_.find(done.trace);
    if (it == live_.end())
      return;
    Ptr p = it->second;
    if (done.rsp.hdr.op == ACK) {
      p->io_open &= ~io_wrote_[done.trace];
      io_wrote_.erase(done.trace);
    } else {
      p->io_open &= ~done.rsp.hdr.smask;
    }
    this->retire(p);
  }

  Slice&   slice_;
  Shape    w_;
  Node     self_;
  uint32_t port_;

  uint64_t last_id_ = 0, last_lrsp_ = 0, moved_ = 0;
  Ptr      cur_[SIDES];
  uint32_t at_[SIDES] = {};
  bool     held_req_[SIDES] = {};

  std::map<uint64_t, Ptr> live_;
  std::unordered_map<uint64_t, std::vector<Ptr>> by_line_;
  std::unordered_map<uint32_t, std::deque<Ptr>>  by_sm_;
  std::unordered_map<uint64_t, uint64_t> stored_;     // cycle of a line's last store
  std::deque<Ptr> foreign_[SIDES], io_[SIDES];
  Ptr      fwd_;
  uint32_t fwd_at_ = 0;
  std::deque<RspFlit> lrsp_;
  bool     lrsp_new_ = false;

  std::unique_ptr<RspFlit> held_rsp_[SIDES];
  std::unique_ptr<ReqFlit> held_fwd_;
  std::unique_ptr<MemReq>  held_mem_;

  l2_ref::Memory mem_;
  std::vector<Pending> mem_out_;
  std::map<uint64_t, uint32_t> reading_;       // open reads and the flits they still owe
  int      mem_offer_ = -1;
  double   mem_busy_ = 0;
  uint32_t mem_todo_ = 0;
  uint64_t io_reads_ = 0;
  std::unordered_map<uint64_t, uint32_t> unacked_, io_wrote_;
};

} // namespace l2_bench
