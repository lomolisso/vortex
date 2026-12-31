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
// fence answers after everything its SM sent before. Ledger and MemoryPort do
// this for any number of slices (hw/unittest/part_link).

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

  // A push of a fill value: it reads nothing, so it has no place in the order.
  bool blank() const { return a.hdr.op == RD_PUSH && push.ux.fill; }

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

inline std::string hex(uint64_t v) {
  char s[32];
  std::snprintf(s, sizeof(s), "0x%llx", (unsigned long long)v);
  return s;
}

// All requests that are open, the order they owe each other, and the memory
// below. A packet's `side` names the way to its home that it shares with
// others: with those it keeps its order.
class Ledger {
public:
  using Ptr = std::shared_ptr<Packet>;

  Report& rep;
  l2_ref::Golden golden;
  l2_ref::Memory mem;                // below the slices
  uint64_t now = 0, moved = 0;       // cycle, and the last one in which anything went on
  std::map<uint64_t, Ptr> live;
  std::unordered_map<uint64_t, uint32_t> unacked;     // writes per line that memory has not acknowledged

  Ledger(Report& r, const Shape& w) : rep(r), w_(w) {}

  std::string name(const Packet& p) const {
    static const char* ops[] = {"RD", "RD_PUSH", "WR", "AT", "AT_RET", "FENCE", "INV", "FLUSH"};
    const auto& h = p.a.hdr;
    return std::string(ops[h.op & 7]) + " " + std::to_string(p.id) + " of SM " + std::to_string(h.rqst.part) + "."
         + std::to_string(h.rqst.index) + ", line " + hex(h.addr) + ", sectors " + hex(h.smask) + ", accepted in cycle "
         + std::to_string(p.born) + ", now " + std::to_string(now);
  }

  // Bytes as the header codes them, a name and the flits.
  Ptr complete(Packet& p, const Node& dst) {
    auto& h = p.a.hdr;
    p.id = ++last_id_;
    h.dst = dst;
    h.ret = h.rqst;
    h.tag = tags_[(h.rqst.part << 16) | (h.rqst.kind << 12) | h.rqst.index]++ & ((uint64_t(1) << w_.tag_width) - 1);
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

  // From now on p has a place behind all that came before it.
  void accept(Ptr p) {
    const auto& h = p->a.hdr;
    if (p->io) {
      p->io_todo = p->io_open = h.smask;
      io_[way(*p)].push_back(p);
    } else {
      p->todo = p->blank() ? 0 : h.smask;
      if (p->todo)
        by_line_[h.addr].push_back(p);
    }
    auto& sent = by_sm_[sm_key(*p)];
    while (!sent.empty() && sent.front()->settled())
      sent.pop_front();
    sent.push_back(p);
    this->retire(p);
  }

  void retire(Ptr p) {
    if (p->settled() && !p->answered() && !p->foreign)
      live.erase(p->id);
  }

  void commit(const Commit& c, const Home& at, Counts& count) {
    auto it = live.find(c.trace);
    if (!rep.check(it != live.end(), "an unknown request took effect: " + std::to_string(c.trace)))
      return;
    Ptr p = it->second;
    const auto& h = p->a.hdr;
    moved = now;
    if (!rep.check((c.smask & ~p->todo) == 0, "took effect twice, or sectors nobody asked for: " + this->name(*p)))
      return;
    rep.check(h.home == at, "took effect away from its home: " + this->name(*p));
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
      stored_[h.addr] = {now, at};
    p->todo &= ~c.smask;
    if (p->todo == 0) {
      line.erase(std::find(line.begin(), line.end(), p));
      if (line.empty())
        by_line_.erase(h.addr);
    }
    this->retire(p);
  }

  void check_reply(const Packet& p, const RspFlit& f) {
    const auto& h = p.a.hdr;
    auto who = [&] { return this->name(p); };
    bool data = (h.op == RD || h.op == AT_RET || ((h.op == FENCE || h.op == INV || h.op == FLUSH) && h.smask));
    uint32_t op = (h.op == RD_PUSH) ? PUSH : data ? DATA : ACK;
    rep.check(p.answered(), "a reply that was not wanted: " + who());
    rep.check(f.head && f.tail && f.hdr.op == op && f.hdr.dst == receiver(p) && f.hdr.status == 0, "wrong reply header: " + who());
    if (op == PUSH)
      rep.check(f.hdr.rmask == p.push.rmask && values(w_, f.hdr.ux) == values(w_, p.push.ux), "receivers or place changed: " + who());
    rep.check(f.hdr.tag == h.tag, "wrong tag: " + who());
    rep.check(p.settled(), "answered before it took effect: " + who());
    if (op != ACK) {
      rep.check(f.hdr.smask == h.smask, "wrong sectors: " + who());
      for (uint32_t s = 0; s < SECTORS; ++s) {
        if (((h.smask >> s) & 1) && !p.blank())
          rep.check(std::memcmp(&f.data[s * SECTOR_SIZE], &p.expect[s * SECTOR_SIZE], SECTOR_SIZE) == 0,
                    "wrong data in sector " + std::to_string(s) + ": " + who());
      }
    }
    if (h.op == FENCE || h.op == INV || h.op == FLUSH)
      this->check_behind(p, "answered");
    if (h.op == FLUSH) {
      golden.mem.each([&](uint64_t line, const Line& want) {
        auto s = stored_.find(line);
        if (s == stored_.end() || !(s->second.home == h.home) || s->second.cycle >= p.born)
          return;
        rep.check(mem.at(line) == want && !unacked.count(line), "memory is not up to date, line " + hex(line) + ": " + who());
      });
    }
  }

  static const Node& receiver(const Packet& p) {
    return (p.a.hdr.op == RD_PUSH) ? p.push.group : p.a.hdr.ret;
  }

  // The memory below has to hold all that was ever written. Call when idle,
  // after a flush.
  void compare_memory() {
    golden.mem.each([&](uint64_t line, const Line& want) {
      rep.check(mem.at(line) == want, "memory differs after the flush, line " + hex(line));
    });
  }

  // The host changes memory behind a slice that holds nothing now.
  void host_write(uint64_t line, uint64_t value) {
    Line v = l2_ref::initial(value);
    golden.mem.at(line) = v;
    mem.at(line) = v;
  }

  void show_open() const {
    uint32_t n = 0;
    for (auto& l : live) {
      if (++n <= 8)
        std::printf("  %s, open sectors %x\n", this->name(*l.second).c_str(), l.second->todo);
    }
  }

  /////////////////////////////////////////////////////////////////////////////
  // I/O: every access counts, exactly once, in the order of its way, with the
  // bytes that were asked for. A read gives another value each time.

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

  // The bytes of f begin at byte `from` of the line and are `bytes` many.
  void io_write(const MemReq& f, uint32_t smask, uint32_t from, uint32_t bytes) {
    if (Packet* p = this->io_front(f, smask)) {
      for (uint32_t b = 0; b < bytes; ++b) {
        uint32_t at = from + b;
        bool want = p->a.mask[at] && l2_ref::in_sectors(at, f.hdr.smask);
        rep.check(f.bytes[b] == want && (!want || f.data[b] == p->a.data[at]), "I/O write changed: " + this->name(*p));
      }
      p->io_todo &= ~smask;
      io_wrote_[f.trace] |= smask;
    }
    this->io_trim();
  }

  void io_answered(uint64_t trace, const RspHdr& h) {
    auto it = live.find(trace);
    if (it == live.end())
      return;
    Ptr p = it->second;
    if (h.op == ACK) {
      p->io_open &= ~io_wrote_[trace];
      io_wrote_.erase(trace);
    } else {
      p->io_open &= ~h.smask;
    }
    this->retire(p);
  }

private:
  struct Stored { uint64_t cycle; Home home; };

  // Packets that stay in order: one way to one home, and there one SM.
  static uint64_t way(const Packet& p) {
    const auto& h = p.a.hdr;
    return (uint64_t(h.home.part) << 24) | (h.home.slice << 8) | p.side;
  }
  static uint64_t sm_key(const Packet& p) {
    const auto& n = p.a.hdr.rqst;
    return (way(p) << 32) | (n.part << 16) | (n.kind << 12) | n.index;
  }

  // What its SM sent before p has taken effect.
  void check_behind(const Packet& p, const char* what) {
    auto& q = by_sm_[sm_key(p)];
    while (!q.empty() && q.front()->settled())
      q.pop_front();
    for (auto& e : q) {
      if (e->id >= p.id)    // p itself may have left the queue
        break;
      if (!rep.check(e->settled(), std::string(what) + " before an earlier request took effect: " + this->name(p) + ", after " + this->name(*e)))
        break;
    }
  }

  Packet* io_front(const MemReq& f, uint32_t smask) {
    for (auto& q : io_) {
      for (auto& p : q.second) {
        if (p->id != f.trace)
          continue;
        for (auto& e : q.second) {
          if (e == p)
            break;
          rep.check(e->io_todo == 0, this->name(*p) + " overtook I/O " + this->name(*e));
        }
        const auto& h = p->a.hdr;
        rep.check((smask & ~p->io_todo) == 0 && (f.hdr.smask & ~h.smask) == 0 && h.addr == f.hdr.addr && h.op == f.hdr.op && h.home == f.hdr.home,
                  "I/O done twice or changed: " + this->name(*p));
        return p.get();
      }
    }
    rep.check(false, "I/O nobody asked for, line " + hex(f.hdr.addr));
    return nullptr;
  }

  void io_trim() {
    for (auto& q : io_) {
      while (!q.second.empty() && q.second.front()->io_todo == 0)
        q.second.pop_front();
    }
  }

  Shape    w_;
  uint64_t last_id_ = 0, io_reads_ = 0;
  std::unordered_map<uint32_t, uint32_t> tags_;       // the next one of each SM
  std::unordered_map<uint64_t, std::vector<Ptr>> by_line_;
  std::unordered_map<uint64_t, std::deque<Ptr>>  by_sm_;
  std::unordered_map<uint64_t, Stored> stored_;       // last store of a line
  std::map<uint64_t, std::deque<Ptr>> io_;
  std::unordered_map<uint64_t, uint32_t> io_wrote_;
};

// One request input: packet after packet, and once offered, a flit stays until
// it is taken.
struct Feed {
  Ledger::Ptr cur;
  uint32_t at = 0;
  bool     held = false;

  bool offer(Rng& rng, double idle, bool& valid, ReqFlit& flit) {
    if (!cur || (!held && chance(rng, idle)))
      return false;
    valid = held = true;
    flit = cur->flits[at];
    return true;
  }

  // The flit was taken; true if its packet is over.
  bool taken() {
    held = false;
    if (++at < cur->flits.size())
      return false;
    at = 0;
    cur.reset();
    return true;
  }
};

// Valid outputs keep their value until they are taken.
template <typename T>
class Held {
public:
  void watch(const Ledger& l, bool valid, bool ready, const T& value, const char* what) {
    if (before_)
      l.rep.check(valid && value == *before_, std::string(what) + " changed while it waited, cycle " + std::to_string(l.now));
    if (valid && !ready)
      before_ = std::make_unique<T>(value);
    else
      before_.reset();
  }

private:
  std::unique_ptr<T> before_;
};

// The memory of one slice. A request takes effect when it is accepted; its
// answer comes when the latency is over and its bytes have had their turn on
// the data bus.
class MemoryPort {
public:
  MemoryPort(Ledger& l, Rng& rng, const Env& env, const Node& self, uint32_t bytes)
    : l_(l), rng_(rng), env_(env), self_(self), port_(bytes) {}

  bool idle() const { return out_.empty(); }

  void offer(In& in) {
    // A read is open until the slice has taken its last flit.
    in.mem_req_ready = (busy_ < double(l_.now) + 64) && !chance(rng_, env_.mem_stall)
                    && (env_.mem_reads == 0 || reading_.size() < env_.mem_reads);
    if (offer_ < 0) {
      for (uint32_t k = 0; k < out_.size() && k < 64; ++k) {
        if (out_[k].due <= l_.now) {
          offer_ = k;
          break;
        }
      }
    }
    if (offer_ >= 0) {
      in.mem_rsp_valid = true;
      in.mem_rsp = out_[offer_].rsp;
    }
  }

  void watch(const In& in, const Out& out, Counts& count) {
    held_.watch(l_, out.mem_req_valid, in.mem_req_ready, out.mem_req, "a memory request");
    if (in.mem_rsp_valid && out.mem_rsp_ready) {
      l_.moved = l_.now;
      Pending done = out_[offer_];
      out_.erase(out_.begin() + offer_);
      offer_ = -1;
      if (done.rsp.hdr.op == ACK && !done.io) {
        if (--l_.unacked[done.trace] == 0)
          l_.unacked.erase(done.trace);
      }
      if (done.io)
        l_.io_answered(done.trace, done.rsp.hdr);
      if (done.read && --reading_.at(done.read) == 0)
        reading_.erase(done.read);
    }
    if (!out.mem_req_valid || !in.mem_req_ready)
      return;
    l_.moved = l_.now;
    auto& rep = l_.rep;
    const auto& f = out.mem_req;
    const auto& h = f.hdr;
    rep.check(h.home == Home{self_.part, self_.index} && h.rqst == self_ && h.dst.kind == MEM, "memory request with a wrong header");
    rep.check(h.op == RD || h.op == WR, "memory request of kind " + std::to_string(h.op));
    if (f.head)
      todo_ = h.smask;
    uint32_t block = this->next_block(todo_);
    uint32_t bytes = port_;
    if (h.op == RD) {
      rep.check(f.head && f.tail && h.smask, "a read of memory with several flits, or of nothing");
      bytes = sectors_of(h.smask) * SECTOR_SIZE;
      count.mem_rd += bytes;
    } else {
      bytes = sectors_of(todo_ & this->block_mask(block)) * SECTOR_SIZE;
      todo_ &= ~this->block_mask(block);
      rep.check(f.tail == (todo_ == 0), "a write to memory of the wrong length");
      count.mem_wr += bytes;
    }
    busy_ = std::max(busy_, double(l_.now)) + bytes / env_.mem_rate;
    bool io = l2_ref::is_io(h.addr, h.smask);
    if (h.op == RD) {
      Line data = io ? l_.io_read(f) : l_.mem.at(h.addr);
      for (uint32_t s = h.smask; s;) {
        uint32_t b = this->next_block(s);
        Pending r;
        r.rsp.hdr = this->answer(h, DATA);
        r.rsp.hdr.smask = h.smask & this->block_mask(b);
        r.read = l_.now + 1;                   // one request per cycle: its name
        ++reading_[r.read];
        std::copy_n(&data[b * port_], port_, r.rsp.data.begin());
        this->schedule(r, f.trace, io);
        s &= ~this->block_mask(b);
      }
    } else {
      if (io)
        l_.io_write(f, h.smask & this->block_mask(block), block * port_, port_);
      Line& line = l_.mem.at(h.addr);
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
          ++l_.unacked[h.addr];
        this->schedule(r, io ? f.trace : h.addr, io);
      }
    }
  }

private:
  struct Pending {
    uint64_t due;
    MemRsp   rsp;
    uint64_t trace;
    bool     io;
    uint64_t read = 0;               // which read of memory it answers
  };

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
    uint64_t jitter = env_.mem_jitter ? rng_() % env_.mem_jitter : 0;
    r.due = std::max(uint64_t(busy_), l_.now + env_.mem_latency) + jitter;
    out_.push_back(r);
  }

  Ledger&    l_;
  Rng&       rng_;
  const Env& env_;
  Node       self_;
  uint32_t   port_;
  Held<MemReq> held_;
  std::vector<Pending> out_;
  std::map<uint64_t, uint32_t> reading_;       // open reads and the flits they still owe
  int        offer_ = -1;
  double     busy_ = 0;
  uint32_t   todo_ = 0;
};

///////////////////////////////////////////////////////////////////////////////

class Bench {
public:
  Report& rep;
  Rng     rng;
  Env     env;
  Counts  count;
  Ledger  ledger;
  l2_ref::Golden& golden;
  uint64_t latency = UINT64_MAX;     // shortest from a request's first flit to its reply

  Bench(Slice& slice, Report& r, uint64_t seed)
    : rep(r), rng(seed), ledger(r, slice.shape()), golden(ledger.golden), slice_(slice), w_(slice.shape()), self_(slice.self())
    , memory_(ledger, rng, env, self_, slice.mem_bytes()) {
    slice_.reset();
  }

  bool idle() const {
    return ledger.live.empty() && !feed_[0].cur && !feed_[1].cur && lrsp_.empty() && memory_.idle();
  }

  // Runs until the generator has finished and everything is answered, or for
  // `cycles` cycles. False if the slice got stuck.
  bool run(Gen& gen, uint64_t cycles = 0) {
    uint64_t end = cycles ? count.cycles + cycles : UINT64_MAX;
    while (count.cycles < end) {
      if (cycles == 0 && gen.finished() && this->idle())
        return true;
      this->cycle(gen);
      if (count.cycles - ledger.moved > 20000) {
        rep.check(false, "stuck, " + std::to_string(ledger.live.size()) + " requests open");
        ledger.show_open();
        return false;
      }
      if (rep.errors > 20)
        return false;
    }
    return true;
  }

  void compare_memory() { ledger.compare_memory(); }

  void host_write(uint64_t line) { ledger.host_write(line, rng()); }

private:
  using Ptr = Ledger::Ptr;

  void cycle(Gen& gen) {
    In in;
    this->offer(gen, in);
    Out out = slice_.eval(in);
    this->watch_held(in, out);
    this->watch_requests(in, out);
    for (auto& c : out.commit) {
      if (c.valid)
        ledger.commit(c, {self_.part, self_.index}, count);
    }
    this->watch_replies(gen, in, out);
    this->watch_forward(in, out);
    memory_.watch(in, out, count);
    slice_.tick();
    ledger.now = ++count.cycles;
  }

  void offer(Gen& gen, In& in) {
    for (uint32_t i = 0; i < SIDES; ++i) {
      if (!feed_[i].cur) {
        Packet p;
        p.side = i;
        if (!chance(rng, env.idle) && gen.next(i, p)) {
          p.foreign = !(p.a.hdr.home == Home{self_.part, self_.index});
          feed_[i].cur = ledger.complete(p, self_);
        }
      }
      feed_[i].offer(rng, env.idle, in.req_valid[i], in.req[i]);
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
    memory_.offer(in);
  }

  void watch_held(const In& in, const Out& out) {
    for (uint32_t i = 0; i < SIDES; ++i)
      held_rsp_[i].watch(ledger, out.rsp_valid[i], in.rsp_ready[i], out.rsp[i], "a reply");
    held_fwd_.watch(ledger, out.fwd_valid, in.fwd_ready, out.fwd, "a forwarded request");
  }

  void watch_requests(const In& in, const Out& out) {
    for (uint32_t i = 0; i < SIDES; ++i) {
      if (!in.req_valid[i] || !out.req_ready[i])
        continue;
      ledger.moved = ledger.now;
      ++count.flits[i];
      if (feed_[i].at == 0)
        this->accept(feed_[i].cur);
      feed_[i].taken();
    }
  }

  void accept(Ptr p) {
    p->born = count.cycles;
    ledger.live[p->id] = p;
    if (p->foreign)
      foreign_[p->side].push_back(p);
    else
      ledger.accept(p);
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
      if (f.trace >> 40) {
        rep.check(i == XBAR && !lrsp_.empty() && f == lrsp_.front(), "a reply of another partition was changed");
        if (!lrsp_.empty())
          lrsp_.pop_front();
        continue;       // no sign that the slice itself still moves
      }
      ledger.moved = ledger.now;
      auto it = ledger.live.find(f.trace);
      if (!rep.check(it != ledger.live.end(), "a reply nobody waits for: " + std::to_string(f.trace)))
        continue;
      Ptr p = it->second;
      latency = std::min(latency, count.cycles - p->born);
      rep.check(i == (Ledger::receiver(*p).part == self_.part ? XBAR : LINK), "the reply left on the wrong side: " + ledger.name(*p));
      ledger.check_reply(*p, f);
      if (f.hdr.op != ACK) {
        ++count.rd_lines;
        count.rd_sectors += sectors_of(f.hdr.smask);
      }
      ledger.live.erase(it);
      gen.reply(*p, f.data);
    }
  }

  void watch_forward(const In& in, const Out& out) {
    if (!out.fwd_valid || !in.fwd_ready)
      return;
    ledger.moved = ledger.now;
    ++count.fwd_flits;
    if (!fwd_) {
      auto it = ledger.live.find(out.fwd.trace);
      if (!rep.check(it != ledger.live.end() && it->second->foreign, "forwarded what belongs here: " + std::to_string(out.fwd.trace)))
        return;
      fwd_ = it->second;
      fwd_at_ = 0;
      auto& q = foreign_[fwd_->side];
      rep.check(q.front() == fwd_, "forwarded out of order: " + ledger.name(*fwd_));
      q.erase(std::find(q.begin(), q.end(), fwd_));
    }
    ReqFlit want = fwd_->flits[fwd_at_];
    want.hdr.dst = {want.hdr.home.part, SLICE, want.hdr.home.slice};
    rep.check(out.fwd == want, "changed on its way: " + ledger.name(*fwd_));
    if (++fwd_at_ == fwd_->flits.size()) {
      ledger.live.erase(fwd_->id);
      fwd_.reset();
    }
  }

  Slice&   slice_;
  Shape    w_;
  Node     self_;
  MemoryPort memory_;
  Feed     feed_[SIDES];
  std::deque<Ptr> foreign_[SIDES];
  Ptr      fwd_;
  uint32_t fwd_at_ = 0;
  uint64_t last_lrsp_ = 0;
  std::deque<RspFlit> lrsp_;
  bool     lrsp_new_ = false;
  Held<RspFlit> held_rsp_[SIDES];
  Held<ReqFlit> held_fwd_;
};

} // namespace l2_bench
