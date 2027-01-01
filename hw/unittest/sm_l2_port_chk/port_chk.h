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
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>
#include <VX_config.h>

// Black-box check of an SM's port to the L2, for the RTL and for SimX. Nothing
// here includes sm_l2_port_ref.h or packet_ref.h: this file has its own reading
// of the packet format, its own memory and its own idea of what a request costs.
//
// Two memories see the same requests: one in the order in which the port takes
// them from the sources, one behind the port, fed only by the packets that come
// out. Every answer must be what the first memory held when the request was
// taken. Limits of rates and flit counts are counted by hand from the format:
// a lane of 32 bytes out, of 128 bytes in, one flit per cycle.

namespace port_chk {

constexpr uint32_t SRCS    = 3;      // the L1, the copy engine, the shared caches (half lines)
constexpr uint32_t LINE    = 128;
constexpr uint32_t SECTOR  = 32;
constexpr uint32_t TAGS    = 512;    // of a source: more than the port's table holds
constexpr uint32_t ENTRIES = VX_CFG_SM_L2_ENTRIES;
constexpr uint32_t SM      = 3;      // the last of the four SMs of one partition
constexpr uint32_t QUIET   = 64;     // more cycles than a request or an answer has stages inside

using Line  = std::array<uint8_t, LINE>;
using Bytes = std::bitset<LINE>;

enum Op { READ, WRITE, ADD, FENCE, FLUSH };

struct Ask {
  Op       op = READ;
  uint64_t line = 0;
  Bytes    bytes;
  Line     data{};
  uint32_t tag = 0, warp = 0, thread = 0;

  bool answered() const { return op != WRITE; }
};

struct Flit {
  bool     head = false, tail = false;
  uint32_t op = 0, part = 0, index = 0, tag = 0, smask = 0, bytes = 0;
  uint32_t aop = 0, esize = 0, warp = 0, thread = 0, first = 0, last = 0;
  uint64_t addr = 0;
  std::array<uint8_t, SECTOR> data{};
  const Bytes* mask = nullptr;       // SimX's packets carry their byte mask beside the header
};

struct Reply {
  uint32_t tag = 0, smask = 0;
  Line     data{};
};

struct Case {
  std::string      name;
  std::vector<Ask> asks[SRCS];
  uint32_t lat_min = 1, lat_max = 1;  // of the L2, any order if they differ
  uint32_t phases = 0;                // of random stops on every side; then all is open
  int      stopped = -1;              // a source that takes no answer until nothing moves any more
  double   min_reply = 0;             // bytes per cycle, from the first to the last answer
  uint32_t flits_each = 0;            // of every request, and no free cycle between them
};

class Checker {
public:
  explicit Checker(uint64_t seed) : rng_(seed) {}

  uint64_t checks = 0, errors = 0;

  // ---- A cycle: begin(), what the port did, end(). ----

  void begin() {
    if (phase_left_ == 0 && phases_ != 0) {
      --phases_;
      phase_left_ = 1 + this->pick(300);
      for (auto& g : gate_)
        g = std::array<uint32_t, 5>{0, 1, 4, 8, 8}[this->pick(5)];
    } else if (phase_left_ == 0) {
      gate_.fill(8);
    } else {
      --phase_left_;
    }
    for (uint32_t s = 0; s < SRCS; ++s) {
      auto& q = src_[s];
      q.fresh = false;
      if (!q.shown && !q.todo.empty() && !q.free.empty() && this->open(s)) {
        q.now = q.todo.front();
        q.todo.pop_front();
        q.now.tag = q.free.back();     // the tag that came home last goes out first
        q.free.pop_back();
        q.shown = q.fresh = true;
        q.passed = 0;
      }
      taker_[s] = this->open(SRCS + s) && (int(s) != stopped_);
    }
    lane_ = this->open(2 * SRCS);
    if (!reply_shown_ && this->open(2 * SRCS + 1)) {
      std::vector<size_t> due;
      for (size_t i = 0; i < l2_.size(); ++i) {
        if (l2_[i].at <= now_)
          due.push_back(i);
      }
      if (!due.empty()) {
        const size_t i = due[shuffle_ ? this->pick(due.size()) : 0];
        reply_ = l2_[i].reply;
        l2_.erase(l2_.begin() + i);
        reply_shown_ = true;
      }
    }
    events_ = accepts_ = 0;
  }

  const Ask*   offer(uint32_t s) const { return src_[s].shown ? &src_[s].now : nullptr; }
  bool         fresh(uint32_t s) const { return src_[s].fresh; }
  bool         taker(uint32_t s) const { return taker_[s]; }
  bool         lane() const { return lane_; }
  const Reply* reply() const { return reply_shown_ ? &reply_ : nullptr; }

  void accepted(uint32_t s) {
    auto& q = src_[s];
    ++events_;
    this->check(++accepts_ == 1, "two requests taken in one cycle");
    if (!this->check(q.shown, "a request taken that nobody shows"))
      return;
    for (uint32_t o = 0; o < SRCS; ++o) {
      if (o != s && src_[o].shown && !src_[o].fresh)
        this->check(++src_[o].passed <= SRCS - 1, "a source waits longer than one round");
    }
    const Ask& a = q.now;
    Owed owed;
    auto& mem = this->line(taken_, a.line);
    switch (a.op) {
    case READ:
      owed = {a.bytes, mem};
      break;
    case WRITE:
      this->write(mem, a.bytes, a.data);
      ++writes_taken_;
      break;
    case ADD:
      owed = {a.bytes, mem};
      this->add(mem, a.bytes, a.data);
      break;
    default:
      break;
    }
    if (a.answered())
      q.owed[a.tag] = owed;
    else
      q.free.push_back(a.tag);
    out_.push_back({a, writes_taken_});
    q.shown = false;
  }

  void flit(const Flit& f) {
    ++events_;
    if (flits_++ == 0)
      first_flit_ = now_;
    last_flit_ = now_;
    this->check(f.head == packet_.empty(), "head of a packet");
    packet_.push_back(f);
    const Flit& h = packet_.front();
    this->check(f.op == h.op && f.tag == h.tag && f.addr == h.addr && f.smask == h.smask, "a header that changes inside a packet");
    if (f.head && this->replies(f.op)) {
      this->check(f.tag < ENTRIES, "a tag beyond the table");
      this->check(tags_.insert(f.tag).second, "a tag that still waits for its answer");
      this->check(tags_.size() <= ENTRIES, "more open requests than entries");
    }
    if (f.tail) {
      this->arrive();
      packet_.clear();
    }
  }

  void reply_taken() {
    ++events_;
    this->check(reply_shown_ && tags_.erase(reply_.tag) == 1, "a reply taken twice");
    reply_shown_ = false;
  }

  // `have`: the bytes of the line that the interface can carry.
  void answered(uint32_t s, uint32_t tag, const Line& data, const Bytes& have) {
    ++events_;
    this->check(answers_ == 0 || last_answer_ != now_, "two answers in one cycle");
    if (answers_++ == 0)
      first_answer_ = now_;
    last_answer_ = now_;
    auto& q = src_[s];
    auto it = q.owed.find(tag);
    if (!this->check(it != q.owed.end(), "an answer nobody waits for"))
      return;
    auto& want = it->second;
    this->check((want.bytes & ~have).none(), "an answer without all its bytes");
    answer_bytes_ += want.bytes.count();
    bool same = true;
    for (uint32_t b = 0; b < LINE; ++b)
      same &= !want.bytes[b] || data[b] == want.data[b];
    this->check(same, "another value than the memory had");
    q.owed.erase(it);
    q.free.push_back(tag);
  }

  // Whether the case goes on. `empty` is the port's own word.
  bool end(bool empty) {
    ++now_;
    if (errors >= 20)
      return false;
    const bool all = this->all_done();
    const bool open = phases_ == 0 && phase_left_ == 0;
    // A reply that stands on the lane holds back all that come after it.
    quiet_ = (events_ == 0 && open && (l2_.empty() || reply_shown_)) ? quiet_ + 1 : 0;
    if (quiet_ < QUIET)
      return true;
    quiet_ = 0;
    if (stopped_ >= 0) {
      // Everybody else may only stand because the reply lane does.
      this->check(!src_[stopped_].owed.empty(), "the stopped source waits for nothing");
      stood_ = true;
      stopped_ = -1;
      return true;
    }
    this->check(all, "the port stands still with work left");
    this->check(empty == all, "the port's empty");
    return false;
  }

  template <typename Play>
  void run(const Case& c, Play play) {
    name_ = c.name;
    for (uint32_t s = 0; s < SRCS; ++s) {
      src_[s] = Source();
      src_[s].todo.assign(c.asks[s].begin(), c.asks[s].end());
      for (uint32_t t = 0; t < TAGS; ++t)
        src_[s].free.push_back(t * 367 % TAGS);
    }
    taken_.clear(); behind_.clear(); out_.clear(); packet_.clear(); tags_.clear(); l2_.clear();
    now_ = quiet_ = flits_ = answers_ = answer_bytes_ = writes_taken_ = writes_arrived_ = 0;
    lat_min_ = c.lat_min; lat_max_ = c.lat_max; shuffle_ = c.lat_max > c.lat_min;
    phases_ = c.phases; phase_left_ = 0; stopped_ = c.stopped; stood_ = false;
    reply_shown_ = false;
    const uint64_t before = errors;
    size_t asks = 0;
    for (auto& a : c.asks)
      asks += a.size();
    play();
    if (errors == before) {
      this->check(taken_ == behind_, "the two memories differ");
      this->check(writes_taken_ == writes_arrived_, "writes lost or doubled");
      this->check(c.stopped < 0 || stood_, "the stopped source was never waited for");
    }
    const double in  = answers_ ? double(answer_bytes_) / (last_answer_ - first_answer_ + 1) : 0;
    const double out = flits_ ? double(flits_) / (last_flit_ - first_flit_ + 1) : 0;
    if (c.min_reply != 0)
      this->check(in >= c.min_reply, "answers come too slowly");
    if (c.flits_each != 0) {
      this->check(flits_ == uint64_t(c.flits_each) * asks, "another number of flits");
      this->check(flits_ == last_flit_ - first_flit_ + 1, "free cycles between the flits");
    }
    std::printf("%-34s %7lu asks %8lu flits (%.3f per cycle), %7lu answers (%6.1f B per cycle), %lu cycles%s\n", c.name.c_str(),
                (unsigned long)asks, (unsigned long)flits_, out, (unsigned long)answers_, in, (unsigned long)now_,
                errors == before ? "" : "  <-- ERRORS");
  }

  uint32_t pick(uint32_t n) { return rng_() % n; }

  int report(const char* who) const {
    std::printf("%s %s: %lu checks, %lu errors, %u entries\n", errors ? "FAILED" : "PASSED", who,
                (unsigned long)checks, (unsigned long)errors, ENTRIES);
    return errors != 0;
  }

  bool check(bool ok, const char* what) {
    ++checks;
    if (!ok && ++errors <= 20)
      std::printf("ERROR: %s, cycle %lu: %s\n", name_.c_str(), (unsigned long)now_, what);
    return ok;
  }

private:
  struct Owed { Bytes bytes; Line data{}; };
  struct Sent { Ask ask; uint64_t writes; };
  struct Due  { uint64_t at; Reply reply; };
  struct Source {
    std::deque<Ask> todo;
    Ask  now;
    bool shown = false, fresh = false;
    uint32_t passed = 0;
    std::map<uint32_t, Owed> owed;
    std::vector<uint32_t> free;
  };
  using Memory = std::map<uint64_t, Line>;

  bool open(uint32_t g) { return this->pick(8) < gate_[g]; }

  bool all_done() const {
    for (auto& q : src_) {
      if (!q.todo.empty() || q.shown || !q.owed.empty())
        return false;
    }
    return out_.empty() && packet_.empty() && l2_.empty() && !reply_shown_ && tags_.empty();
  }

  static Line& line(Memory& m, uint64_t at) {
    auto it = m.find(at);
    if (it == m.end()) {
      Line l;
      for (uint32_t b = 0; b < LINE; ++b)
        l[b] = uint8_t((at * 0x9E3779B97F4A7C15ull >> 40) + b * 151 + (at >> 13));
      it = m.emplace(at, l).first;
    }
    return it->second;
  }

  static void write(Line& mem, const Bytes& bytes, const Line& data) {
    for (uint32_t b = 0; b < LINE; ++b)
      if (bytes[b])
        mem[b] = data[b];
  }

  // Little endian: a carry goes to the next byte.
  static void add(Line& mem, const Bytes& bytes, const Line& data) {
    uint32_t carry = 0;
    for (uint32_t b = 0; b < LINE; ++b) {
      if (bytes[b]) {
        carry += uint32_t(mem[b]) + data[b];
        mem[b] = uint8_t(carry);
        carry >>= 8;
      }
    }
  }

  static bool replies(uint32_t op) { return op != 2; }

  // Flits on a 32-byte lane: the sectors touched, and one more for the mask if
  // the bytes are neither whole sectors nor one run.
  static uint32_t cost(const Ask& a) {
    if (a.op != WRITE && a.op != ADD)
      return 1;
    uint32_t sectors = 0, runs = 0;
    bool whole = true;
    for (uint32_t s = 0; s < LINE / SECTOR; ++s) {
      uint32_t n = 0;
      for (uint32_t b = 0; b < SECTOR; ++b)
        n += a.bytes[s * SECTOR + b];
      sectors += (n != 0);
      whole &= (n == 0 || n == SECTOR);
    }
    for (uint32_t b = 0; b < LINE; ++b)
      runs += a.bytes[b] && (b == 0 || !a.bytes[b - 1]);
    return sectors + (!whole && runs > 1);
  }

  void arrive() {
    static constexpr uint32_t CODE[] = {0, 2, 4, 5, 7};   // RD, WR, AT_RET, FENCE, FLUSH
    const Flit& h = packet_.front();
    if (!this->check(!out_.empty(), "a packet nobody asked for"))
      return;
    const Ask a = out_.front().ask;
    const uint64_t writes = out_.front().writes;
    out_.pop_front();
    this->check(h.op == CODE[a.op], "another operation, or not in order");
    this->check(h.addr == a.line, "another line, or not in order");
    this->check(h.part == 0 && h.index == SM, "another requester");
    this->check(packet_.size() == cost(a), "a packet of another length");

    // The bytes the packet names.
    const bool carries = (h.op == 2 || h.op == 4);
    Bytes bytes;
    size_t at = 0;
    if (carries && h.bytes == 2) {
      for (uint32_t b = 0; b < LINE; ++b)
        bytes[b] = (packet_[0].data[b / 8] >> (b % 8)) & 1;
      at = 1;
    } else {
      int lo = -1, hi = -1;
      for (uint32_t b = 0; b < LINE; ++b) {
        if ((h.smask >> (b / SECTOR)) & 1) {
          bytes[b] = true;
          if (lo < 0)
            lo = b;
          hi = b;
        }
      }
      if (carries && h.bytes == 1) {
        for (int b = lo; b < lo + int(h.first); ++b)
          bytes[b] = false;
        for (int b = hi - int(SECTOR - 1 - h.last) + 1; b <= hi; ++b)
          bytes[b] = false;
      }
    }
    if (carries && h.mask)
      this->check(*h.mask == bytes, "a byte mask that is not the header's");
    Line data{};
    for (uint32_t s = 0; carries && s < LINE / SECTOR; ++s) {
      if (((h.smask >> s) & 1) && this->check(at < packet_.size(), "a packet without all its sectors"))
        std::copy(packet_[at].data.begin(), packet_[at].data.end(), data.begin() + s * SECTOR), ++at;
    }

    auto& mem = this->line(behind_, h.addr);
    Reply r;
    r.tag   = h.tag;
    r.smask = h.smask;
    for (auto& b : r.data)
      b = uint8_t(rng_());             // what was not asked for is noise
    switch (h.op) {
    case 0:
      this->check(bytes == a.bytes, "a read of other sectors");
      break;
    case 2:
      this->check(bytes == a.bytes, "a write of other bytes");
      this->write(mem, bytes, data);
      ++writes_arrived_;
      break;
    case 4:
      this->check(bytes == a.bytes, "an atomic on other bytes");
      this->check(h.aop == 2 && (2u << h.esize) == a.bytes.count(), "another atomic");
      this->check(h.warp == a.warp && h.thread == a.thread, "another thread's atomic");
      break;
    default:
      this->check(h.smask == 0xf, "a fence with sectors");
      this->check(writes_arrived_ == writes, "a fence that did not wait for the SM's writes");
      break;
    }
    if (this->replies(h.op)) {
      if (h.op == 0 || h.op == 4) {
        for (uint32_t b = 0; b < LINE; ++b)
          if (bytes[b])
            r.data[b] = mem[b];
      }
      if (h.op == 4)
        this->add(mem, bytes, data);
      l2_.push_back({now_ + lat_min_ + this->pick(lat_max_ - lat_min_ + 1), r});
    }
  }

  std::mt19937_64 rng_;
  std::string name_;
  Source src_[SRCS];
  std::array<uint32_t, 2 * SRCS + 2> gate_{};
  std::array<bool, SRCS> taker_{};
  bool lane_ = false, reply_shown_ = false, shuffle_ = false, stood_ = false;
  Reply reply_;
  Memory taken_, behind_;
  std::deque<Sent> out_;
  std::vector<Flit> packet_;
  std::set<uint32_t> tags_;
  std::deque<Due> l2_;
  uint32_t lat_min_ = 1, lat_max_ = 1, phases_ = 0, phase_left_ = 0, events_ = 0, accepts_ = 0;
  int stopped_ = -1;
  uint64_t now_ = 0, quiet_ = 0, flits_ = 0, answers_ = 0, answer_bytes_ = 0, writes_taken_ = 0, writes_arrived_ = 0;
  uint64_t first_flit_ = 0, last_flit_ = 0, first_answer_ = 0, last_answer_ = 0;
};

class Cases {
public:
  explicit Cases(Checker& c) : c_(c) { std::setvbuf(stdout, nullptr, _IOLBF, 0); }

  template <typename Play>
  void all(Play play) {
    // Few lines, so that reads, writes and atomics of all sources meet.
    for (uint32_t lines : {2u, 40u, 4000u})
      c_.run(this->soup("soup, " + std::to_string(lines) + " lines", lines, 30000, 1, 250, 400), play);
    c_.run(this->soup("soup, a fast L2", 8, 30000, 1, 3, 400), play);
    c_.run(this->soup("soup, never a stop", 40, 30000, 1, 250, 0), play);
    for (uint32_t s = 0; s < SRCS; ++s) {
      auto k = this->soup("source " + std::to_string(s) + " takes nothing", 40, 4000, 1, 40, 0);
      k.stopped = s;
      c_.run(k, play);
    }

    // Loads: 128 B per cycle in, so a line's 1, 2 or 4 sectors take one cycle.
    // The table's entries over the round trip must not be the limit: 150 cycles.
    for (uint32_t s : {0u, 1u}) {
      for (uint32_t smask : {0xfu, 0x3u, 0xcu, 0x9u, 0x1u, 0x8u}) {
        Case k;
        k.name = "reads of sectors " + std::to_string(smask) + ", source " + std::to_string(s);
        k.lat_min = k.lat_max = 150;
        k.flits_each = (ENTRIES >= 256) ? 1 : 0;
        k.min_reply  = (ENTRIES >= 256) ? 0.9 * 32 * std::bitset<4>(smask).count() : 0;
        for (uint32_t i = 0; i < 4000; ++i)
          k.asks[s].push_back(this->ask(READ, this->base(0) + i, sectors(smask)));
        c_.run(k, play);
      }
    }

    // Stores: 32 B per cycle out. Flits by hand, from the bytes of the line.
    struct { const char* name; uint32_t flits; Bytes bytes; } const stores[] = {
      {"stores of whole lines",            4, run(0, 127)},
      {"stores of two whole sectors",      2, sectors(0x9)},
      {"stores of 8 bytes",                1, run(68, 75)},
      {"stores of 8 bytes in 2 sectors",   2, run(28, 35)},
      {"stores of the last byte",          1, run(127, 127)},
      {"stores of bytes 0 and 2",          2, run(0, 0) | run(2, 2)},
      {"stores without byte 127",          4, run(0, 126)},
      {"stores without byte 64",           5, run(0, 63) | run(65, 127)},
      {"stores of a sector and a byte",    3, sectors(0x1) | run(96, 96)},
    };
    for (auto& t : stores) {
      Case k;
      k.name = t.name;
      k.flits_each = t.flits;
      for (uint32_t i = 0; i < 2000; ++i)
        k.asks[0].push_back(this->ask(WRITE, this->base(0) + i % 700, t.bytes));
      c_.run(k, play);
    }
  }

private:
  static Bytes run(uint32_t lo, uint32_t hi) {
    Bytes b;
    for (uint32_t i = lo; i <= hi; ++i)
      b[i] = true;
    return b;
  }
  static Bytes sectors(uint32_t smask) {
    Bytes b;
    for (uint32_t s = 0; s < 4; ++s)
      if ((smask >> s) & 1)
        b |= run(s * SECTOR, s * SECTOR + SECTOR - 1);
    return b;
  }

  // Away from the I/O addresses, up to the highest address there is.
  static uint64_t base(uint32_t i) {
    const uint64_t lines = (uint64_t(1) << VX_CFG_MEM_ADDR_WIDTH) / LINE;
    return i ? lines - 4096 : 0x80000000ull / LINE;
  }

  Ask ask(Op op, uint64_t line, const Bytes& bytes) {
    Ask a;
    a.op     = op;
    a.line   = line;
    a.bytes  = bytes;
    a.warp   = c_.pick(VX_CFG_NUM_WARPS);
    a.thread = c_.pick(VX_CFG_NUM_THREADS);
    for (auto& b : a.data)
      b = uint8_t(c_.pick(256));
    return a;
  }

  // `lo`, `size`: the part of the line that the source can ask for.
  Ask any(uint32_t lines, uint32_t lo, uint32_t size) {
    const uint64_t line = this->base(c_.pick(2)) + c_.pick(lines);
    const Bytes part = run(lo, lo + size - 1);
    const uint32_t what = c_.pick(100);
    if (what < 40) {
      Bytes b;
      while (b.none())
        b = sectors(c_.pick(16)) & part;
      return this->ask(READ, line, b);
    }
    if (what < 52) {
      const uint32_t bytes = c_.pick(2) ? 4 : 8;
      const uint32_t at = lo + c_.pick(size / bytes) * bytes;
      return this->ask(ADD, line, run(at, at + bytes - 1));
    }
    if (what < 55)
      return this->ask(what == 54 ? FLUSH : FENCE, line, run(0, LINE - 1));
    Bytes b;
    while (b.none()) {
      const uint32_t x = lo + c_.pick(size), y = lo + c_.pick(size);
      switch (c_.pick(6)) {
      case 0: b = part; break;
      case 1: b = sectors(c_.pick(16)) & part; break;
      case 2: b = run(std::min(x, y), std::max(x, y)); break;
      case 3: b = run(x, x) | run(y, y); break;
      case 4:
        for (uint32_t w = lo; w < lo + size; w += 4)
          if (c_.pick(2))
            b |= run(w, w + 3);
        break;
      default:
        for (uint32_t i = lo; i < lo + size; ++i)
          b[i] = c_.pick(2);
      }
    }
    return this->ask(WRITE, line, b);
  }

  Case soup(const std::string& name, uint32_t lines, uint32_t asks, uint32_t lat_min, uint32_t lat_max, uint32_t phases) {
    Case k;
    k.name = name;
    k.lat_min = lat_min;
    k.lat_max = lat_max;
    k.phases = phases;
    for (uint32_t s = 0; s < SRCS; ++s) {
      for (uint32_t i = 0; i < asks; ++i)
        k.asks[s].push_back(this->any(lines, (s == 2) ? 64 * c_.pick(2) : 0, (s == 2) ? 64 : LINE));
    }
    return k;
  }

  Checker& c_;
};

} // namespace port_chk
