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

// Packets of every kind through the lanes they use: VX_noc_pkg's structs and
// functions and the policy modules against sw/common/packet_ref.h.

#include "vl_simulator.h"
#include "VVX_noc_packet_top.h"

#include <VX_config.h>
#include "packet_ref.h"

#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <string>

using namespace packet_ref;

constexpr uint32_t STREAMS   = 5;
constexpr uint32_t HDR_WORDS = 5;
constexpr uint32_t FIELDS    = 26;
constexpr uint32_t DATA_WORDS = LINE_SIZE / 4;
constexpr uint32_t TX_LANE[STREAMS] = {SECTOR_SIZE, SECTOR_SIZE, LINE_SIZE, SECTOR_SIZE, SECTOR_SIZE};

static uint32_t checks, errors;

static void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    if (++errors <= 20)
      std::printf("ERROR: %s\n", what.c_str());
  }
}

static void compare(uint64_t got, uint64_t want, const std::string& what) {
  check(got == want, what + ": " + std::to_string(got) + ", not " + std::to_string(want));
}

///////////////////////////////////////////////////////////////////////////////

struct Flit {
  Bits hdr;                       // as packed, plus the mark of an SM-to-SM request
  std::vector<uint64_t> fields;   // what the RTL must read out of it
  std::array<uint32_t, DATA_WORDS> data{};
  uint64_t trace = 0;
  bool head = false, tail = false;
};

struct Got {
  std::vector<uint64_t> fields;
  std::array<uint32_t, DATA_WORDS> data{};
  std::vector<uint64_t> push;
};

using Packet = std::vector<Flit>;

class Bench {
public:
  Bench() : t_(sim_.operator->()), rng_(7) {
    shape.parts       = VX_CFG_NUM_PARTITIONS;
    uint32_t sockets  = std::max(1, VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE);
    shape.group       = sockets * VX_CFG_SOCKET_SIZE;
    shape.part_sms    = VX_CFG_NUM_CLUSTERS * shape.group / shape.parts;
    shape.part_slices = VX_CFG_NUM_SLICES / shape.parts;
    shape.lmem_log    = VX_CFG_LMEM_LOG_SIZE;
    shape.tag_width   = 12;
    ticks_ = sim_.reset(0);
  }

  uint32_t rnd(uint32_t n) { return rng_() % n; }

  void widths() {
    uint32_t want[] = {shape.parts, shape.part_sms, shape.part_slices, shape.index_width(), shape.smline_width(),
                       shape.group, shape.tag_width, TRACE_WIDTH, REQ_MAX_LEN, width<ReqHdr>(shape),
                       width<SmReqHdr>(shape), width<RspHdr>(shape), width<SmRspHdr>(shape), width<Push>(shape)};
    for (uint32_t i = 0; i < 14; ++i)
      compare(t_->info[i], want[i], "setting " + std::to_string(i));
    std::printf("noc_packet: %u partition(s) of %u SMs and %u slices; headers %u, %u, %u, %u bits\n", shape.parts,
                shape.part_sms, shape.part_slices, want[9], want[10], want[11], want[12]);
  }

  // A header with random legal field values.
  template <typename H>
  H random() {
    Bits b((width<H>(shape) + 31) / 32);
    for (auto& w : b)
      w = rng_();
    return unpack<H>(shape, b);
  }

  Line random_line() {
    Line l;
    for (auto& b : l)
      b = rng_();
    return l;
  }

  ByteMask random_bytes() {
    ByteMask m;
    switch (rnd(4)) {
    case 0:   // whole sectors, gaps allowed
      return byte_mask(1 + rnd(15), BYTES_SECTORS, 0, 0);
    case 1: { // one run
      uint32_t a = rnd(LINE_SIZE), b = rnd(LINE_SIZE);
      for (uint32_t i = std::min(a, b); i <= std::max(a, b); ++i)
        m[i] = true;
      return m;
    }
    case 2:   // scattered
      for (uint32_t i = 0; i < LINE_SIZE; ++i)
        m[i] = rnd(3) == 0;
      return m;
    default:  // two words, maybe in one sector
      for (uint32_t i = 0, a = 4 * rnd(32), b = 4 * rnd(32); i < 4; ++i)
        m[a + i] = m[b + i] = true;
      return m;
    }
  }

  // The flits of a request: a mask flit if needed, then the sectors present.
  template <typename H>
  Packet request(H h, const Line& line, const ByteMask& bytes) {
    if (has_payload(h.op)) {
      auto c = code_bytes(bytes);
      h.smask = c.smask;
      h.bytes = c.bytes;
      h.aux.first = c.first;
      h.aux.last  = c.last;
    }
    uint32_t len = req_len(h.op, h.smask, h.bytes);
    uint32_t mask_flit = has_mask_flit(h.op, h.bytes) && len > 1;
    Packet p(len);
    uint64_t trace = this->trace();
    for (uint32_t i = 0; i < len; ++i) {
      this->header(p[i], h, trace);
      if (mask_flit && i == 0) {
        for (uint32_t b = 0; b < LINE_SIZE; ++b)
          p[i].data[b / 32] |= uint32_t(bytes[b]) << (b % 32);
      } else if (has_payload(h.op)) {
        std::memcpy(p[i].data.data(), line.data() + SECTOR_SIZE * kth_sector(h.smask, i - mask_flit), SECTOR_SIZE);
      }
    }
    return this->marks(p);
  }

  template <typename H>
  Packet reply(const H& h, const Line& line, uint32_t lane) {
    uint32_t len = rsp_len(h.op, h.smask, lane);
    Packet p(len);
    uint64_t trace = this->trace();
    for (uint32_t i = 0; i < len; ++i) {
      this->header(p[i], h, trace);
      uint32_t at = (lane == LINE_SIZE) ? 0 : SECTOR_SIZE * kth_sector(h.smask, i);
      std::memcpy(p[i].data.data(), line.data() + at, lane);
    }
    return this->marks(p);
  }

  Packet push_read(ReqHdr h, const Push& push) {
    h.op = RD_PUSH;
    Packet p = this->request(h, Line{}, ByteMask{});
    Bits b = pack(shape, push);
    std::copy(b.begin(), b.end(), p[0].data.begin());
    return p;
  }

  void send(uint32_t stream, const Packet& p) {
    for (auto& f : p) {
      queue_[stream].push_back(f);
    }
    ++packets_;
  }

  // Runs until every flit has arrived; `stall` of 8 is the chance of a
  // receiver or a sender to pause.
  std::array<std::vector<Got>, STREAMS> run(uint32_t stall) {
    std::array<std::vector<Got>, STREAMS> got;
    std::array<std::deque<Flit>, STREAMS> expect;
    std::array<bool, STREAMS> offered{};
    uint32_t idle = 0;
    while (true) {
      bool busy = false;
      t_->in_valid = t_->in_head = t_->in_tail = 0;
      t_->out_ready = 0;
      for (uint32_t s = 0; s < STREAMS; ++s) {
        busy |= !queue_[s].empty() || !expect[s].empty();
        // a flit once offered stays until it is taken
        offered[s] = !queue_[s].empty() && (offered[s] || rnd(8) >= stall);
        if (offered[s])
          this->drive(s, queue_[s].front());
        t_->out_ready |= uint32_t(rnd(8) >= stall) << s;
      }
      if (!busy)
        return got;
      t_->eval();
      for (uint32_t s = 0; s < STREAMS; ++s) {
        if (((t_->out_valid & t_->out_ready) >> s) & 1) {
          idle = 0;
          this->take(s, expect[s], got[s]);
        }
        if (offered[s] && ((t_->in_ready >> s) & 1)) {
          expect[s].push_back(queue_[s].front());
          queue_[s].pop_front();
          offered[s] = false;
        }
      }
      ticks_ = sim_.step(ticks_, 2);
      if (++idle > 1000) {
        check(false, "no flit in 1000 cycles");
        return got;
      }
    }
  }

  void functions() {
    for (uint32_t op = 0; op < 16; ++op) {
      for (uint32_t smask = 0; smask < 16; ++smask) {
        for (uint32_t bytes = 0; bytes < 3; ++bytes) {
          t_->fn_op = op, t_->fn_smask = smask, t_->fn_bytes = bytes;
          t_->eval();
          compare(t_->fn_len & 0xff, req_len(op, smask, bytes), "request length");
          for (uint32_t i = 0; i < 3; ++i)
            compare((t_->fn_len >> (8 + 8 * i)) & 0xff, rsp_len(op, smask, SECTOR_SIZE << i), "reply length");
        }
      }
    }
    for (uint32_t smask = 0; smask < 16; ++smask) {
      t_->fn_smask = smask;
      for (uint32_t k = 0; k < sectors_of(smask); ++k) {
        t_->fn_k = k;
        t_->eval();
        compare(t_->fn_sector, kth_sector(smask, k), "sector");
      }
      for (uint32_t bytes = 0; bytes < 3; ++bytes) {
        for (uint32_t ends = 0; ends < 1024; ++ends) {
          t_->fn_bytes = bytes, t_->fn_first = ends % 32, t_->fn_last = ends / 32;
          t_->eval();
          auto want = byte_mask(smask, bytes, ends % 32, ends / 32);
          bool same = true;
          for (uint32_t b = 0; b < LINE_SIZE; ++b)
            same &= ((t_->fn_byte_mask[b / 32] >> (b % 32)) & 1) == want[b];
          check(same, "byte mask");
        }
      }
    }
    // every single run, then random sets
    for (uint32_t a = 0; a < LINE_SIZE; ++a) {
      ByteMask m;
      for (uint32_t b = a; b < LINE_SIZE; ++b) {
        m[b] = true;
        this->code(m);
      }
    }
    this->code(ByteMask{});
    for (uint32_t i = 0; i < 20000; ++i)
      this->code(this->random_bytes());
  }

  void policies() {
    for (uint32_t i = 0; i < 20000; ++i) {
      uint64_t line = ((uint64_t(rng_()) << 32) | rng_()) & ((uint64_t(1) << ADDR_WIDTH) - 1);
      Node self{rnd(shape.parts), rnd(2) ? SLICE : SM, 0};
      self.index = rnd(self.kind == SLICE ? shape.part_slices : shape.part_sms);
      Home home = addr_map(shape, line);
      if (rnd(2))
        self = {home.part, SLICE, home.slice};
      uint32_t from = rnd(shape.parts), hint = rnd(2);
      t_->pol_self = self.part | self.kind << 8 | self.index << 16;
      t_->pol_line = line;
      t_->pol_hint = hint;
      t_->pol_rqst_part = from;
      t_->eval();
      compare(t_->pol_home, home.part | home.slice << 8, "home");
      compare(t_->pol_remote, is_remote({from, SM, 0}, home), "remote");
      check(t_->pol_quiet, "a policy without copies sent something");
      for (uint32_t r = 0; r < 2; ++r) {
        auto want = route(self, home, r);
        compare((t_->pol_dst >> (24 * r)) & 0xffffff, want.dst.part | want.dst.kind << 8 | want.dst.index << 16, "next stop");
        compare((t_->pol_leave >> r) & 1, want.leave, "past the lookup");
        compare((t_->pol_keep >> r) & 1, alloc_keep(self, home, hint, r), "kept");
      }
    }
  }

  Shape shape;

private:
  uint64_t trace() { return ((uint64_t(rng_()) << 32) | rng_()) & ((uint64_t(1) << TRACE_WIDTH) - 1); }

  template <typename H>
  void header(Flit& f, const H& h, uint64_t trace) {
    f.hdr = pack(shape, h);
    f.hdr.resize(HDR_WORDS);
    if (std::is_same<H, SmReqHdr>::value)
      f.hdr.back() |= 0x80000000;
    f.fields = values(shape, h);
    f.trace  = trace;
  }

  Packet marks(Packet& p) {
    p.front().head = true;
    p.back().tail  = true;
    return p;
  }

  void drive(uint32_t s, const Flit& f) {
    t_->in_valid |= 1u << s;
    t_->in_head  |= uint32_t(f.head) << s;
    t_->in_tail  |= uint32_t(f.tail) << s;
    for (uint32_t w = 0; w < HDR_WORDS; ++w)
      t_->in_hdr[s * HDR_WORDS + w] = f.hdr[w];
    for (uint32_t w = 0; w < DATA_WORDS; ++w)
      t_->in_data[s * DATA_WORDS + w] = f.data[w];
    t_->in_trace[2 * s]     = f.trace;
    t_->in_trace[2 * s + 1] = f.trace >> 32;
  }

  void take(uint32_t s, std::deque<Flit>& expect, std::vector<Got>& got) {
    std::string at = "stream " + std::to_string(s);
    if (expect.empty()) {
      check(false, at + ": a flit nobody sent");
      return;
    }
    auto f = expect.front();
    expect.pop_front();
    compare((t_->out_head >> s) & 1, f.head, at + " head");
    compare((t_->out_tail >> s) & 1, f.tail, at + " tail");
    compare(t_->out_trace[2 * s] | uint64_t(t_->out_trace[2 * s + 1]) << 32, f.trace, at + " trace");
    Got g;
    f.fields.resize(FIELDS);
    for (uint32_t i = 0; i < FIELDS; ++i) {
      uint32_t w = 2 * (s * FIELDS + i);
      g.fields.push_back(t_->out_field[w] | uint64_t(t_->out_field[w + 1]) << 32);
      compare(g.fields.back(), f.fields[i], at + " op " + std::to_string(f.fields[0]) + " field " + std::to_string(i));
      g.push.push_back(t_->out_push[2 * i] | uint64_t(t_->out_push[2 * i + 1]) << 32);
    }
    bool same = true;
    for (uint32_t w = 0; w < DATA_WORDS; ++w) {
      g.data[w] = t_->out_data[s * DATA_WORDS + w];
      same &= w >= TX_LANE[s] / 4 || g.data[w] == f.data[w];
    }
    check(same, at + " data");
    got.push_back(g);
  }

  void code(const ByteMask& m) {
    for (uint32_t w = 0; w < 4; ++w)
      t_->fn_mask[w] = 0;
    for (uint32_t b = 0; b < LINE_SIZE; ++b)
      t_->fn_mask[b / 32] |= uint32_t(m[b]) << (b % 32);
    t_->eval();
    auto c = code_bytes(m);
    compare(t_->fn_code, c.smask | c.bytes << 8 | c.first << 16 | c.last << 24, "byte code");
    if (c.bytes != BYTES_MASK)
      check(byte_mask(c.smask, c.bytes, c.first, c.last) == m, "a byte code that stands for other bytes");
  }

  vl_simulator<VVX_noc_packet_top> sim_;
  VVX_noc_packet_top* t_;
  std::mt19937 rng_;
  uint64_t ticks_ = 0;
  std::array<std::deque<Flit>, STREAMS> queue_;
  uint32_t packets_ = 0;
};

///////////////////////////////////////////////////////////////////////////////

// An SM as a receiver: stores of other SMs in arrival order, replies by their
// operation alone. It sees only what came out of the RTL.
struct Receiver {
  const Shape& w;
  std::map<uint32_t, uint8_t> smem;               // by byte address
  std::map<uint32_t, std::array<int, LINE_SIZE>> loads; // open loads by tag, -1 not here yet

  template <typename H>
  H header(const Got& g) const {
    H h;
    uint32_t i = 0;
    H::fields(w, h, [&](auto& f, uint32_t) { f = g.fields.at(i++); });
    return h;
  }

  void put(uint32_t line, const ByteMask& m, uint32_t from, const Got& g, uint32_t n) {
    auto* p = reinterpret_cast<const uint8_t*>(g.data.data());
    for (uint32_t b = 0; b < n; ++b) {
      if (m[from + b])
        smem[line * LINE_SIZE + from + b] = p[b];
    }
  }

  // SM-to-SM writes without a mask flit, `k` counting a packet's flits.
  void store(const Got& g, uint32_t k) {
    auto h = this->header<SmReqHdr>(g);
    this->put(h.smline, byte_mask(h.smask, h.bytes, h.aux.first, h.aux.last), SECTOR_SIZE * kth_sector(h.smask, k), g, SECTOR_SIZE);
  }

  void reply(const Got& g) {
    auto h = this->header<RspHdr>(g);
    if (h.op == PUSH) {
      this->put(h.ux.smline, byte_mask(h.smask, BYTES_RUN, h.ux.first, h.ux.last), 0, g, LINE_SIZE);
    } else if (h.op == DATA) {
      auto it = loads.find(h.tag);
      check(it != loads.end(), "a reply that matches no load");
      if (it == loads.end())
        return;
      auto* p = reinterpret_cast<const uint8_t*>(g.data.data());
      for (uint32_t b = 0; b < LINE_SIZE; ++b) {
        if ((h.smask >> (b / SECTOR_SIZE)) & 1)
          it->second[b] = p[b];
      }
    }
  }
};

static Line pattern(uint32_t seed) {
  Line l;
  for (uint32_t b = 0; b < LINE_SIZE; ++b)
    l[b] = seed + 3 * b;
  return l;
}

static ByteMask run_of(uint32_t from, uint32_t to) {
  ByteMask m;
  for (uint32_t b = from; b <= to; ++b)
    m[b] = true;
  return m;
}

// Each operation once, on the lane it uses.
static void each_operation(Bench& b) {
  for (uint32_t op : {RD, WR, AT, AT_RET, FENCE, INV, FLUSH, COPY_ACK}) {
    auto h = b.random<ReqHdr>();
    h.op = op;
    b.send(0, b.request(h, b.random_line(), b.random_bytes()));
  }
  auto push = b.random<Push>();
  b.send(0, b.push_read(b.random<ReqHdr>(), push));
  for (uint32_t op : {SM_RD, SM_WR, SM_AT, SM_AT_RET}) {
    auto h = b.random<SmReqHdr>();
    h.op = op;
    b.send(0, b.request(h, b.random_line(), b.random_bytes()));
    b.send(3, b.request(h, b.random_line(), b.random_bytes()));
  }
  for (uint32_t op : {DATA, PUSH, ACK, COPY_INV}) {
    auto h = b.random<RspHdr>();
    h.op = op;
    b.send(2, b.reply(h, b.random_line(), LINE_SIZE));
    auto s = b.random<SmRspHdr>();
    s.op = op;
    b.send(1, b.reply(s, b.random_line(), SECTOR_SIZE));
    b.send(4, b.reply(s, b.random_line(), SECTOR_SIZE));
  }
  auto got = b.run(0);
  for (auto& g : got[0]) {
    if (g.fields[0] != RD_PUSH)
      continue;
    auto want = values(b.shape, push);
    want.resize(FIELDS);
    check(g.push == want, "the receivers of a push");
  }
}

static void random_traffic(Bench& b, uint32_t packets, uint32_t stall) {
  for (uint32_t i = 0; i < packets; ++i) {
    static const uint32_t req_ops[] = {RD, WR, WR, WR, AT, AT_RET, FENCE, INV, FLUSH, COPY_ACK};
    auto r = b.random<ReqHdr>();
    r.op = req_ops[b.rnd(10)];
    auto s = b.random<SmReqHdr>();
    s.op = SM_RD + b.rnd(4);
    if (b.rnd(8) == 0)
      b.send(0, b.push_read(r, b.random<Push>()));
    else if (b.rnd(2))
      b.send(0, b.request(r, b.random_line(), b.random_bytes()));
    else
      b.send(0, b.request(s, b.random_line(), b.random_bytes()));
    b.send(3, b.request(s, b.random_line(), b.random_bytes()));
    auto p = b.random<RspHdr>();
    p.op = b.rnd(4);
    b.send(2, b.reply(p, b.random_line(), LINE_SIZE));
    auto q = b.random<SmRspHdr>();
    q.op = b.rnd(4);
    b.send(1, b.reply(q, b.random_line(), SECTOR_SIZE));
    b.send(4, b.reply(q, b.random_line(), SECTOR_SIZE));
  }
  b.run(stall);
}

// Two stores of one SM to one word of another: the second stays.
static void two_stores(Bench& b) {
  Receiver y{b.shape, {}, {}};
  SmReqHdr h;
  h.op = SM_WR;
  h.dst = {0, SM, 1};
  h.smline = 9;
  auto first = b.request(h, pattern(10), run_of(40, 47));
  auto second = b.request(h, pattern(90), run_of(40, 47));
  compare(first.size(), 1, "flits of an 8-byte store");
  b.send(3, first);
  b.send(3, second);
  auto got = b.run(2);
  for (auto& g : got[3])
    y.store(g, 0);
  compare(y.smem.size(), 8, "bytes written by two 8-byte stores");
  for (uint32_t i = 40; i < 48; ++i)
    compare(y.smem[9 * LINE_SIZE + i], pattern(90)[i], "the later store");
}

// A peer copy with tag 5 arrives while the SM's own load with tag 5 is open.
static void copy_and_load(Bench& b) {
  Receiver y{b.shape, {}, {}};
  y.loads[5].fill(-1);
  auto bytes = run_of(40, 99);
  auto c = code_bytes(bytes);
  compare(c.smask, 0xe, "sectors of bytes 40-99");
  compare(c.first, 8, "first byte of bytes 40-99");
  compare(c.last, 3, "last byte of bytes 40-99");
  RspHdr push;
  push.op    = PUSH;
  push.dst   = {0, SM, 0};
  push.tag   = 5;
  push.smask = c.smask;
  push.rmask = 1;
  push.ux.smline = 7;
  push.ux.first  = c.first;
  push.ux.last   = c.last;
  RspHdr data;
  data.dst   = {0, SM, 0};
  data.tag   = 5;
  data.smask = 0x3;
  b.send(2, b.reply(push, pattern(1), LINE_SIZE));
  b.send(2, b.reply(data, pattern(2), LINE_SIZE));
  data.smask = 0xc;
  b.send(2, b.reply(data, pattern(2), LINE_SIZE));
  auto got = b.run(2);
  for (auto& g : got[2])
    y.reply(g);
  compare(y.smem.size(), 60, "bytes of the peer copy");
  for (uint32_t i = 0; i < LINE_SIZE; ++i) {
    compare(y.loads[5][i], pattern(2)[i], "the load");
    compare(y.smem.count(7 * LINE_SIZE + i), i >= 40 && i <= 99, "a byte of the peer copy");
    if (i >= 40 && i <= 99)
      compare(y.smem[7 * LINE_SIZE + i], pattern(1)[i], "a value of the peer copy");
  }
}

static void lengths_by_hand(Bench& b) {
  ReqHdr h;
  h.op = AT;
  h.aux.esize = 1;
  compare(b.request(h, pattern(0), run_of(0, 127)).size(), 4, "flits of a 128-byte reduction");
  h.op = WR;
  compare(b.request(h, pattern(0), run_of(0, 127)).size(), 4, "flits of a full line");
  compare(b.request(h, pattern(0), run_of(64, 71)).size(), 1, "flits of an 8-byte store");
  compare(b.request(h, pattern(0), run_of(28, 35)).size(), 2, "flits of 8 bytes across two sectors");
  compare(b.request(h, pattern(0), run_of(0, 3) | run_of(120, 127)).size(), 3, "flits of two words in two sectors");
  compare(b.request(h, pattern(0), run_of(0, 127) & ~run_of(50, 50)).size(), 5, "flits of a line with a hole");
  h.op = RD;
  h.smask = 0xf;
  compare(b.request(h, pattern(0), ByteMask{}).size(), 1, "flits of a read");
  SmRspHdr r;
  r.smask = 0xf;
  compare(b.reply(r, pattern(0), SECTOR_SIZE).size(), 4, "flits of a line read from another SM");
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Bench b;
  b.widths();
  lengths_by_hand(b);
  b.functions();
  b.policies();
  each_operation(b);
  two_stores(b);
  copy_and_load(b);
  random_traffic(b, 500, 0);
  random_traffic(b, 500, 2);
  random_traffic(b, 500, 5);
  std::printf("noc_packet: %u checks, %u errors\n", checks, errors);
  return errors ? 1 : 0;
}
