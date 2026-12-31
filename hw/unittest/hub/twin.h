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
// The hub against its SimX twin (sim/simx/hub.cpp), cycle by cycle: each model
// runs alone under the same rules (what a slice asks and when, when memory and
// slices stall), and the two logs of every flit taken from a slice, every
// request on the memory bus and every answer must be equal. Each run is checked
// by itself too, against what the slices asked: a slice's requests reach the bus
// once and in its order, with their bytes, byte enables and I/O mark, and memory
// kept as bytes gives what each read must bring.
#pragma once

#include <hub.h>
#include <mem_packet.h>

#include <array>
#include <deque>
#include <map>
#include <random>

namespace twin {

constexpr uint32_t LANES   = VX_CFG_NUM_SLICES;
constexpr uint32_t IOS     = VX_CFG_L2_SLICE_IOS;
constexpr uint32_t BYTES   = VX_CFG_L2_SLICE_MEM_BYTES;
constexpr uint32_t BLOCKS  = 128 / BYTES;
constexpr uint32_t SECTORS = 4 / BLOCKS;
constexpr uint32_t IO_LINES = 0x10000 / 128;      // the I/O region ends there

using Block = std::array<uint8_t, BYTES>;

struct Env {
  const char* name;
  uint32_t load, bus_stall, rsp_stall;   // percent
  uint32_t latency;                      // of memory, the shortest and the spread
  uint32_t stopped;                      // slices that take no answer for the first half
  uint32_t memory_stops;                 // memory takes nothing for so many cycles of 1000
};

struct Flit { bool head, tail, write; uint32_t smask, line, index; Block data; uint64_t bytes; };

struct Request { bool write, io; uint64_t block; Block data; uint64_t bytes; };

struct Back { uint32_t tag; Block data; uint64_t due; };

struct Answer { bool ack; uint32_t smask, tag; Block data; };

// Kind 0: a flit taken; 1: a request on the bus; 2: an answer.
struct Event {
  uint64_t cycle;
  uint32_t kind, lane;
  uint64_t a, b, c;
  bool operator==(const Event& o) const {
    return cycle == o.cycle && kind == o.kind && lane == o.lane && a == o.a && b == o.b && c == o.c;
  }
};

inline uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

inline uint64_t digest(const Block& d, uint64_t bytes) {
  uint64_t h = 0;
  for (uint32_t i = 0; i < BYTES; ++i)
    h = mix(h ^ (((bytes >> i) & 1) ? d[i] : 0x100));
  return h;
}

// The slices, and memory, around one model.
class Loop {
public:
  Loop(const char* model, const Env& env, uint32_t cycles, uint32_t seed)
    : model_(model), env_(env), cycles_(cycles), seed_(seed), lanes_(LANES) {
    for (uint32_t i = 0; i < LANES; ++i)
      lanes_[i].rng.seed(mix(seed * 1000 + i));
  }

  // The start of a cycle: what is offered in it. False once all is over.
  bool drive(uint64_t now) {
    now_ = now;
    bool open = false;
    for (uint32_t i = 0; i < LANES; ++i) {
      auto& l = lanes_[i];
      for (uint32_t e = 0; e < IOS; ++e) {
        if (now < cycles_ && l.open[e].smask == 0 && l.out.size() < 2 * BLOCKS && this->chance(env_.load, 1, i * IOS + e))
          this->ask(i, e);
        open |= (l.open[e].smask != 0);
      }
    }
    if (offered_ < 0) {
      for (uint32_t k = 0; k < back_.size(); ++k) {
        if (back_[k].due <= now && (offered_ < 0 || back_[k].due < back_[offered_].due))
          offered_ = k;
      }
    }
    if (open || now < cycles_)
      last_ = now;
    if (now - moved_ > cycles_ && open) {
      this->check(false, "nothing moves");
      return false;
    }
    return now < last_ + 300;     // time for an answer too many
  }

  const Flit* offer(uint32_t i) const { return lanes_[i].out.empty() ? nullptr : &lanes_[i].out.front(); }
  bool rsp_ready(uint32_t i) const {
    return !(i < env_.stopped && now_ < cycles_ / 2) && !this->chance(env_.rsp_stall, 2, i);
  }
  bool bus_ready() const { return now_ % 1000 >= env_.memory_stops && !this->chance(env_.bus_stall, 3, 0); }
  const Back* back() const { return offered_ < 0 ? nullptr : &back_[offered_]; }

  void flit_taken(uint32_t i) {
    const Flit f = lanes_[i].out.front();
    lanes_[i].out.pop_front();
    log.push_back({now_, 0, i, f.line, f.index, 0});
    moved_ = now_;
    for (uint32_t b = 0, left = f.write ? 1 : BLOCKS; b < BLOCKS && left; ++b) {
      uint32_t mask = ((1u << SECTORS) - 1) << (b * SECTORS);
      if ((f.smask & mask) == 0 || (f.write && lanes_[i].written[f.index] & mask))
        continue;
      if (f.write)
        lanes_[i].written[f.index] = f.tail ? 0 : (lanes_[i].written[f.index] | mask);
      uint64_t block = uint64_t(f.line) * BLOCKS + b, addr = block * BYTES;
      lanes_[i].due.push_back({f.write, addr >= 0x40 && addr < 0x10000, block, f.data, f.write ? f.bytes : 0});
      --left;
    }
  }

  void bus(const Request& r, uint32_t tag) {
    moved_ = now_;
    log.push_back({now_, 1, 0, r.block, (uint64_t(r.io) << 1) | r.write, r.write ? digest(r.data, r.bytes) : 0});
    const uint32_t i = this->lane_of(r.block / BLOCKS);
    auto& due = lanes_[i].due;
    if (due.empty())
      return this->check(false, "a request on the bus that no slice sent");
    const auto& d = due.front();
    this->check(r.write == d.write && r.block == d.block, "a slice's requests in its order");
    this->check(r.io == d.io, "the I/O mark");
    if (r.write) {
      this->check(r.bytes == d.bytes, "the byte enables");
      this->check(digest(r.data, d.bytes) == digest(d.data, d.bytes), "the bytes of a write");
      auto& m = this->memory(r.block);
      for (uint32_t b = 0; b < BYTES; ++b) {
        if ((r.bytes >> b) & 1)
          m[b] = r.data[b];
      }
    } else {
      back_.push_back({tag, this->memory(r.block), now_ + 1 + env_.latency + mix(seed_ ^ (reads_++ << 20)) % (env_.latency + 1)});
    }
    due.pop_front();
  }

  void back_taken() {
    moved_ = now_;
    back_.erase(back_.begin() + offered_);
    offered_ = -1;
  }

  void answer(uint32_t i, const Answer& a) {
    moved_ = now_;
    ++answers;
    log.push_back({now_, 2, i, a.tag, (uint64_t(a.ack) << 8) | (a.ack ? 0 : a.smask), a.ack ? 0 : digest(a.data, ~uint64_t(0))});
    const uint32_t e = a.tag >> 2;
    if ((a.tag & 3) != 2 || e >= IOS || lanes_[i].open[e].smask == 0)
      return this->check(false, "an answer that the slice does not wait for");
    auto& o = lanes_[i].open[e];
    this->check(a.ack == o.write, "the kind of an answer");
    if (a.ack) {
      o.smask = 0;
      return;
    }
    for (uint32_t b = 0; b < BLOCKS; ++b) {
      uint32_t mask = o.smask & (((1u << SECTORS) - 1) << (b * SECTORS));
      if (mask == 0 || a.smask != mask)
        continue;
      this->check(a.data == this->memory(uint64_t(o.line) * BLOCKS + b), "the bytes of a read");
      o.smask &= ~mask;
      return;
    }
    this->check(false, "the sectors of an answer");
  }

  void finish() {
    this->check(back_.empty(), "reads whose answer nobody took");
    for (auto& l : lanes_)
      this->check(l.due.empty() && l.out.empty(), "requests that did not reach the bus");
    this->check(requests >= LANES && answers >= requests, "nothing was tested");
  }

  void check(bool ok, const char* what) {
    ++checks;
    if (!ok && ++errors <= 10)
      std::printf("ERROR %s %s at %lu: %s\n", model_, env_.name, (unsigned long)now_, what);
  }

  std::vector<Event> log;
  uint64_t checks = 0, requests = 0, answers = 0;
  uint32_t errors = 0;

private:
  struct Open { bool write = false; uint32_t smask = 0, line = 0; };
  struct Lane {
    std::mt19937_64     rng;
    std::array<Open, IOS> open{};
    std::array<uint32_t, IOS> written{};    // blocks of a write packet on their way
    std::deque<Flit>    out;
    std::deque<Request> due;                // on the bus, in this order
  };

  bool chance(uint32_t percent, uint32_t what, uint32_t who) const {
    return mix(seed_ ^ (now_ << 16) ^ (uint64_t(what) << 12) ^ who) % 100 < percent;
  }

  // Half of an entry's lines are I/O addresses, half ordinary ones (system memory).
  static constexpr uint32_t OWN = IO_LINES / (LANES * IOS);
  static_assert(OWN != 0, "too many slices for the I/O region");
  uint32_t lane_of(uint64_t line) const { return uint32_t(line % IO_LINES) / (OWN * IOS); }

  Block& memory(uint64_t block) {
    auto it = mem_.find(block);
    if (it == mem_.end()) {
      Block d;
      for (uint32_t b = 0; b < BYTES; ++b)
        d[b] = uint8_t(mix(block * BYTES + b));
      it = mem_.emplace(block, d).first;
    }
    return it->second;
  }

  // Byte enables of a block: all, any, or one access of 1 to 8 bytes at any offset.
  static uint64_t enables(std::mt19937_64& rng) {
    const uint64_t all = (BYTES == 64) ? ~uint64_t(0) : ((uint64_t(1) << (BYTES % 64)) - 1);
    switch (rng() % 4) {
    case 0:  return all;
    case 1:  return rng() & all;
    default: {
      uint32_t size = 1 + rng() % 8;
      return ((uint64_t(1) << size) - 1) << (rng() % (BYTES - size + 1));
    }
    }
  }

  void ask(uint32_t i, uint32_t e) {
    auto& l = lanes_[i];
    auto& o = l.open[e];
    o.write = l.rng() & 1;
    o.smask = 1 + l.rng() % 15;
    o.line  = (i * IOS + e) * OWN + l.rng() % OWN + ((l.rng() & 1) ? IO_LINES : 0);
    ++requests;
    bool head = true;
    for (uint32_t b = 0; b < BLOCKS; ++b) {
      if (((o.smask >> (b * SECTORS)) & ((1u << SECTORS) - 1)) == 0)
        continue;
      Flit f{head, !o.write || (o.smask >> ((b + 1) * SECTORS)) == 0, o.write, o.smask, o.line, e, {}, enables(l.rng)};
      for (auto& d : f.data)
        d = uint8_t(l.rng());
      l.out.push_back(f);
      head = false;
      if (!o.write)
        break;
    }
  }

  const char* model_;
  Env      env_;
  uint32_t cycles_;
  uint64_t seed_, now_ = 0, last_ = 0, moved_ = 0, reads_ = 0;
  std::vector<Lane> lanes_;
  std::vector<Back> back_;
  int      offered_ = -1;
  std::map<uint64_t, Block> mem_;
};

// SimX: the slices' ends as sim/simx/mp.cpp builds them, and the hub.
using namespace vortex;

class Taker;

struct Parts {
  Loop& loop;
  std::vector<LinkRx<l2_ports::MemRsp>::Ptr> rx;
  std::vector<LinkTx<l2_ports::MemReq>::Ptr> tx;
  Hub::Ptr hub;
  std::shared_ptr<Taker> taker;
  std::vector<uint32_t> seq = std::vector<uint32_t>(LANES);
  bool over = false;
};

// Ticks last: takes what the hub gives.
class Taker : public SimObject<Taker> {
public:
  SimChannel<MemReq> bus;
  std::vector<SimChannel<l2_ports::MemRsp>> answers;
  bool blocked = false;      // the bus holds a packet of ours, which makes it busy

  Taker(const SimContext& ctx, const char* name, Parts* p)
    : SimObject<Taker>(ctx, name), bus(this, 1), answers(LANES, SimChannel<l2_ports::MemRsp>(this, HubLane::rsp().credits[0])), p_(p) {}

protected:
  void on_tick() {
    auto& loop = p_->loop;
    for (uint32_t i = 0; i < LANES; ++i) {
      if (loop.offer(i) && p_->tx.at(i)->In.at(0).size() == 0)
        loop.flit_taken(i);
    }
    if (!blocked && !bus.empty()) {
      const auto& r = bus.peek();
      Request q{r.is_write(), r.flags.io, r.addr / BYTES, {}, r.byteen};
      loop.check(r.addr % BYTES == 0, "the address of a block");
      if (r.is_write())
        std::copy(r.data->begin(), r.data->end(), q.data.begin());
      loop.bus(q, r.tag);
      bus.pop();
    }
    if (loop.back() && !fresh_back_taken())
      loop.back_taken();
    for (uint32_t i = 0; i < LANES; ++i) {
      if (!loop.rsp_ready(i) || answers.at(i).empty())
        continue;
      const auto& r = answers.at(i).peek();
      loop.answer(i, {r.hdr.op == packet_ref::ACK, r.hdr.smask, r.hdr.tag, block_of(r.data)});
      answers.at(i).pop();
    }
  }

private:
  // The answer that memory offers is still with the hub's input.
  bool fresh_back_taken() const { return p_->hub->mem_rsp_in().size() != 0; }

  static Block block_of(const packet_ref::Line& line) {
    Block d;
    std::copy_n(line.begin(), BYTES, d.begin());
    return d;
  }

  Parts* p_;
  friend class SimObject<Taker>;
};

// Ticks first: offers what the slices and memory have.
class Giver : public SimObject<Giver> {
public:
  Giver(const SimContext& ctx, const char* name, Parts* p) : SimObject<Giver>(ctx, name), p_(p) {}

protected:
  void on_tick() {
    auto& loop = p_->loop;
    p_->over = !loop.drive(SimPlatform::instance().cycles());
    for (uint32_t i = 0; i < LANES; ++i) {
      const Flit* f = loop.offer(i);
      auto& in = p_->tx.at(i)->In.at(0);
      if (f == nullptr || in.size() != 0)
        continue;
      auto r = std::make_shared<l2_ports::MemReq>();
      r->hdr.op    = f->write ? packet_ref::WR : packet_ref::RD;
      r->hdr.addr  = f->line;
      r->hdr.smask = f->smask;
      r->hdr.tag   = (f->index << 2) | 2;
      r->head      = f->head;
      r->tail      = f->tail;
      std::copy(f->data.begin(), f->data.end(), r->data.begin());
      for (uint32_t b = 0; b < BYTES; ++b)
        r->bytes[b] = (f->bytes >> b) & 1;
      auto& seq = p_->seq.at(i);
      seq = f->head ? 0 : seq + 1;
      in.send(HubReqFlit{r, seq, f->tail ? seq + 1 : HubLane::BLOCKS}, 0);
    }
    auto& t = *p_->taker;
    if (loop.bus_ready() && t.blocked)
      t.bus.pop();
    else if (!loop.bus_ready() && !t.blocked)
      t.bus.send(MemReq(), 0);
    t.blocked = !loop.bus_ready();
    if (loop.back() && p_->hub->mem_rsp_in().size() == 0) {
      auto data = make_mem_block();
      std::copy(loop.back()->data.begin(), loop.back()->data.end(), data->begin());
      p_->hub->mem_rsp_in().send(MemRsp(loop.back()->tag, 0, 0, data), 0);
    }
  }

private:
  Parts* p_;
  friend class SimObject<Giver>;
};

inline void run_simx(Loop& loop) {
  auto& platform = SimPlatform::instance();
  platform.initialize();
  {
    Parts p{loop, {}, {}, {}, {}};
    auto giver = Giver::Create("giver", &p);
    for (uint32_t i = 0; i < LANES; ++i)
      p.rx.push_back(LinkRx<l2_ports::MemRsp>::Create(("rx" + std::to_string(i)).c_str(), HubLane::rsp()));
    for (uint32_t i = 0; i < LANES; ++i)
      p.tx.push_back(LinkTx<l2_ports::MemReq>::Create(("tx" + std::to_string(i)).c_str(), HubLane::req()));
    p.hub   = Hub::Create("hub", LANES);
    p.taker = Taker::Create("taker", &p);
    for (uint32_t i = 0; i < LANES; ++i) {
      p.tx.at(i)->WireOut.bind(&p.hub->req_end(i).WireIn);
      p.hub->req_end(i).CreditOut.bind(&p.tx.at(i)->CreditIn);
      p.hub->rsp_end(i).WireOut.bind(&p.rx.at(i)->WireIn);
      p.rx.at(i)->CreditOut.bind(&p.hub->rsp_end(i).CreditIn);
      p.rx.at(i)->Out.at(0).bind(&p.taker->answers.at(i), [](const HubRspFlit& f) { return *f.pkt; });
    }
    p.hub->mem_req_out().bind(&p.taker->bus);
    platform.reset();
    while (!p.over)
      platform.tick();
  }
  platform.finalize();
  loop.finish();
}

} // namespace twin
