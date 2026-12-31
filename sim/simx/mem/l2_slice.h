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

// One slice of the L2 behind the packet format, cycle by cycle. The blocks and
// their queues are those of hw/rtl/l2/VX_l2_slice.sv, so that both take the
// same requests in the same cycles. It holds the data.

#include "l2_decide.h"
#include "l2_reserve.h"

#include <VX_config.h>
#include <l2_ports.h>

#include <algorithm>
#include <deque>
#include <vector>

namespace vortex {

struct L2Config {
  uint32_t lanes        = VX_CFG_L2_SLICE_LANES;        // tag banks, each with its own queues and miss entries
  uint32_t groups       = VX_CFG_L2_SLICE_GROUPS;       // of lanes that share four data banks
  uint32_t sets         = VX_CFG_L2_SLICE_SETS;         // per lane
  uint32_t ways         = VX_CFG_L2_SLICE_WAYS;
  uint32_t entries      = VX_CFG_L2_SLICE_ENTRIES;      // misses per lane
  uint32_t records      = VX_CFG_L2_SLICE_RECORDS;      // waiting requests per lane
  uint32_t operands     = VX_CFG_L2_SLICE_OPERANDS;     // sectors of stores and atomics per lane
  uint32_t lane_queue   = VX_CFG_L2_SLICE_LANE_QUEUE;   // requests per input and lane
  uint32_t bank_queue   = VX_CFG_L2_SLICE_BANK_QUEUE;   // accesses per lane and data bank
  uint32_t fetches      = VX_CFG_L2_SLICE_FETCHES;      // per lane
  uint32_t lines        = VX_CFG_L2_SLICE_LINES;        // victims per lane on their way to memory
  uint32_t beats        = VX_CFG_L2_SLICE_BEATS;        // of fills per lane
  uint32_t writes       = VX_CFG_L2_SLICE_WRITES;       // memory has not acknowledged
  uint32_t slots        = VX_CFG_L2_SLICE_SLOTS;        // replies per output
  uint32_t forwards     = VX_CFG_L2_SLICE_FORWARDS;     // flits for other partitions
  uint32_t ios          = VX_CFG_L2_SLICE_IOS;
  uint32_t fences       = VX_CFG_L2_SLICE_FENCES;
  uint32_t blanks       = VX_CFG_L2_SLICE_BLANKS;       // pushes of a fill value
  uint32_t stations     = VX_CFG_L2_SLICE_STATIONS;     // reservations per lane
  uint32_t mem_bytes    = VX_CFG_L2_SLICE_MEM_BYTES;    // memory port
  uint32_t fetch_bytes  = VX_CFG_L2_SLICE_FETCH_BYTES;  // block that a miss reads
  uint32_t set_hash     = VX_CFG_HASH_L2_SET;           // docs/address_hashing.md
  // latency of a memory and cycles between its accesses, apart
  uint32_t tag_latency  = VX_CFG_L2_SLICE_TAG_LATENCY,  tag_interval  = VX_CFG_L2_SLICE_TAG_INTERVAL;
  uint32_t data_latency = VX_CFG_L2_SLICE_DATA_LATENCY, data_interval = VX_CFG_L2_SLICE_DATA_INTERVAL;
  uint32_t oper_latency = VX_CFG_L2_SLICE_OPER_LATENCY;
  uint32_t float_latency = VX_CFG_L2_SLICE_FLOAT_LATENCY; // of an atomic on floats, the next one on its sector starts a cycle later; an integer one takes a cycle

  // {set, lane} of a line in a GPU of so many slices
  uint32_t index_of(uint64_t line, uint32_t slices) const {
    return vx_hash_l2_set(line, packet_ref::clog2(lanes) + packet_ref::clog2(sets), set_hash, packet_ref::clog2(slices));
  }
};

class L2Slice {
public:
  using ReqHdr = packet_ref::ReqHdr;
  using Node   = packet_ref::Node;

  // Lowest bits of a memory request's tag, l2_mem_e in VX_l2_pkg.sv.
  enum Class : uint32_t { FETCH = 0, VICTIM = 1, IO = 2 };

  L2Slice(const L2Config& config, const packet_ref::Shape& shape, const Node& self);

  // The outputs of this cycle, then the clock edge.
  l2_ports::Out eval(const l2_ports::In& in);
  void tick();

  // Nothing is in it and nothing is owed to it: until the next input each cycle
  // does no more than skip(1).
  bool idle() const;
  void skip(uint64_t cycles);

  const l2_ports::Perf& perf() const { return perf_; }

private:
  static constexpr uint32_t SECTORS = packet_ref::SECTORS;
  static constexpr uint32_t SECTOR  = packet_ref::SECTOR_SIZE;
  static constexpr uint32_t SIDES   = l2_ports::SIDES;
  using Sector = std::array<uint8_t, packet_ref::SECTOR_SIZE>;

  enum Reply : uint32_t { NONE, ACK_ONLY, WITH_DATA };

  struct Op {
    L2Decide::Op look;
    ReqHdr   hdr;
    packet_ref::Push push;
    uint64_t trace = 0;
    Reply    reply = NONE;
    uint32_t out = 0;                   // side of the reply
    int      slot = -1;
    uint32_t held = 0;                  // sectors with an operand
    std::array<uint32_t, SECTORS> operand{};
    bool     sc_fail = false;
    int      fence = -1;
    uint32_t beat = 0;
    uint64_t due = 0;                   // cycle in D2
  };

  enum Kind : uint32_t { READ, WRITE, ATOMIC, REFILL };

  // One place of a data bank's queue: the read of a victim, then the access.
  struct Access {
    uint32_t row = 0;
    bool     evict = false, op = false;
    uint32_t line = 0;                  // victim's place
    Kind     kind = READ;
    int      operand = -1;
    int      slot = -1;
    uint32_t out = 0;
    uint32_t beat = 0;
    bool     sc_fail = false;
    packet_ref::Aux aux;
  };

  struct Operand { Sector data{}; uint32_t bytes = 0; };
  struct Beat    { bool valid = false, waits = false; uint32_t ent = 0, smask = 0, left = 0; l2_ports::Line data{}; };
  struct Line    { uint64_t addr = 0; uint32_t smask = 0, left = 0; l2_ports::Line data{}; };
  struct Fetch   { uint64_t addr; uint32_t smask, ent; };

  // Places taken or booked, as a register shows them to those who book.
  struct Books {
    int queue[SIDES] = {};
    int bank[SECTORS] = {};
    int ents = 0, recs[2] = {}, lines = 0, fetches = 0, looks = 0;

    bool none() const {
      auto zero = [](int n) { return n == 0; };
      return std::all_of(std::begin(queue), std::end(queue), zero) && std::all_of(std::begin(bank), std::end(bank), zero)
          && ents == 0 && recs[0] == 0 && recs[1] == 0 && lines == 0 && fetches == 0 && looks == 0;
    }
  };

  struct Lane {
    explicit Lane(const L2Config& c);
    std::deque<Op> queue[SIDES];
    int      busy[SIDES] = {-1, -1};    // ways that a miss holds in the set of a queue's head, seen a cycle ago
    std::deque<Op> pipe;
    struct { bool look = false, waits = false; uint32_t ent = 0; Op op; } parked;    // a cycle after D2
    L2Decide decide;
    std::vector<Op> records;
    std::vector<std::deque<uint32_t>> waiting;     // records of each entry
    L2Free   free_records[2];
    int      again = -1;                // entry whose first request may go
    int      record_read = -1, record_next = -1;     // in this cycle and the next
    bool     record_turn = false;
    uint32_t again_turn = 0, side_turn = 0;
    std::vector<Operand> operands;
    L2Free   free_operands[2];
    int      operand_read = -1, operand_next = -1;
    uint32_t operand_ports = 0;         // banks in use in this cycle
    bool     operand_turn = false;
    std::vector<Beat> beats;
    uint32_t beat_in = 0, beat_out = 0;
    std::vector<Line> lines;
    uint32_t line_in = 0, line_out = 0; // counts
    bool     line_new = false;          // the last one came a cycle ago, its address comes now
    std::deque<Fetch> fetches;
    vortex::L2Reserve reserve;
    std::deque<Access> bank[SECTORS];
    uint32_t bank_turn = 0;
    int      held[SIDES] = {-1, -1};    // reply slots
    uint32_t tags_new = 0;              // tags that wait for their write
    bool     tag_new = false, tag_used = false, tag_gap = false;
    uint32_t walk = 0;
    bool     filled = false;            // a way may hold a line: a flush has to walk
    Books    now, next, back;           // back: booked in vain
    bool idle() const;
  };

  struct Bank {
    std::vector<Sector> data;
    uint32_t booked = 0;                // bit k: in use by what is issued k cycles from now
    bool     past = false;
  };

  struct Flying { uint32_t bank, row; uint64_t since; bool is_float; };   // atomics whose result is not in the bank yet

  struct Slot {
    bool     used = false, armed = false;
    uint64_t from = 0;                  // free again from this cycle on
    uint32_t left = 0;                  // sectors that are missing
    l2_ports::RspFlit flit;
  };

  struct Io {
    bool     valid = false, full = false, done = false;
    ReqHdr   hdr;
    uint64_t trace = 0;
    uint32_t to_send = 0, to_come = 0;
    l2_ports::Line data{};
    packet_ref::ByteMask mask;
    bool busy() const { return valid && !done; }
  };

  struct Fence {
    bool     valid = false, answer = false;
    ReqHdr   hdr;
    uint64_t trace = 0;
    uint32_t lanes = 0, ios = 0;
    uint32_t left = 0;                  // lanes that it left in this cycle
    bool passed() const { return lanes == 0 && ios == 0; }
  };

  // A push whose receivers fill their bytes with a constant: it needs no line.
  struct Blank {
    bool     valid = false;
    ReqHdr   hdr;
    packet_ref::Push push;
    uint64_t trace = 0;
  };

  // A packet between its flits.
  struct Packet {
    uint32_t count = 0, need = 0, held = 0;
    packet_ref::ByteMask mask;
    std::array<uint32_t, SECTORS> operand{};
    int      io = -1, fence = -1;
  };

  struct Input : Packet {
    std::deque<l2_ports::ReqFlit> flits;
    bool room = true;
  };

  enum Source : uint32_t { NOTHING, FROM_SLOT, FROM_IO, FROM_FENCE, FROM_BLANK };
  enum FlushState : uint32_t { IDLE, DRAIN, WALKING, FLUSHED };

  enum EventKind : uint32_t { SLOT_SECTOR, LINE_SECTOR, BEAT_SECTOR };
  struct Event { EventKind kind; uint32_t a, b, sector; };

  void replies();
  bool lrsp_first() const;
  void memory();
  void responses();
  void events();
  void banks();
  void admit(uint32_t l);
  bool admit_fill(Lane& lane);
  bool admit_again(Lane& lane);
  bool admit_walk(Lane& lane, bool ready);
  bool admit_look(Lane& lane, bool ready);
  void enter(Lane& lane, Op op);
  void decide(uint32_t l);
  void park(uint32_t l);
  void order(Lane& lane, Op& op);
  void arm(const Op& op, uint32_t left);
  void inputs();
  bool input(uint32_t i);
  bool forward(uint32_t i);
  bool to_lane(uint32_t i);
  bool to_io(uint32_t i);
  bool to_blank(uint32_t i, const packet_ref::Push& push);
  packet_ref::Push push_of(const l2_ports::ReqFlit& f) const;
  bool fence(uint32_t i);
  int  store_operand(Lane& lane, const l2_ports::ReqFlit& f, uint32_t bytes);
  void enqueue(uint32_t i, Lane& lane, Op op);
  void flush();
  void slots();

  bool bank_free(const Bank& b, uint32_t in) const;
  const Flying* flying(uint32_t bank, uint32_t row) const;
  bool may_start(uint32_t l, uint32_t s) const;
  void start(uint32_t l, uint32_t s);
  Sector atomic(const Access& a, const Operand& o, Sector& data) const;
  void later(uint32_t cycles, const Event& e) { wheel_[(cycle_ + cycles) % wheel_.size()].push_back(e); }
  uint32_t side_of(const Node& n) const { return n.part == self_.part ? l2_ports::XBAR : l2_ports::LINK; }
  uint32_t index_of(uint64_t addr) const { return config_.index_of(addr, shape_.parts * shape_.part_slices); }
  uint32_t lane_of(uint64_t addr) const { return index_of(addr) & (config_.lanes - 1); }
  uint32_t set_of(uint64_t addr) const { return index_of(addr) >> packet_ref::clog2(config_.lanes); }
  uint32_t block(uint32_t smask) const;
  uint32_t block_mask(uint32_t b) const;
  void count(const ReqHdr& h);

  L2Config config_;
  packet_ref::Shape shape_;
  Node     self_;
  packet_ref::Home home_;
  uint64_t cycle_ = 0;
  l2_ports::In   in_;
  l2_ports::Perf perf_;

  Input    inputs_[SIDES];
  uint32_t input_turn_ = 0;
  std::vector<Lane> lanes_;
  std::vector<Bank> banks_;
  uint32_t turn_ = 0;                  // rotates the lanes before the banks
  std::vector<Flying> flying_;
  std::vector<std::vector<Event>> wheel_;

  std::vector<Slot> slots_[SIDES];
  uint32_t slot_turn_[SIDES] = {}, reply_turn_[SIDES] = {};
  struct Pick { Source from = NOTHING; uint32_t index = 0; } pick_[SIDES];
  bool     rsp_valid_[SIDES] = {}, lrsp_turn_ = false;
  l2_ports::RspFlit rsp_[SIDES];
  l2_ports::Commit commit_[l2_ports::MAX_LANES];

  std::deque<l2_ports::ReqFlit> forwards_;
  bool     forward_room_ = true, forwarded_ = false;
  int      forward_lock_ = -1;

  std::vector<Io> ios_;
  bool     io_open_ = false;            // the next one was free when this cycle began
  uint32_t io_busy_ = 0;                // as this cycle began
  uint32_t io_in_ = 0, io_out_ = 0;
  std::vector<Blank> blanks_;
  bool     blank_open_ = false;         // as io_open_
  uint32_t blank_in_ = 0;
  std::vector<Fence> fences_;
  int      fence_open_ = -1;
  FlushState flush_ = IDLE, flush_next_ = IDLE;
  uint32_t flush_owner_ = 0;

  struct MemPick { bool valid = false, head = false; Class what = FETCH; uint32_t lane = 0, rest = 0; Fetch fetch{}; uint32_t io = 0; } mem_pick_;
  bool     mem_valid_ = false, victim_turn_ = false;
  uint32_t mem_turn_ = 0;
  l2_ports::MemReq mem_req_;
  std::deque<l2_ports::MemRsp> mem_rsps_;
  bool     mem_rsp_room_ = true;
  uint32_t unacked_ = 0;               // victims
};

} // namespace vortex
