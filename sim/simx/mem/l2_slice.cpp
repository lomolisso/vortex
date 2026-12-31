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

#include "l2_slice.h"

#include <util.h>
#include <algorithm>

using namespace vortex;
using namespace l2_ports;

L2Slice::Lane::Lane(const L2Config& c)
  : decide(c.sets, c.ways, c.entries, c.fetch_bytes)
  , records(c.records)
  , waiting(c.entries)
  , free_records{L2Free(c.records / 2), L2Free(c.records / 2)}
  , operands(c.operands)
  , free_operands{L2Free(c.operands / 2), L2Free(c.operands / 2)}
  , beats(c.beats)
  , lines(c.lines)
  , reserve(c.stations)
{}

L2Slice::L2Slice(const L2Config& config, const Shape& shape, const Node& self)
  : config_(config)
  , shape_(shape)
  , self_(self)
  , home_{self.part, self.index}
  , perf_(shape.parts)
  , lanes_(config.lanes, Lane(config))
  , banks_(config.groups * SECTORS)
  , wheel_(32)
  , ios_(config.ios)
  , blanks_(config.blanks)
  , fences_(config.fences) {
  __assert(config.lanes % config.groups == 0 && config.lanes <= MAX_LANES, "L2 slice: " << config.lanes << " lanes in " << config.groups << " groups");
  __assert(config.records >= config.entries, "L2 slice: a miss needs a record");
  __assert(config.set_hash <= 2, "L2 slice: unknown set function " << config.set_hash);
  __assert(config.oper_latency + config.data_latency + 1 < wheel_.size(), "L2 slice: the memories are slower than the wheel is long");
  for (auto& b : banks_)
    b.data.resize(config.lanes / config.groups * config.sets * config.ways);
  for (auto& s : slots_)
    s.resize(config.slots);
}

uint32_t L2Slice::block(uint32_t smask) const { return kth_sector(smask, 0) / (config_.mem_bytes / SECTOR); }

uint32_t L2Slice::block_mask(uint32_t b) const {
  uint32_t per = config_.mem_bytes / SECTOR;
  return ((1u << per) - 1) << (b * per);
}

///////////////////////////////////////////////////////////////////////////////

Out L2Slice::eval(const In& in) {
  in_ = in;
  Out out;
  for (uint32_t i = 0; i < SIDES; ++i) {
    out.req_ready[i] = inputs_[i].room;
    out.rsp_valid[i] = rsp_valid_[i];
    out.rsp[i]       = rsp_[i];
  }
  out.lrsp_ready = (!rsp_valid_[XBAR] || in.rsp_ready[XBAR]) && this->lrsp_first();
  out.fwd_valid  = !forwards_.empty();
  if (out.fwd_valid)
    out.fwd = forwards_.front();
  out.mem_req_valid = mem_valid_;
  out.mem_req       = mem_req_;
  out.mem_rsp_ready = mem_rsp_room_;
  std::copy(std::begin(commit_), std::end(commit_), std::begin(out.commit));
  return out;
}

// From the outputs back to the inputs, so that what a stage hands on is seen
// one cycle later. Rooms are counted in `Books`, which change at the end.
void L2Slice::tick() {
  ++perf_.cycles;
  for (auto& c : commit_)
    c = Commit();
  for (auto& l : lanes_) {
    l.next = l.now;
    l.operand_next = l.record_next = -1;
  }
  forwarded_  = false;
  io_open_    = !ios_[io_in_].valid;
  blank_open_ = !blanks_[blank_in_].valid;
  io_busy_    = 0;
  for (uint32_t k = 0; k < ios_.size(); ++k)
    io_busy_ |= uint32_t(ios_[k].busy()) << k;
  fence_open_ = -1;
  for (uint32_t n = fences_.size(); n-- > 0;) {
    if (!fences_[n].valid)
      fence_open_ = n;
  }
  this->flush();
  if (!forwards_.empty() && in_.fwd_ready) {
    forwards_.pop_front();
    ++perf_.fwd_flits;
  }

  this->replies();
  this->memory();
  this->banks();
  for (uint32_t l = 0; l < lanes_.size(); ++l)
    this->admit(l);
  for (uint32_t l = 0; l < lanes_.size(); ++l)
    this->decide(l);
  this->slots();
  this->responses();
  this->inputs();
  this->events();

  for (auto& l : lanes_) {
    l.now = l.next;
    l.operand_read = l.operand_next;
    l.record_read = l.record_next;
    l.decide.tick();
    for (uint32_t b = 0; b < 2; ++b) {
      l.free_records[b].tick();
      l.free_operands[b].tick();
    }
  }
  for (auto& e : fences_) {
    e.lanes &= ~e.left;
    e.ios   &= io_busy_;
    e.left   = 0;
  }
  flush_ = flush_next_;
  for (uint32_t i = 0; i < SIDES; ++i) {
    auto& p = inputs_[i];
    if (in_.req_valid[i] && p.room)
      p.flits.push_back(in_.req[i]);
    p.room = (p.flits.size() < 2);
  }
  if (in_.mem_rsp_valid && mem_rsp_room_)
    mem_rsps_.push_back(in_.mem_rsp);
  mem_rsp_room_ = (mem_rsps_.size() < 2);
  forward_room_ = (forwards_.size() < config_.forwards);
  ++cycle_;
}

bool L2Slice::Lane::idle() const {
  auto held_all = [](const int (&at)[SIDES]) { return std::all_of(std::begin(at), std::end(at), [](int n) { return n >= 0; }); };
  return now.none() && back.none() && pipe.empty() && !parked.look && !parked.waits
      && busy[XBAR] < 0 && busy[LINK] < 0 && held_all(held)
      && again < 0 && record_read < 0 && operand_read < 0
      && tags_new == 0 && !tag_new && !tag_used && !tag_gap && !line_new
      && std::none_of(beats.begin(), beats.end(), [](const Beat& b) { return b.valid || b.waits; })
      && decide.idle() && free_records[0].still() && free_records[1].still()
      && free_operands[0].still() && free_operands[1].still();
}

bool L2Slice::idle() const {
  for (auto& p : inputs_) {
    if (!p.flits.empty() || p.count != 0 || !p.room)
      return false;
  }
  for (uint32_t o = 0; o < SIDES; ++o) {
    if (rsp_valid_[o] || pick_[o].from != NOTHING || std::any_of(slots_[o].begin(), slots_[o].end(), [](const Slot& s) { return s.used && s.armed; }))
      return false;
  }
  auto valid = [](const auto& e) { return e.valid; };
  return forwards_.empty() && forward_room_ && forward_lock_ < 0
      && !mem_valid_ && !mem_pick_.valid && mem_rsps_.empty() && mem_rsp_room_ && unacked_ == 0
      && flush_ == IDLE && flush_next_ == IDLE && flying_.empty()
      && std::none_of(std::begin(commit_), std::end(commit_), valid)
      && std::none_of(ios_.begin(), ios_.end(), valid) && std::none_of(fences_.begin(), fences_.end(), valid)
      && std::none_of(blanks_.begin(), blanks_.end(), valid)
      && std::all_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.idle(); })
      && std::all_of(banks_.begin(), banks_.end(), [](const Bank& b) { return b.booked == 0 && !b.past; })
      && std::all_of(wheel_.begin(), wheel_.end(), [](const std::vector<Event>& e) { return e.empty(); });
}

void L2Slice::skip(uint64_t cycles) {
  assert(this->idle());
  perf_.cycles += cycles;
  cycle_       += cycles;
  input_turn_   = (input_turn_ + cycles) % SIDES;
  turn_         = (turn_ + cycles) % lanes_.size();
  for (auto& t : slot_turn_)
    t = (t + cycles) % lanes_.size();
}

///////////////////////////////////////////////////////////////////////////////
// Inputs: every flit goes to the partition link, to the I/O entries, to those of
// pushes without data, or to a lane, where its data wait as operands and the
// packet enters the queue with its last flit.

void L2Slice::inputs() {
  for (auto& l : lanes_) {
    l.operand_ports = 0;
    if (l.operand_read >= 0) {
      uint32_t bank = l.operand_read & 1;
      l.operand_ports = 1u << bank;
      l.free_operands[bank].give(l.operand_read >> 1);
      ++perf_.operands[2 * (&l - lanes_.data()) + bank].reads;
    }
  }
  for (uint32_t k = 0; k < SIDES; ++k) {
    uint32_t i = (k + input_turn_) % SIDES;
    auto& p = inputs_[i];
    if (p.flits.empty() || !this->input(i))
      continue;
    if (p.flits.front().tail)
      static_cast<Packet&>(p) = Packet();
    else
      ++p.count;
    p.flits.pop_front();
  }
  input_turn_ = (input_turn_ + 1) % SIDES;
}

bool L2Slice::input(uint32_t i) {
  const auto& f = inputs_[i].flits.front();
  const auto& h = f.hdr;
  if (route(self_, h.home, false).leave)
    return this->forward(i);
  if (h.op == packet_ref::RD_PUSH) {
    auto push = this->push_of(f);
    if (push.ux.fill)
      return this->to_blank(i, push);
  }
  if (h.op == packet_ref::FENCE || h.op == packet_ref::INV || h.op == packet_ref::FLUSH)
    return this->fence(i);
  if (h.smask && l2_ref::is_io(h.addr, h.smask))
    return this->to_io(i);
  return this->to_lane(i);
}

bool L2Slice::forward(uint32_t i) {
  if (forwarded_ || !forward_room_ || (forward_lock_ >= 0 && forward_lock_ != int(i)))
    return false;
  auto f = inputs_[i].flits.front();
  f.hdr.dst = route(self_, f.hdr.home, false).dst;
  forwards_.push_back(f);
  forward_lock_ = f.tail ? -1 : int(i);
  forwarded_ = true;
  return true;
}

packet_ref::Push L2Slice::push_of(const ReqFlit& f) const {
  Bits bits((width<Push>(shape_) + 31) / 32);
  std::memcpy(bits.data(), f.data.data(), bits.size() * 4);
  return unpack<Push>(shape_, bits);
}

int L2Slice::store_operand(Lane& lane, const ReqFlit& f, uint32_t bytes) {
  for (uint32_t k = 0; k < 2; ++k) {
    uint32_t bank = (k + lane.operand_turn) % 2;
    if (((lane.operand_ports >> bank) & 1) || !lane.free_operands[bank].valid())
      continue;
    lane.operand_ports |= 1u << bank;
    lane.operand_turn = !bank;
    int at = 2 * lane.free_operands[bank].take() + bank;
    lane.operands[at].data  = f.data;
    lane.operands[at].bytes = bytes;
    ++perf_.operands[2 * (&lane - lanes_.data()) + bank].writes;
    return at;
  }
  return -1;
}

void L2Slice::enqueue(uint32_t i, Lane& lane, Op op) {
  const auto& h = op.hdr;
  op.look.addr   = h.addr;
  op.look.home   = h.home;
  op.look.set    = set_of(h.addr);
  op.look.smask  = h.smask;
  op.look.nokeep = !alloc_keep(self_, h.home, h.hint, false);
  bool atomic = (h.op == packet_ref::AT || h.op == packet_ref::AT_RET);
  op.look.store = (h.op == packet_ref::WR) || (atomic && h.aux.aop != l2_ref::OP_LR);
  if (op.fence < 0) {
    bool data = !has_payload(h.op) || h.op == packet_ref::AT_RET;
    op.reply = data ? WITH_DATA : h.ackw ? ACK_ONLY : NONE;
    op.out   = this->side_of(h.op == packet_ref::RD_PUSH ? op.push.group : h.ret);
  }
  if (op.fence >= 0 || h.smask == 0)
    op.look.kind = L2Decide::MARK;
  lane.queue[i].push_back(op);
  ++lane.next.queue[i];
}

void L2Slice::count(const ReqHdr& h) {
  uint32_t part = h.rqst.part, bytes = sectors_of(h.smask) * SECTOR;
  bool atomic = (h.op == packet_ref::AT || h.op == packet_ref::AT_RET);
  bool write = (h.op == packet_ref::WR);
  ++(atomic ? perf_.atomics : write ? perf_.writes : perf_.reads)[part];
  (atomic ? perf_.atomic_bytes : write ? perf_.write_bytes : perf_.read_bytes)[part] += bytes;
}

bool L2Slice::to_lane(uint32_t i) {
  auto& p = inputs_[i];
  const auto& f = p.flits.front();
  const auto& h = f.hdr;
  Lane& lane = lanes_[lane_of(h.addr)];
  bool payload   = has_payload(h.op) && h.smask;
  bool mask_flit = payload && has_mask_flit(h.op, h.bytes);
  if (mask_flit && p.count == 0) {
    for (uint32_t b = 0; b < LINE_SIZE; ++b)
      p.mask[b] = (f.data[b / 8] >> (b % 8)) & 1;
    return true;
  }
  if (f.tail && lane.now.queue[i] >= int(config_.lane_queue))
    return false;

  bool atomic = (h.op == packet_ref::AT || h.op == packet_ref::AT_RET);
  Op op;
  if (payload) {
    uint32_t s = kth_sector(h.smask, p.count - mask_flit);
    ByteMask mask = mask_flit ? p.mask : byte_mask(h.smask, h.bytes, h.aux.first, h.aux.last);
    uint32_t bytes = 0;
    for (uint32_t b = 0; b < SECTOR; ++b)
      bytes |= uint32_t(mask[s * SECTOR + b]) << b;
    if (!(atomic && h.aux.aop == l2_ref::OP_LR)) {
      int at = this->store_operand(lane, f, bytes);
      if (at < 0)
        return false;
      p.operand[s] = at;
      p.held |= 1u << s;
    }
    if (atomic || bytes != 0xffffffff)
      p.need |= 1u << s;
  } else if (h.op == packet_ref::RD_PUSH) {
    int at = this->store_operand(lane, f, 0);
    if (at < 0)
      return false;
    uint32_t s = kth_sector(h.smask, 0);
    p.operand[s] = at;
    p.held = 1u << s;
    op.push = this->push_of(f);
  }
  if (!f.tail)
    return true;

  op.hdr       = h;
  op.trace     = f.trace;
  op.look.need = payload ? p.need : h.smask;
  op.operand   = p.operand;
  op.held      = p.held;
  this->count(h);
  this->enqueue(i, lane, op);
  return true;
}

///////////////////////////////////////////////////////////////////////////////
// I/O: straight to memory, in order, never cached.

bool L2Slice::to_io(uint32_t i) {
  auto& p = inputs_[i];
  const auto& f = p.flits.front();
  const auto& h = f.hdr;
  __assert(h.op == packet_ref::RD || h.op == packet_ref::WR,
           "I/O takes reads and writes only, not operation " << uint32_t(h.op) << " to line 0x" << std::hex << h.addr << std::dec);
  if (p.io < 0) {
    if (!io_open_)
      return false;
    io_open_ = false;
    p.io = io_in_;
    io_in_ = (io_in_ + 1) % ios_.size();
    auto& e = ios_[p.io];
    e = Io();
    e.valid   = true;
    e.hdr     = h;
    e.trace   = f.trace;
    e.to_come = h.smask;
    e.mask    = byte_mask(h.smask, h.bytes, h.aux.first, h.aux.last);
    this->count(h);
  }
  auto& e = ios_[p.io];
  if (h.op == packet_ref::WR) {
    bool mask_flit = has_mask_flit(h.op, h.bytes);
    if (mask_flit && p.count == 0) {
      for (uint32_t b = 0; b < LINE_SIZE; ++b)
        e.mask[b] = (f.data[b / 8] >> (b % 8)) & 1;
    } else {
      uint32_t s = kth_sector(h.smask, p.count - mask_flit);
      std::copy(f.data.begin(), f.data.end(), &e.data[s * SECTOR]);
    }
  }
  e.full = f.tail;
  return true;
}

///////////////////////////////////////////////////////////////////////////////
// The receivers of these pushes take no data, so neither tags nor memory are
// asked, and no counter counts them. They keep no order with other requests.

bool L2Slice::to_blank(uint32_t i, const packet_ref::Push& push) {
  if (!blank_open_)
    return false;
  blank_open_ = false;
  const auto& f = inputs_[i].flits.front();
  assert(f.tail);
  auto& e = blanks_[blank_in_];
  e.valid = true;
  e.hdr   = f.hdr;
  e.push  = push;
  e.trace = f.trace;
  blank_in_ = (blank_in_ + 1) % blanks_.size();
  return true;
}

///////////////////////////////////////////////////////////////////////////////
// Fences. A marker goes through every lane behind what this input brought
// before. One that also reads, and a flush, keep their input until it has
// passed; INV finds nothing to do, because no line has a copy here.

bool L2Slice::fence(uint32_t i) {
  auto& p = inputs_[i];
  const auto& f = p.flits.front();
  bool flush = (f.hdr.op == packet_ref::FLUSH);
  bool waits = flush || f.hdr.smask;
  if (p.fence < 0) {
    if (fence_open_ < 0)
      return false;
    for (auto& l : lanes_) {
      if (l.now.queue[i] >= int(config_.lane_queue))
        return false;
    }
    uint32_t n = fence_open_;
    fence_open_ = -1;
    auto& e = fences_[n];
    e = Fence();
    e.valid  = true;
    e.answer = !waits;
    e.hdr    = f.hdr;
    e.trace  = f.trace;
    e.lanes  = (1u << lanes_.size()) - 1;
    e.ios    = io_busy_;
    for (auto& l : lanes_) {
      Op op;
      op.fence = n;
      op.hdr.op = packet_ref::FENCE;
      this->enqueue(i, l, op);
    }
    if (waits)
      p.fence = n;
    return !waits;
  }

  auto& e = fences_[p.fence];
  if (!e.passed())
    return false;
  if (flush && !(flush_ == FLUSHED && flush_owner_ == i)) {
    if (flush_ == IDLE && flush_next_ == IDLE) {
      flush_next_ = DRAIN;
      flush_owner_ = i;
      for (auto& l : lanes_)
        l.walk = 0;
    }
    return false;
  }
  if (f.hdr.smask == 0) {
    e.answer = true;
  } else {
    Lane& lane = lanes_[lane_of(f.hdr.addr)];
    if (lane.now.queue[i] >= int(config_.lane_queue))
      return false;
    Op op;
    op.hdr       = f.hdr;
    op.trace     = f.trace;
    op.look.need = f.hdr.smask;
    this->count(f.hdr);
    this->enqueue(i, lane, op);
    e.valid = false;
  }
  if (flush)
    flush_next_ = IDLE;
  return true;
}

// A look counts as an entry until it is known to need none, and a walk as a
// line, so these counts cover the pipe too.
void L2Slice::flush() {
  uint32_t all = config_.sets * config_.ways;
  bool drained = std::all_of(lanes_.begin(), lanes_.end(), [&](const Lane& l) { return l.now.ents == 0; });
  bool walked  = std::all_of(lanes_.begin(), lanes_.end(), [&](const Lane& l) { return l.walk == all && l.now.lines == 0; });
  flush_next_ = (flush_ == DRAIN && drained) ? WALKING : (flush_ == WALKING && walked && unacked_ == 0) ? FLUSHED : flush_;
  if (flush_next_ == WALKING) {
    for (auto& lane : lanes_)
      lane.reserve.clear();
  }
}

///////////////////////////////////////////////////////////////////////////////
// Admission: one operation per lane and cycle, only when there is room for all
// it may need.

void L2Slice::enter(Lane& lane, Op op) {
  op.due = cycle_ + config_.tag_latency + 2;
  lane.pipe.push_back(op);
}

bool L2Slice::admit_fill(Lane& lane) {
  auto& b = lane.beats[lane.beat_out];
  if (!b.waits)
    return false;
  for (uint32_t s = 0; s < SECTORS; ++s) {
    if (((b.smask >> s) & 1) && lane.now.bank[s] >= int(config_.bank_queue))
      return false;
  }
  Op op;
  op.look.kind  = L2Decide::FILL;
  op.look.ent   = b.ent;
  op.look.smask = b.smask;
  op.beat = lane.beat_out;
  for (uint32_t s = 0; s < SECTORS; ++s)
    lane.next.bank[s] += (b.smask >> s) & 1;
  b.waits = false;
  lane.beat_out = (lane.beat_out + 1) % lane.beats.size();
  this->enter(lane, op);
  return true;
}

bool L2Slice::admit_again(Lane& lane) {
  if (lane.again < 0)
    return false;
  uint32_t record = lane.waiting[lane.again].front();
  Op op = lane.records[record];
  if (op.reply == WITH_DATA && lane.held[op.out] < 0)
    return false;
  for (uint32_t s = 0; s < SECTORS; ++s) {
    if (((op.look.smask >> s) & 1) && lane.now.bank[s] >= int(config_.bank_queue))
      return false;
  }
  for (uint32_t s = 0; s < SECTORS; ++s)
    lane.next.bank[s] += (op.look.smask >> s) & 1;
  lane.waiting[lane.again].pop_front();
  lane.record_next = record;
  op.look.kind = L2Decide::AGAIN;
  op.look.ent  = lane.again;
  if (op.reply == WITH_DATA) {
    op.slot = lane.held[op.out];
    lane.held[op.out] = -1;
  }
  this->enter(lane, op);
  return true;
}

bool L2Slice::admit_walk(Lane& lane, bool ready) {
  if (flush_ != WALKING || lane.walk == config_.sets * config_.ways || !ready || lane.now.lines >= int(config_.lines))
    return false;
  for (uint32_t s = 0; s < SECTORS; ++s) {
    if (lane.now.bank[s] >= int(config_.bank_queue))
      return false;
  }
  Op op;
  op.look.kind = L2Decide::WALK;
  op.look.set  = lane.walk / config_.ways;
  op.look.way  = lane.walk % config_.ways;
  ++lane.walk;
  ++lane.next.lines;
  for (auto& n : lane.next.bank)
    ++n;
  this->enter(lane, op);
  return true;
}

bool L2Slice::admit_look(Lane& lane, bool ready) {
  const auto& now = lane.now;
  bool stop = (flush_ == DRAIN || flush_ == WALKING);
  bool lack[WAITS] = {
    now.ents >= int(config_.entries),
    now.recs[0] >= int(config_.records / 2) || now.recs[1] >= int(config_.records / 2),
    now.lines >= int(config_.lines),
    false
  };
  bool room = now.fetches < int(config_.fetches);
  for (int n : now.bank)
    room = room && n < int(config_.bank_queue);

  int  taken = -1;
  bool asked = false;
  for (uint32_t k = 0; k < SIDES && taken < 0; ++k) {
    uint32_t i = (k + lane.side_turn) % SIDES;
    if (lane.queue[i].empty())
      continue;
    const Op& op = lane.queue[i].front();
    bool slot = (op.reply == NONE) || lane.held[op.out] >= 0;
    if (op.look.kind == L2Decide::MARK) {
      if (slot)
        taken = i;
      continue;
    }
    if (stop)
      continue;
    asked = true;
    // Until the set of a new head was looked up, all entries may be in it.
    bool no_way = (lane.busy[i] >= 0 ? lane.busy[i] + now.looks : now.ents) >= int(config_.ways);
    lack[NO_WAY] = lack[NO_WAY] || no_way;
    if (ready && slot && room && !lack[NO_ENTRY] && !lack[NO_RECORD] && !lack[NO_LINE] && !no_way)
      taken = i;
  }
  if (asked) {
    for (uint32_t w = 0; w < WAITS; ++w)
      perf_.wait[w] += lack[w];
  }
  if (taken < 0)
    return false;

  Op op = lane.queue[taken].front();
  lane.queue[taken].pop_front();
  --lane.next.queue[taken];
  lane.side_turn = (taken + 1) % SIDES;
  if (op.reply != NONE) {
    op.slot = lane.held[op.out];
    lane.held[op.out] = -1;
  }
  if (op.look.kind == L2Decide::LOOK) {
    ++lane.next.ents;
    ++lane.next.recs[0];
    ++lane.next.recs[1];
    ++lane.next.lines;
    ++lane.next.fetches;
    ++lane.next.looks;
    for (auto& n : lane.next.bank)
      ++n;
  }
  this->enter(lane, op);
  return true;
}

void L2Slice::admit(uint32_t l) {
  Lane& lane = lanes_[l];

  // The memory of the tags: a new one is written in a cycle without a read,
  // and no look enters while one waits.
  bool apart = (config_.tag_interval == 1);
  bool write = lane.tags_new && !lane.tag_used && (apart || !lane.tag_gap);
  perf_.tags[l].reads  += lane.tag_used;
  perf_.tags[l].writes += write;
  lane.tags_new -= write;
  bool ready = !lane.tag_new && lane.tags_new == 0 && (apart || !(lane.tag_used || write));
  lane.tags_new += lane.tag_new;
  lane.tag_gap = lane.tag_used || write;
  lane.tag_new = false;

  int busy[SIDES][2];
  for (uint32_t i = 0; i < SIDES; ++i) {
    for (uint32_t k = 0; k < 2; ++k)
      busy[i][k] = k < lane.queue[i].size() ? int(lane.decide.busy(lane.queue[i][k].look.set)) : -1;
  }
  size_t length[SIDES] = {lane.queue[0].size(), lane.queue[1].size()};
  int again = lane.again;
  size_t before = lane.pipe.size();
  if (!this->admit_fill(lane) && !this->admit_again(lane) && !this->admit_walk(lane, ready))
    this->admit_look(lane, ready);
  bool entered = lane.pipe.size() > before;
  for (uint32_t i = 0; i < SIDES; ++i)
    lane.busy[i] = busy[i][length[i] - lane.queue[i].size()];
  auto kind = entered ? lane.pipe.back().look.kind : L2Decide::MARK;
  lane.tag_used = (kind == L2Decide::LOOK || kind == L2Decide::WALK);

  // The entry whose first waiting request goes next. One that has just sent a
  // request shows its next one a cycle later.
  bool sent = (kind == L2Decide::AGAIN);
  if (lane.again < 0 || sent) {
    lane.again = -1;
    for (uint32_t k = 0; k < config_.entries && lane.again < 0; ++k) {
      uint32_t e = (k + lane.again_turn) % config_.entries;
      if (lane.waiting[e].empty() || (sent && int(e) == again))
        continue;
      if (!lane.decide.coming(e, lane.records[lane.waiting[e].front()].look.smask))
        lane.again = e;
    }
    if (lane.again >= 0)
      lane.again_turn = (lane.again + 1) % config_.entries;
  }
}

///////////////////////////////////////////////////////////////////////////////
// D2

// The order of the requests to a line is their order here, also for one that
// has to wait: its store is acknowledged and its reservation settled now.
void L2Slice::order(Lane& lane, Op& op) {
  const auto& h = op.hdr;
  bool atomic = (h.op == packet_ref::AT || h.op == packet_ref::AT_RET);
  // The number the RTL gives a hart, with no room between its fields.
  uint64_t sm   = (uint64_t(h.rqst.part) << shape_.index_width()) | h.rqst.index;
  uint64_t hart = (sm << 11) | (h.aux.warp << 5) | h.aux.thread;
  if (atomic && h.aux.aop == l2_ref::OP_LR) {
    lane.reserve.load_reserved(op.look.set, h.addr, hart);
  } else if (atomic && h.aux.aop == l2_ref::OP_SC) {
    op.sc_fail = lane.reserve.store_conditional(op.look.set, h.addr, hart);
  } else if (atomic || op.look.store) {
    lane.reserve.store(op.look.set, h.addr);
  }
  if (op.reply == ACK_ONLY)
    this->arm(op, 0);
}

static void to_receivers(RspHdr& h, const packet_ref::Push& push) {
  h.op    = packet_ref::PUSH;
  h.dst   = push.group;
  h.rmask = push.rmask;
  h.ux    = push.ux;
}

// The reply is complete when the sectors in `left` have arrived.
void L2Slice::arm(const Op& op, uint32_t left) {
  auto& s = slots_[op.out][op.slot];
  const auto& h = op.hdr;
  s.armed = true;
  s.left  = left;
  s.flit.head = s.flit.tail = true;
  s.flit.trace = op.trace;
  s.flit.asked = h;
  s.flit.hdr = RspHdr();
  s.flit.hdr.dst = h.ret;
  s.flit.hdr.tag = h.tag;
  if (op.reply == ACK_ONLY) {
    s.flit.hdr.op = packet_ref::ACK;
  } else {
    s.flit.hdr.op    = packet_ref::DATA;
    s.flit.hdr.smask = h.smask;
  }
  if (h.op == packet_ref::RD_PUSH)
    to_receivers(s.flit.hdr, op.push);
}

// What had to wait in D2 a cycle ago goes into the record memory, into the bank
// that is not read, and joins the others of its entry.
void L2Slice::park(uint32_t l) {
  Lane& lane = lanes_[l];
  int bank = -1;
  if (lane.record_read >= 0) {
    bank = lane.record_read & 1;
    lane.free_records[bank].give(lane.record_read >> 1);
    --lane.next.recs[bank];
    ++perf_.records[2 * l + bank].reads;
  }
  auto& p = lane.parked;
  if (p.look) {
    --lane.next.recs[0];
    --lane.next.recs[1];
  }
  if (p.waits) {
    bank = bank >= 0 ? !bank : int(lane.record_turn);
    lane.record_turn = !bank;
    uint32_t at = 2 * lane.free_records[bank].take() + bank;
    lane.records[at] = p.op;
    lane.waiting[p.ent].push_back(at);
    ++lane.next.recs[bank];
    ++perf_.records[2 * l + bank].writes;
  }
  p.look = p.waits = false;
}

void L2Slice::decide(uint32_t l) {
  Lane& lane = lanes_[l];
  this->park(l);
  Books back;
  lane.line_new = false;

  if (!lane.pipe.empty() && lane.pipe.front().due == cycle_) {
    Op op = lane.pipe.front();
    lane.pipe.pop_front();
    auto kind = op.look.kind;
    bool look = (kind == L2Decide::LOOK), walk = (kind == L2Decide::WALK);
    auto r = lane.decide.pass(op.look);

    if (kind == L2Decide::MARK) {
      if (op.fence >= 0)
        fences_[op.fence].left |= 1u << l;
      else if (op.reply != NONE)
        this->arm(op, 0);
    }
    if (look) {
      this->order(lane, op);
      commit_[l] = {true, op.trace, op.look.smask, op.sc_fail};
      ++(r.go ? perf_.hits : perf_.misses);
    }

    lane.parked.look  = look;
    lane.parked.waits = r.wait;
    if (r.wait) {
      if (op.reply == WITH_DATA) {
        auto& s = slots_[op.out][op.slot];
        s.used = false;
        s.from = cycle_ + 1;
      } else {
        op.reply = NONE;
      }
      op.slot = -1;
      lane.parked.op  = op;
      lane.parked.ent = r.ent;
    } else if (r.go && op.reply == WITH_DATA) {
      this->arm(op, op.look.smask);
    }
    if (r.fetch)
      lane.fetches.push_back({op.look.addr, r.fetch, r.ent});
    if (r.evict) {
      auto& v = lane.lines[lane.line_in++ % lane.lines.size()];
      v.addr  = r.evict_addr;
      v.smask = v.left = r.dirty;
      lane.line_new = true;
    }
    lane.tag_new = r.miss;

    bool fill = (kind == L2Decide::FILL);
    bool acts = fill || (r.go && (op.look.store || op.reply == WITH_DATA));
    bool atomic = (op.hdr.op == packet_ref::AT || op.hdr.op == packet_ref::AT_RET) && op.look.store;
    for (uint32_t s = 0; s < SECTORS; ++s) {
      Access a;
      a.evict = r.evict && ((r.dirty >> s) & 1);
      a.op    = acts && ((op.look.smask >> s) & 1);
      back.bank[s] += (look || walk || ((op.look.smask >> s) & 1)) && !(a.evict || a.op);
      if (!a.evict && !a.op)
        continue;
      a.row     = ((l / config_.groups) * config_.sets + r.set) * config_.ways + r.way;
      a.line    = (lane.line_in - 1) % lane.lines.size();
      a.kind    = fill ? REFILL : atomic ? ATOMIC : op.look.store ? WRITE : READ;
      a.operand = ((op.held >> s) & 1) ? int(op.operand[s]) : -1;
      a.slot    = op.reply == WITH_DATA ? op.slot : -1;
      a.out     = op.out;
      a.beat    = op.beat;
      a.sc_fail = op.sc_fail;
      a.aux     = op.hdr.aux;
      lane.bank[s].push_back(a);
    }

    back.looks   += look;
    back.ents    += (look && !r.enters) + r.last;
    back.fetches += look && r.fetch == 0;
    back.lines   += (look || walk) && !r.evict;
  }

  // What was booked in vain is counted again a cycle later.
  const Books& b = lane.back;
  for (uint32_t s = 0; s < SECTORS; ++s)
    lane.next.bank[s] -= b.bank[s];
  lane.next.ents    -= b.ents;
  lane.next.lines   -= b.lines;
  lane.next.fetches -= b.fetches;
  lane.next.looks   -= b.looks;
  lane.back = back;
}

///////////////////////////////////////////////////////////////////////////////
// Data banks. Each takes one access per cycle: the result of an atomic, whose
// turn was booked when it started, or else one of its lanes. A lane reads one
// operand per cycle, and there is one atomic unit, given to a lane before it is
// known whether that lane gets the bank. Data move here when an
// access is issued; the events say when the memories are done.

bool L2Slice::bank_free(const Bank& b, uint32_t in) const {
  bool used = (b.booked >> in) & 1;
  if (config_.data_interval > 1)
    used = used || ((b.booked >> (in + 1)) & 1) || (in ? (b.booked >> (in - 1)) & 1 : b.past);
  return !used;
}

L2Slice::Sector L2Slice::atomic(const Access& a, const Operand& o, Sector& data) const {
  Sector out = data;
  const auto& x = a.aux;
  uint32_t bytes = 2u << x.esize;
  for (uint32_t b = 0; b < SECTOR; b += bytes) {
    if (!((o.bytes >> b) & 1))
      continue;
    uint64_t old = 0, rhs = 0, cmp = 0;
    std::memcpy(&old, &data[b], bytes);
    std::memcpy(&rhs, &o.data[b], bytes);
    std::memcpy(&cmp, &o.data[b ^ (SECTOR / 2)], bytes);
    uint64_t now = l2_ref::atomic(x.aop, bytes, x.ekind == packet_ref::ELEM_UNSIGNED, old, rhs, cmp);
    uint64_t ret = (x.aop == l2_ref::OP_SC) ? uint64_t(a.sc_fail) : old;
    if (!a.sc_fail)
      std::memcpy(&data[b], &now, bytes);
    std::memcpy(&out[b], &ret, bytes);
  }
  return out;
}

const L2Slice::Flying* L2Slice::flying(uint32_t bank, uint32_t row) const {
  const Flying* last = nullptr;
  for (auto& f : flying_) {
    if (f.bank == bank && f.row == row)
      last = &f;
  }
  return last;
}

// Whether the bank can take the first access of this queue now.
bool L2Slice::may_start(uint32_t l, uint32_t s) const {
  const auto& queue = lanes_[l].bank[s];
  if (queue.empty())
    return false;
  const Access& a = queue.front();
  uint32_t index = (l % config_.groups) * SECTORS + s;
  const Bank& bank = banks_[index];
  const Flying* last = this->flying(index, a.row);
  if (a.evict || a.kind != ATOMIC)
    return !last && this->bank_free(bank, 0);
  // It takes the value from the atomic before it.
  if (last ? (last->is_float && cycle_ - last->since <= config_.float_latency) : !this->bank_free(bank, 0))
    return false;
  return this->bank_free(bank, config_.data_latency + config_.float_latency);
}

void L2Slice::start(uint32_t l, uint32_t s) {
  Lane& lane = lanes_[l];
  auto& queue = lane.bank[s];
  Access& a = queue.front();
  uint32_t index = (l % config_.groups) * SECTORS + s;
  Bank& bank = banks_[index];
  Sector& data = bank.data[a.row];
  const uint32_t access = config_.oper_latency + 1;                        // from here to the bank

  if (a.evict) {
    std::copy(data.begin(), data.end(), &lane.lines[a.line].data[s * SECTOR]);
    this->later(access + config_.data_latency, {LINE_SECTOR, l, a.line, s});
    bank.booked |= 1;
    ++perf_.data[index].reads;
    a.evict = false;
  } else {
    bool read = true;
    const Operand none, &o = (a.operand >= 0) ? lane.operands[a.operand] : none;
    switch (a.kind) {
    case READ: {
      auto& slot = slots_[a.out][a.slot];
      std::copy(data.begin(), data.end(), &slot.flit.data[s * SECTOR]);
      this->later(access + config_.data_latency - 1, {SLOT_SECTOR, a.out, uint32_t(a.slot), s});
      ++perf_.data[index].reads;
      break;
    }
    case WRITE:
      for (uint32_t b = 0; b < SECTOR; ++b) {
        if ((o.bytes >> b) & 1)
          data[b] = o.data[b];
      }
      ++perf_.data[index].writes;
      break;
    case REFILL:
      std::copy_n(&lane.beats[a.beat].data[s * SECTOR], SECTOR, data.begin());
      this->later(access - 1, {BEAT_SECTOR, l, a.beat, s});
      ++perf_.data[index].writes;
      break;
    case ATOMIC: {
      bool is_float = (a.aux.ekind == packet_ref::ELEM_FLOAT || a.aux.ekind == packet_ref::ELEM_BFLOAT);
      read = (this->flying(index, a.row) == nullptr);
      Sector old = this->atomic(a, o, data);
      if (a.slot >= 0) {
        std::copy(old.begin(), old.end(), &slots_[a.out][a.slot].flit.data[s * SECTOR]);
        this->later(access + config_.data_latency, {SLOT_SECTOR, a.out, uint32_t(a.slot), s});
      }
      flying_.push_back({index, a.row, cycle_, is_float});
      bank.booked |= 1u << (config_.data_latency + config_.float_latency);
      perf_.data[index].reads += read;
      ++perf_.data[index].writes;
      break;
    }
    }
    if (read)
      bank.booked |= 1;
    if (a.operand >= 0) {
      lane.operand_next = a.operand;
      lane.bank_turn = (s + 1) % SECTORS;
    }
    a.op = false;
  }
  if (!a.evict && !a.op) {
    queue.pop_front();
    --lane.next.bank[s];
  }
}

void L2Slice::banks() {
  const uint32_t per = config_.lanes / config_.groups;
  const uint32_t result = config_.data_latency + config_.float_latency;    // from an atomic's read to its write
  flying_.erase(std::remove_if(flying_.begin(), flying_.end(), [&](const Flying& f) { return cycle_ - f.since >= result; }), flying_.end());

  // Lane k in the order of this cycle: the first of every group, then the second.
  auto lane_at = [&](uint32_t k) { return (k + turn_) % config_.groups + config_.groups * ((k / config_.groups + turn_ / config_.groups) % per); };
  std::vector<uint32_t> may(config_.lanes);
  int atomic = -1;
  for (uint32_t k = 0; k < config_.lanes; ++k) {
    uint32_t l = lane_at(k);
    for (uint32_t s = 0; s < SECTORS; ++s) {
      if (!this->may_start(l, s))
        continue;
      may[l] |= 1u << s;
      const Access& a = lanes_[l].bank[s].front();
      if (atomic < 0 && !a.evict && a.kind == ATOMIC)
        atomic = l;
    }
  }
  std::vector<uint32_t> taken(config_.groups);
  for (uint32_t k = 0; k < config_.lanes; ++k) {
    uint32_t l = lane_at(k), first = lanes_[l].bank_turn;
    bool operand = false;
    for (uint32_t n = 0; n < SECTORS; ++n) {
      uint32_t s = (n + first) % SECTORS;
      if (!((may[l] & ~taken[l % config_.groups]) >> s & 1))
        continue;
      const Access& a = lanes_[l].bank[s].front();
      if (!a.evict && a.operand >= 0) {
        if (operand || (a.kind == ATOMIC && atomic != int(l)))
          continue;
        operand = true;
      }
      taken[l % config_.groups] |= 1u << s;
      this->start(l, s);
    }
  }
  turn_ = (turn_ + 1) % config_.lanes;
  for (auto& b : banks_) {
    b.past = b.booked & 1;
    b.booked >>= 1;
  }
}

void L2Slice::events() {
  auto& now = wheel_[cycle_ % wheel_.size()];
  for (auto& e : now) {
    uint32_t done = ~(1u << e.sector);
    switch (e.kind) {
    case SLOT_SECTOR:
      slots_[e.a][e.b].left &= done;
      break;
    case LINE_SECTOR:
      lanes_[e.a].lines[e.b].left &= done;
      break;
    case BEAT_SECTOR: {
      auto& b = lanes_[e.a].beats[e.b];
      b.left &= done;
      b.valid = (b.left != 0);
      break;
    }
    }
  }
  now.clear();
}

///////////////////////////////////////////////////////////////////////////////
// Replies

// Every lane keeps a slot of each output at hand.
void L2Slice::slots() {
  for (uint32_t o = 0; o < SIDES; ++o) {
    uint32_t at = 0, given = 0;
    for (uint32_t k = 0; k < lanes_.size() && given < 2; ++k) {
      Lane& lane = lanes_[(k + slot_turn_[o]) % lanes_.size()];
      if (lane.held[o] >= 0)
        continue;
      while (at < slots_[o].size() && (slots_[o][at].used || slots_[o][at].from > cycle_))
        ++at;
      if (at == slots_[o].size())
        break;
      slots_[o][at].used  = true;
      slots_[o][at].armed = false;
      lane.held[o] = at++;
      ++given;
    }
    slot_turn_[o] = (slot_turn_[o] + 1) % lanes_.size();
  }
}

bool L2Slice::lrsp_first() const { return lrsp_turn_ || pick_[XBAR].from == NOTHING; }

void L2Slice::replies() {
  for (uint32_t o = 0; o < SIDES; ++o) {
    auto& pick = pick_[o];
    if (!rsp_valid_[o] || in_.rsp_ready[o]) {
      rsp_valid_[o] = true;
      auto from_header = [&](const ReqHdr& h, uint64_t trace, uint32_t smask) {
        rsp_[o] = RspFlit();
        rsp_[o].head = rsp_[o].tail = true;
        rsp_[o].trace     = trace;
        rsp_[o].asked     = h;
        rsp_[o].hdr.op    = smask ? packet_ref::DATA : packet_ref::ACK;
        rsp_[o].hdr.dst   = h.ret;
        rsp_[o].hdr.tag   = h.tag;
        rsp_[o].hdr.smask = smask;
      };
      if (o == XBAR && in_.lrsp_valid && this->lrsp_first()) {
        rsp_[o] = in_.lrsp;
        lrsp_turn_ = false;
      } else if (pick.from != NOTHING) {
        if (pick.from == FROM_SLOT) {
          auto& s = slots_[o][pick.index];
          rsp_[o] = s.flit;
          s.used  = s.armed = false;
          s.from  = cycle_ + 1;
        } else if (pick.from == FROM_IO) {
          auto& e = ios_[pick.index];
          from_header(e.hdr, e.trace, e.hdr.op == packet_ref::RD ? e.hdr.smask : 0);
          rsp_[o].data = e.data;
          e.valid = false;
        } else if (pick.from == FROM_BLANK) {
          auto& e = blanks_[pick.index];
          from_header(e.hdr, e.trace, e.hdr.smask);
          to_receivers(rsp_[o].hdr, e.push);
          e.valid = false;
        } else {
          auto& e = fences_[pick.index];
          from_header(e.hdr, e.trace, 0);
          e.valid = false;
        }
        pick.from  = NOTHING;
        lrsp_turn_ = lrsp_turn_ || (o == XBAR);
      } else {
        rsp_valid_[o] = false;
      }
    }
    if (pick.from != NOTHING)
      continue;
    uint32_t n = slots_[o].size(), all = n + ios_.size() + fences_.size() + blanks_.size();
    for (uint32_t k = 0; k < all && pick.from == NOTHING; ++k) {
      uint32_t i = (k + reply_turn_[o]) % all;
      if (i < n) {
        const auto& s = slots_[o][i];
        if (s.used && s.armed && s.left == 0)
          pick = {FROM_SLOT, i};
      } else if (i < n + ios_.size()) {
        const auto& e = ios_[i - n];
        if (e.valid && e.done && this->side_of(e.hdr.ret) == o)
          pick = {FROM_IO, uint32_t(i - n)};
      } else if (i >= n + ios_.size() + fences_.size()) {
        uint32_t j = i - n - ios_.size() - fences_.size();
        if (blanks_[j].valid && this->side_of(blanks_[j].push.group) == o)
          pick = {FROM_BLANK, j};
      } else {
        uint32_t j = i - n - ios_.size();
        const auto& e = fences_[j];
        if (e.valid && e.answer && e.passed() && this->side_of(e.hdr.ret) == o)
          pick = {FROM_FENCE, j};
      }
      if (pick.from != NOTHING)
        reply_turn_[o] = (i + 1) % all;
    }
  }
}

///////////////////////////////////////////////////////////////////////////////
// Memory side

void L2Slice::memory() {
  const uint32_t lane_bits = clog2(config_.lanes);
  auto& pick = mem_pick_;
  if (!mem_valid_ || in_.mem_req_ready) {
    mem_valid_ = pick.valid;
    if (pick.valid) {
      mem_req_ = l2_ports::MemReq();
      auto& h = mem_req_.hdr;
      Lane& lane = lanes_[pick.lane];
      const packet_ref::Line* data = nullptr;
      ByteMask mask;
      h.op   = packet_ref::WR;
      h.dst  = {self_.part, packet_ref::MEM, self_.index};
      h.rqst = h.ret = self_;
      h.home = home_;
      h.tag  = pick.what | (pick.lane << 2);
      if (pick.what == FETCH) {
        h.op    = packet_ref::RD;
        h.addr  = pick.fetch.addr;
        h.smask = pick.fetch.smask;
        h.tag  |= pick.fetch.ent << (2 + lane_bits);
        ++perf_.mem_reads;
        perf_.mem_read_bytes += sectors_of(h.smask) * SECTOR;
      } else if (pick.what == VICTIM) {
        const auto& v = lane.lines[lane.line_out % lane.lines.size()];
        h.addr  = v.addr;
        h.smask = v.smask;
        data    = &v.data;
        mask    = byte_mask(v.smask, packet_ref::BYTES_SECTORS, 0, 0);
      } else {
        const auto& e = ios_[pick.io];
        h.op    = e.hdr.op;
        h.addr  = e.hdr.addr;
        h.smask = e.hdr.smask;
        h.tag   = IO | (pick.io << 2);
        data    = &e.data;
        mask    = e.mask;
        mem_req_.trace = e.trace;
        perf_.mem_reads += (h.op == packet_ref::RD);
        perf_.mem_read_bytes += (h.op == packet_ref::RD) * sectors_of(h.smask) * SECTOR;
      }
      mem_req_.head = pick.head;
      if (h.op == packet_ref::RD) {
        pick.rest = 0;
      } else {
        h.ackw = 1;
        uint32_t b = this->block(pick.rest), part = pick.rest & this->block_mask(b);
        for (uint32_t k = 0; k < config_.mem_bytes; ++k) {
          uint32_t at = b * config_.mem_bytes + k;
          mem_req_.bytes[k] = mask[at] && l2_ref::in_sectors(at, part);
          mem_req_.data[k]  = (*data)[at];
        }
        pick.rest &= ~part;
        perf_.mem_writes += (pick.rest == 0);
        perf_.mem_write_bytes += sectors_of(part) * SECTOR;
      }
      mem_req_.tail = (pick.rest == 0);
      pick.head  = false;
      pick.valid = (pick.rest != 0);
      if (!pick.valid && pick.what == VICTIM) {
        ++lane.line_out;
        --lane.next.lines;
      }
    }
  }
  if (pick.valid)
    return;

  auto& e = ios_[io_out_];
  if (e.valid && e.full) {
    e.full = false;
    pick = MemPick();
    pick.valid = pick.head = true;
    pick.what  = IO;
    pick.io    = io_out_;
    pick.rest  = e.hdr.smask;
    io_out_ = (io_out_ + 1) % ios_.size();
    return;
  }
  int fetch = -1, victim = -1;
  for (uint32_t k = 0; k < lanes_.size(); ++k) {
    uint32_t l = (k + mem_turn_) % lanes_.size();
    const Lane& lane = lanes_[l];
    if (victim < 0 && unacked_ < config_.writes && lane.line_out != lane.line_in && lane.lines[lane.line_out % lane.lines.size()].left == 0)
      victim = l;
    // What is asked for may just be on its way out: memory has to see that first.
    bool leaving = lane.line_new;
    for (uint32_t v = lane.line_out; v != lane.line_in; ++v)
      leaving = leaving || (!lane.fetches.empty() && lane.lines[v % lane.lines.size()].addr == lane.fetches.front().addr);
    if (fetch < 0 && !lane.fetches.empty() && !leaving)
      fetch = l;
  }
  if (fetch < 0 && victim < 0)
    return;
  bool out = victim >= 0 && (fetch < 0 || victim_turn_);
  pick = MemPick();
  pick.valid = pick.head = true;
  pick.what = out ? VICTIM : FETCH;
  pick.lane = out ? victim : fetch;
  Lane& lane = lanes_[pick.lane];
  if (out) {
    ++unacked_;
    pick.rest = lane.lines[lane.line_out % lane.lines.size()].smask;
  } else {
    pick.fetch = lane.fetches.front();
    lane.fetches.pop_front();
    --lane.next.fetches;
  }
  victim_turn_ = !out;
  mem_turn_ = (pick.lane + 1) % lanes_.size();
}

void L2Slice::responses() {
  if (mem_rsps_.empty())
    return;
  const auto& r = mem_rsps_.front();
  const uint32_t lane_bits = clog2(config_.lanes);
  uint32_t what = r.hdr.tag & 3, l = (r.hdr.tag >> 2) & (lanes_.size() - 1);
  uint32_t b = this->block(r.hdr.smask);
  if (what == FETCH) {
    Lane& lane = lanes_[l];
    auto& beat = lane.beats[lane.beat_in];
    if (beat.valid)
      return;
    beat.valid = beat.waits = true;
    beat.ent   = r.hdr.tag >> (2 + lane_bits);
    beat.smask = beat.left = r.hdr.smask;
    std::copy_n(r.data.begin(), config_.mem_bytes, &beat.data[b * config_.mem_bytes]);
    lane.beat_in = (lane.beat_in + 1) % lane.beats.size();
  } else if (what == VICTIM) {
    --unacked_;
  } else {
    auto& e = ios_[(r.hdr.tag >> 2) % ios_.size()];
    if (r.hdr.op == packet_ref::ACK) {
      e.done  = true;
      e.valid = e.hdr.ackw;
    } else {
      std::copy_n(r.data.begin(), config_.mem_bytes, &e.data[b * config_.mem_bytes]);
      e.to_come &= ~r.hdr.smask;
      e.done = (e.to_come == 0);
    }
  }
  mem_rsps_.pop_front();
}
