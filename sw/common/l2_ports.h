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

// The ports of an L2 slice, one cycle at a time, with headers as structs. SimX's
// slice has them, and the benches drive the RTL through them too.

#include <l2_ref.h>

#include <string>
#include <vector>

namespace l2_ports {

using namespace packet_ref;

// Inputs and outputs that exist twice: towards the crossbars and towards the
// partition link.
enum Side : uint32_t { XBAR = 0, LINK = 1, SIDES = 2 };

constexpr uint32_t MAX_LANES = 16;

struct ReqFlit {
  ReqHdr   hdr;
  bool     head = false, tail = false;
  std::array<uint8_t, SECTOR_SIZE> data{};
  uint64_t trace = 0;
};

struct RspFlit {
  RspHdr   hdr;
  bool     head = false, tail = false;
  Line     data{};
  uint64_t trace = 0;
  ReqHdr   asked;          // the request; for statistics of the models only, no wires
};

// The memory side: a write has one flit per port-wide block it touches, a read
// one flit, a read's answer one flit per block. Bytes sit at the bottom.
struct MemReq {
  ReqHdr   hdr;
  bool     head = false, tail = false;
  Line     data{};
  ByteMask bytes;
  uint64_t trace = 0;
};

struct MemRsp {
  RspHdr hdr;
  Line   data{};
};

// Simulation only: `smask` of request `trace` has just got its place in the
// order of its line.
struct Commit {
  bool     valid = false;
  uint64_t trace = 0;
  uint32_t smask = 0;
  bool     sc_fail = false;
};

struct In {
  bool    req_valid[SIDES] = {};
  ReqFlit req[SIDES];
  bool    rsp_ready[SIDES] = {};
  bool    fwd_ready = false;
  bool    lrsp_valid = false;   // replies of other partitions to SMs of this one
  RspFlit lrsp;
  bool    mem_req_ready = false;
  bool    mem_rsp_valid = false;
  MemRsp  mem_rsp;
};

struct Out {
  bool    req_ready[SIDES] = {};
  bool    rsp_valid[SIDES] = {};
  RspFlit rsp[SIDES];
  bool    fwd_valid = false;    // requests of a foreign home
  ReqFlit fwd;
  bool    lrsp_ready = false;
  bool    mem_req_valid = false;
  MemReq  mem_req;
  bool    mem_rsp_ready = false;
  Commit  commit[MAX_LANES];
};

// What a lane's request had to wait for, in cycles summed over the lanes.
enum Wait : uint32_t { NO_ENTRY = 0, NO_RECORD, NO_LINE, NO_WAY, WAITS };

// Since the last reset. A bank that neither reads nor writes in a cycle is idle.
struct Perf {
  struct Bank {
    uint64_t reads = 0, writes = 0;
    bool operator==(const Bank& o) const { return reads == o.reads && writes == o.writes; }
  };
  uint64_t cycles = 0;
  uint64_t wait[WAITS] = {};
  Bank tags[MAX_LANES], data[2 * MAX_LANES], operands[2 * MAX_LANES], records[2 * MAX_LANES];
  // By the partition of the SM that asked. Forwarded requests are not among
  // them, so their home is this slice, nor are pushes of a fill value, which
  // read nothing.
  std::vector<uint64_t> reads, writes, atomics;                     // packets
  std::vector<uint64_t> read_bytes, write_bytes, atomic_bytes;
  uint64_t fwd_flits = 0;
  uint64_t hits = 0, misses = 0;                                    // requests that went ahead at once, that had to wait
  uint64_t mem_reads = 0, mem_read_bytes = 0, mem_writes = 0, mem_write_bytes = 0;

  explicit Perf(uint32_t parts)
    : reads(parts), writes(parts), atomics(parts), read_bytes(parts), write_bytes(parts), atomic_bytes(parts) {}
};

class Slice {
public:
  virtual ~Slice() {}

  virtual Shape    shape() const = 0;
  virtual Node     self() const = 0;
  virtual uint32_t mem_bytes() const = 0;             // width of the memory port
  virtual uint32_t fetch_bytes() const = 0;           // block that a miss reads
  virtual uint32_t set_of(uint64_t line) const = 0;
  virtual uint32_t sets() const = 0;
  virtual uint32_t ways() const = 0;

  // The outputs of this cycle, then the clock edge.
  virtual Out  eval(const In& in) = 0;
  virtual void tick() = 0;
  virtual void reset() = 0;

  virtual Perf perf() const = 0;                      // since the last reset

  // The n-th line of this slice. A line of another slice may fall into any set,
  // since a set function may leave out what all lines of a slice have in common.
  uint64_t own_line(uint64_t n) const {
    return packet_ref::line_at(this->shape(), {this->self().part, this->self().index}, n);
  }
  uint32_t slices() const { return this->shape().parts * this->shape().part_slices; }
};

} // namespace l2_ports
