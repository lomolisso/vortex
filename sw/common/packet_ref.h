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
#include <array>
#include <bitset>
#include <cstdint>
#include <vector>
#include "vx_hash.h"

// The packets that travel between SMs, L2 slices and GPU partitions: the C++
// form of hw/rtl/noc/VX_noc_pkg.sv, whose header explains the fields. Both
// must list the same fields in the same order; the bench noc_packet compares
// them bit by bit.

namespace packet_ref {

constexpr uint32_t LINE_SIZE    = 128;
constexpr uint32_t SECTOR_SIZE  = 32;
constexpr uint32_t SECTORS      = LINE_SIZE / SECTOR_SIZE;
constexpr uint32_t MEM_ADDR     = 48;
constexpr uint32_t ADDR_WIDTH   = MEM_ADDR - 7;
constexpr uint32_t BAR_WIDTH    = 15;
constexpr uint32_t GEN_WIDTH    = 4;
constexpr uint32_t WARP_WIDTH   = 6;
constexpr uint32_t THREAD_WIDTH = 5;
constexpr uint32_t TRACE_WIDTH  = 44;
constexpr uint32_t REQ_MAX_LEN  = SECTORS + 1;

using Line     = std::array<uint8_t, LINE_SIZE>;
using ByteMask = std::bitset<LINE_SIZE>;

inline uint32_t clog2(uint32_t v) {
  uint32_t n = 0;
  while ((uint64_t(1) << n) < v)
    ++n;
  return n;
}

// The widths that follow the configuration.
struct Shape {
  uint32_t parts;        // GPU partitions
  uint32_t part_sms;     // SMs per partition
  uint32_t part_slices;  // L2 slices per partition
  uint32_t group;        // SMs one reply can reach
  uint32_t lmem_log;     // log2 of an SM's shared memory in bytes
  uint32_t tag_width;

  uint32_t part_width()   const { return std::max(1u, clog2(parts)); }
  uint32_t index_width()  const { return std::max(1u, clog2(std::max(part_sms, part_slices))); }
  uint32_t smline_width() const { return std::max(1u, lmem_log - clog2(LINE_SIZE)); }
};

///////////////////////////////////////////////////////////////////////////////

enum Kind : uint32_t { SM = 0, SLICE = 1, HUB = 2, MEM = 3 };

enum ReqOp : uint32_t {
  RD = 0, RD_PUSH = 1, WR = 2, AT = 3, AT_RET = 4, FENCE = 5, INV = 6, FLUSH = 7,
  COPY_ACK = 8,
  SM_RD = 12, SM_WR = 13, SM_AT = 14, SM_AT_RET = 15
};

enum RspOp  : uint32_t { DATA = 0, PUSH = 1, ACK = 2, COPY_INV = 3 };
enum Bytes  : uint32_t { BYTES_SECTORS = 0, BYTES_RUN = 1, BYTES_MASK = 2 };
enum Scope  : uint32_t { SCOPE_NONE = 0, SCOPE_CLUSTER = 1, SCOPE_GPU = 2, SCOPE_SYSTEM = 3 };
enum Hint   : uint32_t { HINT_NONE = 0, HINT_NO_KEEP = 1 };
enum EKind  : uint32_t { ELEM_SIGNED = 0, ELEM_UNSIGNED = 1, ELEM_FLOAT = 2, ELEM_BFLOAT = 3 };

///////////////////////////////////////////////////////////////////////////////
// Fields, most significant first. fields(shape, self, visit) calls
// visit(field, width) once per field; everything that packs, unpacks or
// compares a header goes through it.

struct Node {
  uint32_t part = 0, kind = SM, index = 0;

  bool operator==(const Node& o) const { return part == o.part && kind == o.kind && index == o.index; }
  bool operator!=(const Node& o) const { return !(*this == o); }

  template <typename S, typename V>
  static void fields(const Shape& w, S& s, V&& v) {
    v(s.part, w.part_width());
    v(s.kind, 2);
    v(s.index, w.index_width());
  }
};

struct Home {
  uint32_t part = 0, slice = 0;

  bool operator==(const Home& o) const { return part == o.part && slice == o.slice; }

  template <typename S, typename V>
  static void fields(const Shape& w, S& s, V&& v) {
    v(s.part, w.part_width());
    v(s.slice, w.index_width());
  }
};

struct Aux {
  uint32_t aop = 0, esize = 0, ekind = 0, warp = 0, thread = 0, first = 0, last = 0;

  template <typename S, typename V>
  static void fields(const Shape&, S& s, V&& v) {
    v(s.aop, 5);
    v(s.esize, 2);
    v(s.ekind, 2);
    v(s.warp, WARP_WIDTH);
    v(s.thread, THREAD_WIDTH);
    v(s.first, 5);
    v(s.last, 5);
  }
};

struct Ux {
  uint32_t cluster = 0, gen = 0, smline = 0, bar = 0, phase = 0;
  uint32_t layer = 0, swizzle = 0, shift = 0, first = 0, last = 0, fill = 0, fill_nan = 0, esize = 0;

  template <typename S, typename V>
  static void fields(const Shape& w, S& s, V&& v) {
    v(s.cluster, 8);
    v(s.gen, GEN_WIDTH);
    v(s.smline, w.smline_width());
    v(s.bar, BAR_WIDTH);
    v(s.phase, 1);
    v(s.layer, 3);
    v(s.swizzle, 2);
    v(s.shift, clog2(LINE_SIZE));
    v(s.first, 5);
    v(s.last, 5);
    v(s.fill, 1);
    v(s.fill_nan, 1);
    v(s.esize, 2);
  }
};

// The low data bits of an RD_PUSH.
struct Push {
  Node group;
  uint32_t rmask = 0;
  Ux ux;

  template <typename S, typename V>
  static void fields(const Shape& w, S& s, V&& v) {
    Node::fields(w, s.group, v);
    v(s.rmask, w.group);
    Ux::fields(w, s.ux, v);
  }
};

struct ReqHdr {
  uint32_t op = RD;
  Node dst, rqst, ret;
  uint32_t tag = 0;
  Home home;
  uint64_t addr = 0;
  uint32_t smask = 0, bytes = 0, ackw = 0, scope = 0, hint = 0;
  Aux aux;

  template <typename S, typename V>
  static void fields(const Shape& w, S& s, V&& v) {
    v(s.op, 4);
    Node::fields(w, s.dst, v);
    Node::fields(w, s.rqst, v);
    Node::fields(w, s.ret, v);
    v(s.tag, w.tag_width);
    Home::fields(w, s.home, v);
    v(s.addr, ADDR_WIDTH);
    v(s.smask, SECTORS);
    v(s.bytes, 2);
    v(s.ackw, 1);
    v(s.scope, 2);
    v(s.hint, 3);
    Aux::fields(w, s.aux, v);
  }
};

struct SmReqHdr {
  uint32_t op = SM_RD;
  Node dst, rqst, ret;
  uint32_t tag = 0, smline = 0, bar_valid = 0, bar = 0, smask = 0, bytes = 0, ackw = 0;
  Aux aux;

  template <typename S, typename V>
  static void fields(const Shape& w, S& s, V&& v) {
    v(s.op, 4);
    Node::fields(w, s.dst, v);
    Node::fields(w, s.rqst, v);
    Node::fields(w, s.ret, v);
    v(s.tag, w.tag_width);
    v(s.smline, w.smline_width());
    v(s.bar_valid, 1);
    v(s.bar, BAR_WIDTH);
    v(s.smask, SECTORS);
    v(s.bytes, 2);
    v(s.ackw, 1);
    Aux::fields(w, s.aux, v);
  }
};

struct RspHdr {
  uint32_t op = DATA;
  Node dst;
  uint32_t tag = 0, smask = 0, status = 0, rmask = 0;
  Ux ux;

  template <typename S, typename V>
  static void fields(const Shape& w, S& s, V&& v) {
    v(s.op, 4);
    Node::fields(w, s.dst, v);
    v(s.tag, w.tag_width);
    v(s.smask, SECTORS);
    v(s.status, 2);
    v(s.rmask, w.group);
    Ux::fields(w, s.ux, v);
  }
};

struct SmRspHdr {
  uint32_t op = DATA;
  Node dst;
  uint32_t tag = 0, smask = 0, status = 0;

  template <typename S, typename V>
  static void fields(const Shape& w, S& s, V&& v) {
    v(s.op, 4);
    Node::fields(w, s.dst, v);
    v(s.tag, w.tag_width);
    v(s.smask, SECTORS);
    v(s.status, 2);
  }
};

///////////////////////////////////////////////////////////////////////////////
// Bits of a header, 32 per word, least significant first.

using Bits = std::vector<uint32_t>;

template <typename H>
uint32_t width(const Shape& w) {
  uint32_t n = 0;
  H h;
  H::fields(w, h, [&](auto&, uint32_t bits) { n += bits; });
  return n;
}

template <typename H>
Bits pack(const Shape& w, const H& h) {
  uint32_t at = width<H>(w);
  Bits out((at + 31) / 32, 0);
  H::fields(w, h, [&](const auto& f, uint32_t bits) {
    at -= bits;
    for (uint32_t b = 0; b < bits; ++b)
      out[(at + b) / 32] |= uint32_t((uint64_t(f) >> b) & 1) << ((at + b) % 32);
  });
  return out;
}

template <typename H>
H unpack(const Shape& w, const Bits& in) {
  uint32_t at = width<H>(w);
  H h;
  H::fields(w, h, [&](auto& f, uint32_t bits) {
    at -= bits;
    uint64_t v = 0;
    for (uint32_t b = 0; b < bits; ++b)
      v |= uint64_t((in.at((at + b) / 32) >> ((at + b) % 32)) & 1) << b;
    f = v;
  });
  return h;
}

template <typename H>
std::vector<uint64_t> values(const Shape& w, const H& h) {
  std::vector<uint64_t> out;
  H::fields(w, h, [&](const auto& f, uint32_t) { out.push_back(f); });
  return out;
}

///////////////////////////////////////////////////////////////////////////////

inline bool has_payload(uint32_t op) {
  return op == WR || op == AT || op == AT_RET || op == SM_WR || op == SM_AT || op == SM_AT_RET;
}

// Whether the slice answers.
inline bool has_reply(uint32_t op, bool ackw) {
  return !has_payload(op) || op == AT_RET || op == SM_AT_RET || ackw;
}

inline bool has_mask_flit(uint32_t op, uint32_t bytes) {
  return has_payload(op) && bytes == BYTES_MASK;
}

inline uint32_t sectors_of(uint32_t smask) {
  return std::bitset<SECTORS>(smask).count();
}

// Blocks of `lane` bytes with a sector that is present.
inline uint32_t blocks_of(uint32_t smask, uint32_t lane) {
  uint32_t n = 0, per = lane / SECTOR_SIZE;
  for (uint32_t s = 0; s < SECTORS; s += per)
    n += ((smask >> s) & ((1u << per) - 1)) != 0;
  return n;
}

// Flits of a request on a lane of `lane` bytes.
inline uint32_t req_len(uint32_t op, uint32_t smask, uint32_t bytes, uint32_t lane = SECTOR_SIZE) {
  if (!has_payload(op) || smask == 0)
    return 1;
  return blocks_of(smask, lane) + (has_mask_flit(op, bytes) ? 1 : 0);
}

// Flits of a reply on a lane of `lane` bytes: one per lane-wide block touched.
inline uint32_t rsp_len(uint32_t op, uint32_t smask, uint32_t lane) {
  if (op != DATA && op != PUSH)
    return 1;
  return std::max(1u, blocks_of(smask, lane));
}

// The k-th sector present, lowest first.
inline uint32_t kth_sector(uint32_t smask, uint32_t k) {
  for (uint32_t s = 0; s < SECTORS; ++s) {
    if (((smask >> s) & 1) && k-- == 0)
      return s;
  }
  return 0;
}

// The valid bytes of a packet that has no mask flit.
inline ByteMask byte_mask(uint32_t smask, uint32_t bytes, uint32_t first, uint32_t last) {
  ByteMask m;
  if (smask == 0)
    return m;
  uint32_t lo = kth_sector(smask, 0), hi = kth_sector(smask, sectors_of(smask) - 1);
  for (uint32_t b = 0; b < LINE_SIZE; ++b) {
    uint32_t s = b / SECTOR_SIZE;
    bool in = (smask >> s) & 1;
    if (bytes == BYTES_RUN)
      in = in && b >= lo * SECTOR_SIZE + first && b <= hi * SECTOR_SIZE + last;
    m[b] = in;
  }
  return m;
}

// The shortest form of a set of bytes.
struct ByteCode {
  uint32_t smask = 0, bytes = BYTES_SECTORS, first = 0, last = 0;
};

inline ByteCode code_bytes(const ByteMask& m) {
  ByteCode c;
  if (m.none())
    return c;
  uint32_t lo = 0, hi = LINE_SIZE - 1;
  while (!m[lo]) ++lo;
  while (!m[hi]) --hi;
  for (uint32_t b = 0; b < LINE_SIZE; ++b)
    c.smask |= uint32_t(m[b]) << (b / SECTOR_SIZE);
  if (m == byte_mask(c.smask, BYTES_SECTORS, 0, 0))
    return c;
  if (m.count() == hi - lo + 1) {
    c.bytes = BYTES_RUN;
    c.first = lo % SECTOR_SIZE;
    c.last  = hi % SECTOR_SIZE;
  } else {
    c.bytes = BYTES_MASK;
  }
  return c;
}

// Computed where it is needed, see VX_noc_pkg::noc_is_remote.
inline bool is_remote(const Node& rqst, const Home& home) {
  return rqst.part != home.part;
}

///////////////////////////////////////////////////////////////////////////////
// The four policies of VX_addr_map, VX_noc_route, VX_l2_alloc and VX_l2_coh.
// Each may change without the other three.

// The place of a line is {local number, home partition, slice}.
inline Home addr_map(const Shape& w, uint64_t line) {
  line = vx_hash_place(line * LINE_SIZE) / LINE_SIZE;
  return {uint32_t(line / w.part_slices) % w.parts, uint32_t(line % w.part_slices)};
}

// The n-th line of a slice.
inline uint64_t line_at(const Shape& w, const Home& h, uint64_t n) {
  return vx_hash_unplace(((n * w.parts + h.part) * w.part_slices + h.slice) * LINE_SIZE) / LINE_SIZE;
}

struct Route {
  Node dst;
  bool leave;   // at a slice: on to `dst` without a tag lookup
};

// An SM sends to its own partition's slice. A slice passes on what is homed
// elsewhere, wherever it came from; with remote caching that takes the lookup.
inline Route route(const Node& self, const Home& home, bool remote_caching) {
  if (self.kind != SLICE)
    return {{self.part, SLICE, home.slice}, false};
  bool here = (home == Home{self.part, self.index});
  return {{home.part, SLICE, home.slice}, !here && !remote_caching};
}

inline bool alloc_keep(const Node& self, const Home& home, uint32_t hint, bool remote_caching) {
  bool here = (home == Home{self.part, self.index});
  return (here || remote_caching) && hint != HINT_NO_KEEP;
}

} // namespace packet_ref
