// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

// Random traffic on a cache against a memory that may refuse, bound and
// reorder. Every word belongs to one core port, so the order of its accesses
// is the order that port issued them, while its sector, line and set are
// shared with all other ports. The model computes each expected value when the
// port's request is accepted. A run is a series of phases; each draws its own
// footprint (one set up to all, a few lines more than the ways), request mix
// and memory behaviour (a request taken every N cycles, one or two reads in
// flight, no request while a reply is offered, replies in any order, stalled
// response ports). Phases end drained; then the memory is compared byte for
// byte with the model, for a write-back cache after a host flush, so a lost or
// a wrong write-back shows even if nobody reads the line again.
//
// The memory also refuses what a correct write-back bank never asks for: a
// second read of a sector that is being read, and a write to such a sector.
//
// "No request while a reply is offered" is what a cache below does when its
// response path is full: a bank that waits for its request queue before it
// takes the reply waits for itself.

#include "vl_simulator.h"
#include "VVX_cache_top.h"
#include "VX_config.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <random>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef TB_NUM_REQS
#define TB_NUM_REQS 4
#endif
#ifndef TB_MEM_PORTS
#define TB_MEM_PORTS 1
#endif
#ifndef TB_CACHE_SIZE
#define TB_CACHE_SIZE 16384
#endif
#ifndef TB_LINE_SIZE
#define TB_LINE_SIZE 64
#endif
#ifndef TB_SECTOR_SIZE
#define TB_SECTOR_SIZE 64
#endif
#ifndef TB_NUM_BANKS
#define TB_NUM_BANKS 4
#endif
#ifndef TB_NUM_WAYS
#define TB_NUM_WAYS 4
#endif
#ifndef TB_WORD_SIZE
#define TB_WORD_SIZE 16
#endif
#ifndef TB_MSHR_SIZE
#define TB_MSHR_SIZE 16
#endif
#ifndef TB_WRITEBACK
#define TB_WRITEBACK 1
#endif
#ifndef TB_LATENCY
#define TB_LATENCY 2
#endif
#ifndef TB_AMO_ENABLE
#define TB_AMO_ENABLE 1
#endif

constexpr uint32_t clog2(uint64_t x) {
  uint32_t n = 0;
  while ((uint64_t(1) << n) < x) ++n;
  return n;
}

constexpr uint32_t XLEN        = VX_CFG_XLEN;
constexpr uint32_t ADDR_BITS   = VX_CFG_MEM_ADDR_WIDTH;
constexpr uint32_t NUM_REQS    = TB_NUM_REQS;
constexpr uint32_t MEM_PORTS   = TB_MEM_PORTS;
constexpr uint32_t LINE_SIZE   = TB_LINE_SIZE;
constexpr uint32_t SECTOR_SIZE = TB_SECTOR_SIZE;
constexpr uint32_t NUM_BANKS   = TB_NUM_BANKS;
constexpr uint32_t NUM_WAYS    = TB_NUM_WAYS;
constexpr uint32_t WORD_SIZE   = TB_WORD_SIZE;
constexpr bool     AMO_EN      = (TB_AMO_ENABLE != 0);
constexpr bool     CAS_EN      = (VX_CFG_EXT_ZACAS_ENABLED != 0) && (WORD_SIZE >= 32);
constexpr uint32_t SETS        = TB_CACHE_SIZE / (NUM_BANKS * NUM_WAYS * LINE_SIZE);
constexpr uint32_t WORDS_PER_LINE = LINE_SIZE / WORD_SIZE;

#if !defined(NDEBUG) || defined(SCOPE)
constexpr uint32_t UUID_BITS = 44;
#else
constexpr uint32_t UUID_BITS = 1;
#endif
constexpr uint32_t TAG_ID_BITS  = 16;
constexpr uint32_t MEM_TAG_BITS = UUID_BITS + clog2(TB_MSHR_SIZE) + clog2((NUM_BANKS + MEM_PORTS - 1) / MEM_PORTS);

// mem_bus_attr_t (VX_gpu_pkg.sv), least significant field first: is_flush, io,
// local, om, amo {valid, op, unsigned, [cmp], hart, pair}, is_fence, 4 more.
constexpr uint32_t NUM_SOCKETS   = std::max<uint32_t>(VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE, 1);
constexpr uint32_t HART_ID_BITS  = std::max<uint32_t>(clog2(VX_CFG_NUM_CLUSTERS * NUM_SOCKETS * VX_CFG_SOCKET_SIZE)
                                 + clog2(VX_CFG_NUM_WARPS) + clog2(VX_CFG_NUM_THREADS), 1);
constexpr uint32_t ATTR_FLUSH     = 0;
constexpr uint32_t ATTR_AMO_VALID = 4;
constexpr uint32_t ATTR_AMO_OP    = 5;
constexpr uint32_t AMO_OP_BITS    = (VX_CFG_EXT_FPAMO_ENABLED != 0) ? 5 : 4;
constexpr uint32_t ATTR_AMO_UNS   = ATTR_AMO_OP + AMO_OP_BITS;
constexpr uint32_t ATTR_HART      = ATTR_AMO_UNS + 1 + ((VX_CFG_EXT_ZACAS_ENABLED != 0) ? XLEN : 0);
constexpr uint32_t ATTR_FENCE     = ATTR_HART + HART_ID_BITS + 1;
constexpr uint32_t ATTR_BITS      = ATTR_FENCE + 5;

constexpr size_t vl_bytes(uint32_t bits) {
  return (bits <= 8) ? 1 : (bits <= 16) ? 2 : (bits <= 32) ? 4 : (bits <= 64) ? 8 : ((bits + 31) / 32) * 4;
}
static_assert(sizeof(std::declval<VVX_cache_top&>().core_req_attr[0]) == vl_bytes(ATTR_BITS), "attr layout");
static_assert(sizeof(std::declval<VVX_cache_top&>().mem_req_tag[0]) == vl_bytes(MEM_TAG_BITS), "memory tag width");
static_assert(SECTOR_SIZE == 64 && WORD_SIZE <= 64, "unsupported geometry");

enum { AMO_ADD = 2, AMO_SWAP, AMO_XOR, AMO_OR, AMO_AND, AMO_MIN, AMO_MAX, AMO_CAS };

template <typename T>
static void put(T& sig, uint32_t lsb, uint32_t width, uint64_t value) {
  if constexpr (std::is_integral_v<T>) {
    uint64_t m = (width >= 64) ? ~0ull : ((1ull << width) - 1);
    sig = static_cast<T>((static_cast<uint64_t>(sig) & ~(m << lsb)) | ((value & m) << lsb));
  } else {
    for (uint32_t i = 0; i < width;) {
      uint32_t bit = lsb + i, o = bit % 32, n = std::min(32 - o, width - i);
      uint32_t m = (n == 32) ? ~0u : ((1u << n) - 1);
      sig[bit / 32] = (sig[bit / 32] & ~(m << o)) | ((static_cast<uint32_t>(value >> i) & m) << o);
      i += n;
    }
  }
}

template <typename T>
static uint64_t get(const T& sig, uint32_t lsb, uint32_t width) {
  if constexpr (std::is_integral_v<T>) {
    return (static_cast<uint64_t>(sig) >> lsb) & ((width >= 64) ? ~0ull : ((1ull << width) - 1));
  } else {
    uint64_t v = 0;
    for (uint32_t i = 0; i < width;) {
      uint32_t bit = lsb + i, o = bit % 32, n = std::min(32 - o, width - i);
      uint32_t m = (n == 32) ? ~0u : ((1u << n) - 1);
      v |= static_cast<uint64_t>((sig[bit / 32] >> o) & m) << i;
      i += n;
    }
    return v;
  }
}

template <typename T>
static void put_bytes(T& sig, const uint8_t* p, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) put(sig, 8 * i, 8, p[i]);
}
template <typename T>
static void get_bytes(const T& sig, uint8_t* p, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(get(sig, 8 * i, 8));
}

using Block = std::array<uint8_t, 64>;

// Byte memory; bytes nobody wrote hold a hash of their address.
class Mem {
public:
  Block& block(uint64_t addr) {
    auto it = blocks_.find(addr / 64);
    if (it == blocks_.end()) {
      Block b;
      std::mt19937_64 g(addr / 64 * 0x9e3779b97f4a7c15ull + 1);
      for (auto& x : b) x = static_cast<uint8_t>(g());
      it = blocks_.emplace(addr / 64, b).first;
    }
    return it->second;
  }
  uint8_t& operator[](uint64_t addr) { return this->block(addr)[addr % 64]; }
private:
  std::unordered_map<uint64_t, Block> blocks_;
};

struct Req {
  bool     rw = false, flush = false, fence = false, amo = false, uns = false;
  uint8_t  op = 0;
  uint32_t size = 0, off = 0;
  uint64_t operand = 0, cmp = 0;
  uint64_t addr = 0, byteen = 0;
  Block    data{};
  uint32_t tag = 0;
};

struct Pending {
  Req      req;
  Block    expect{};
  uint64_t cycle = 0;
};

struct Fill {
  uint64_t tag = 0, sector = 0, ready = 0;
  Block    data{};
};

struct Phase {
  uint32_t lines, sets, store_pct, partial_pct, amo_pct, issue_pct;
  uint32_t gap, cap, lat_min, lat_max;
  bool     shuffle, coupled, burst_stall, req_stall;
  uint32_t slack;
  uint32_t rsp_ready;
  uint32_t flush_1e5, fence_1e5;
};

class Bench {
public:
  Bench(uint64_t seed, bool verbose, int slack, bool walk_amo)
    : rng_(seed), verbose_(verbose), slack_(slack), walk_amo_(walk_amo) {
    Verilated::threadContextp()->errorLimit(1 << 30);
    auto* t = sim_.operator->();
    for (uint32_t i = 0; i < NUM_REQS; ++i) {
      t->core_req_valid[i] = 0;
      t->core_rsp_ready[i] = 0;
    }
    for (uint32_t p = 0; p < MEM_PORTS; ++p) {
      t->mem_req_ready[p] = 0;
      t->mem_rsp_valid[p] = 0;
    }
    t->reset = 1;
    tick_ = sim_.step(tick_, 32);
    t->reset = 0;
  }

  int run(uint32_t phases, uint32_t cycles) {
    for (uint32_t n = 0; n < phases && ok(); ++n) {
      this->phase(n, this->draw(n), cycles);
    }
    std::printf("cycles=%" PRIu64 " loads=%" PRIu64 " stores=%" PRIu64 " atomics=%" PRIu64 " flushes=%" PRIu64
                " fences=%" PRIu64 " mem_reads=%" PRIu64 " mem_writes=%" PRIu64 " bytes_compared=%" PRIu64
                " longest_wait=%" PRIu64 " double_reads=%" PRIu64 " write_under_read=%" PRIu64
                " failures=%" PRIu64 " assertions=%" PRIu64 "\n",
                cycle_, n_load_, n_store_, n_amo_, n_flush_, n_fence_, n_rd_, n_wr_, n_cmp_, worst_,
                dup_reads_, wr_under_rd_, failures_, asserts());
    // a run without its cases tests nothing
    if (ok() && (n_load_ == 0 || n_store_ == 0 || n_rd_ == 0 || n_wr_ == 0 || n_cmp_ == 0 || (AMO_EN && n_amo_ == 0))) {
      this->fail("some traffic class never occurred");
    }
    std::printf("%s\n", ok() ? "PASSED" : "FAILED");
    std::fflush(stdout);
    return ok() ? 0 : 1;
  }

private:
  bool ok() const { return failures_ == 0 && asserts() == 0; }
  static uint64_t asserts() { return Verilated::threadContextp()->errorCount(); }
  uint32_t below(uint32_t n) { return static_cast<uint32_t>(rng_() % n); }
  bool pct(uint32_t p) { return below(100) < p; }
  uint32_t pick(std::initializer_list<uint32_t> l) { return *(l.begin() + below(static_cast<uint32_t>(l.size()))); }

  void fail(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
    if (++failures_ > 20) return;
    va_list a;
    va_start(a, fmt);
    std::printf("FAIL [%" PRIu64 "] ", cycle_);
    std::vprintf(fmt, a);
    std::printf("\n");
    va_end(a);
  }

  Phase draw(uint32_t n) {
    Phase p;
    p.sets        = std::min<uint32_t>(SETS, pick({1, 1, 2, SETS}));
    p.lines       = NUM_WAYS + pick({0, 1, 2, NUM_WAYS, 4 * NUM_WAYS});   // per set
    p.store_pct   = pick({10, 40, 70, 95});
    p.partial_pct = pick({0, 50, 100});
    p.amo_pct     = AMO_EN ? pick({0, 10, 50, 90}) : 0;
    p.issue_pct   = pick({15, 60, 100});
    p.gap         = pick({1, 1, 2, 4, 13, 40});
    p.cap         = pick({1, 2, 4, 32, 1000});
    p.lat_min     = pick({1, 1, 20});
    p.lat_max     = p.lat_min + pick({0, 8, 60, 400});
    p.shuffle     = below(4) != 0;
    p.coupled     = below(2) != 0;
    p.burst_stall = below(3) == 0;
    p.req_stall   = below(3) == 0;            // requests stop for a while, replies go on
    p.slack       = pick({0, 2, 8});          // replies that may wait before a coupled memory takes no request
    p.rsp_ready   = pick({100, 100, 70, 20});
    p.flush_1e5   = (below(3) == 0) ? pick({20, 300}) : 0;
    p.fence_1e5   = (below(3) == 0) ? pick({50, 1000}) : 0;
    // A host flush right behind an atomic whose result still waits for the pipe is
    // left out: the walk does not wait for it; argument [flush] brings it back.
    if (p.amo_pct != 0 && !walk_amo_) p.flush_1e5 = 0;
    if (slack_ >= 0) {    // a next level that takes no request while its replies wait
      p.coupled = true;
      p.slack = static_cast<uint32_t>(slack_);
      p.gap = pick({4, 13, 40});
      p.cap = 1000;
    }
    if (n == 0) {         // the plain case first
      p.gap = 1;
      p.cap = 1000;
      p.rsp_ready = 100;
      p.coupled = p.burst_stall = p.req_stall = false;
      p.flush_1e5 = p.fence_1e5 = 0;
    }
    return p;
  }

  static uint32_t owner(uint64_t addr) {
    uint64_t w = addr / WORD_SIZE;
    return static_cast<uint32_t>((w ^ (w / WORDS_PER_LINE)) % NUM_REQS);
  }

  static uint64_t full() { return (WORD_SIZE == 64) ? ~0ull : ((1ull << (WORD_SIZE % 64)) - 1); }

  void phase(uint32_t n, const Phase& ph, uint32_t cycles) {
    if (verbose_) {
      std::printf("phase %u: sets=%u lines=%u store=%u partial=%u amo=%u issue=%u gap=%u cap=%u lat=%u..%u "
                  "shuffle=%d coupled=%d slack=%u burst=%d reqstall=%d rsp=%u flush=%u fence=%u\n", n, ph.sets, ph.lines, ph.store_pct,
                  ph.partial_pct, ph.amo_pct, ph.issue_pct, ph.gap, ph.cap, ph.lat_min, ph.lat_max, ph.shuffle,
                  ph.coupled, ph.slack, ph.burst_stall, ph.req_stall, ph.rsp_ready, ph.flush_1e5, ph.fence_1e5);
    }
    ph_ = ph;
    // `lines` lines in each of `sets` sets, in every bank or in one
    std::array<std::vector<uint64_t>, NUM_REQS> mine;
    std::vector<uint64_t> all;
    uint64_t base = (0x20000000ull + uint64_t(below(4)) * 0x100000ull) / LINE_SIZE;
    uint32_t banks = (below(2) != 0) ? NUM_BANKS : 1;
    uint32_t s0 = below(SETS);
    for (uint32_t b = 0; b < banks; ++b) {
      for (uint32_t s = 0; s < ph.sets; ++s) {
        for (uint32_t l = 0; l < ph.lines; ++l) {
          uint64_t line = base + (uint64_t(l) * SETS + (s0 + s) % SETS) * NUM_BANKS + b;
          for (uint32_t w = 0; w < WORDS_PER_LINE; ++w) {
            uint64_t a = line * LINE_SIZE + w * WORD_SIZE;
            mine[owner(a)].push_back(a);
            all.push_back(a);
          }
        }
      }
    }
    for (uint32_t c = 0; c < cycles && ok(); ++c) {
      for (uint32_t p = 0; p < NUM_REQS; ++p) {
        if (!slot_[p] && !mine[p].empty() && pct(ph.issue_pct)) this->issue(p, mine[p]);
      }
      this->clock();
    }
    // Half of the phases keep the hard memory while they drain.
    if (slack_ < 0 && below(2) != 0) this->easy_memory();
    ph_.rsp_ready = 100;
    ph_.burst_stall = false;
    this->drain();
    for (uint32_t i = 0; i < 64 && !walk_amo_ && ok(); ++i) this->clock();   // atomics' results reach the arrays
    if (TB_WRITEBACK && ok()) {
      Req f;
      f.flush = true;
      uint32_t p = below(NUM_REQS);
      while (mine[p].empty()) p = (p + 1) % NUM_REQS;
      f.addr = mine[p][below(static_cast<uint32_t>(mine[p].size()))];
      f.byteen = full();
      this->submit(p, f);
      this->drain();
    }
    this->easy_memory();
    for (uint32_t quiet = 0; quiet < 256 && ok(); quiet = mem_active_ ? 0 : quiet + 1) {
      this->clock();      // write-backs still under way
    }
    if (!ok()) return;
    uint32_t bad = 0;
    for (uint64_t a : all) {
      for (uint32_t b = 0; b < WORD_SIZE; ++b, ++n_cmp_) {
        if (mem_[a + b] != model_[a + b] && ++bad <= 4) {
          this->fail("phase %u: memory byte 0x%" PRIx64 " is %02x, expected %02x (port %u's word)",
                     n, a + b, mem_[a + b], model_[a + b], owner(a));
        }
      }
    }
    if (bad != 0) this->fail("phase %u: %u bytes of memory differ from the model", n, bad);
  }

  void easy_memory() {
    ph_.gap = 1;
    ph_.cap = 1000;
    ph_.coupled = false;
    ph_.req_stall = false;
    req_stall_left_ = 0;
  }

  void issue(uint32_t p, const std::vector<uint64_t>& words) {
    uint32_t n = static_cast<uint32_t>(words.size());
    Req r;
    r.addr = words[below((below(4) == 0) ? std::min<uint32_t>(4, n) : n)];   // a few hot words
    for (auto& b : r.data) b = static_cast<uint8_t>(rng_());
    r.byteen = full();
    uint32_t dice = below(100000);
    if (dice < ph_.flush_1e5) {
      r.flush = true;
    } else if (dice < ph_.flush_1e5 + ph_.fence_1e5) {
      r.flush = r.fence = true;
    } else if (pct(ph_.amo_pct)) {
      r.amo  = true;
      r.op   = static_cast<uint8_t>(AMO_ADD + below(CAS_EN ? 8 : 7));
      r.uns  = (r.op == AMO_MIN || r.op == AMO_MAX) && below(2);
      r.size = (XLEN == 64 && WORD_SIZE >= 8 && below(2)) ? 8 : 4;
      r.off  = below(WORD_SIZE / r.size) * r.size;
      r.byteen  = ((r.size == 8) ? 0xffull : 0xfull) << r.off;
      r.operand = rng_();
      std::memcpy(&r.data[r.off], &r.operand, r.size);
      if (r.op == AMO_CAS) {
        // the comparand travels in the other half of the 32-byte sector; half of them match
        std::memcpy(&r.cmp, &model_.block(r.addr)[r.addr % 64 + r.off], r.size);
        if (below(2)) r.cmp ^= 1;
        std::memcpy(&r.data[r.off ^ 16], &r.cmp, r.size);
      }
    } else if (pct(ph_.store_pct)) {
      r.rw = true;
      if (pct(ph_.partial_pct)) {
        do {
          r.byteen = rng_() & rng_() & full();
        } while (r.byteen == 0);
      }
    }
    this->submit(p, r);
  }

  void submit(uint32_t p, Req r) {
    do {
      tag_ = (tag_ + 1) & ((1u << TAG_ID_BITS) - 1);
    } while (pending_[p].count(tag_));
    r.tag = tag_;
    slot_[p] = r;
    slot_since_[p] = cycle_;
  }

  bool busy() const {
    bool b = false;
    for (uint32_t p = 0; p < NUM_REQS; ++p) b |= slot_[p].has_value() || !pending_[p].empty();
    for (uint32_t p = 0; p < MEM_PORTS; ++p) b |= !fills_[p].empty() || cur_[p].has_value();
    return b;
  }

  void drain() {
    while (this->busy() && ok()) this->clock();
  }

  void accept(uint32_t p, const Req& r) {
    worst_ = std::max(worst_, cycle_ - slot_since_[p]);
    this->note(r.flush ? 'f' : r.rw ? 's' : r.amo ? 'a' : 'l', p, r.addr, r.byteen, r.op);
    uint8_t* w = &model_.block(r.addr)[r.addr % 64];
    if (r.rw) {
      ++n_store_;
      for (uint32_t b = 0; b < WORD_SIZE; ++b) {
        if ((r.byteen >> b) & 1) w[b] = r.data[b];
      }
      return;
    }
    Pending q;
    q.req = r;
    q.cycle = cycle_;
    std::memcpy(q.expect.data(), w, WORD_SIZE);
    if (r.amo) {
      ++n_amo_;
      uint64_t a = 0, b = 0, c = 0, v = 0;
      std::memcpy(&a, w + r.off, r.size);
      std::memcpy(&b, &r.operand, r.size);
      std::memcpy(&c, &r.cmp, r.size);
      bool lt = r.uns ? (a < b) : (r.size == 8) ? (int64_t(a) < int64_t(b)) : (int32_t(a) < int32_t(b));
      switch (r.op) {
      case AMO_ADD:  v = a + b; break;
      case AMO_SWAP: v = b; break;
      case AMO_XOR:  v = a ^ b; break;
      case AMO_OR:   v = a | b; break;
      case AMO_AND:  v = a & b; break;
      case AMO_MIN:  v = lt ? a : b; break;
      case AMO_MAX:  v = lt ? b : a; break;
      default:       v = (a == c) ? b : a; break;
      }
      std::memcpy(w + r.off, &v, r.size);
    } else {
      ++(r.fence ? n_fence_ : r.flush ? n_flush_ : n_load_);
    }
    pending_[p].emplace(r.tag, q);
  }

  void respond(uint32_t p, uint32_t tag, const Block& data) {
    auto it = pending_[p].find(tag);
    if (it == pending_[p].end()) {
      this->fail("port %u: response with tag 0x%x that nothing waits for", p, tag);
      return;
    }
    const Pending& q = it->second;
    worst_ = std::max(worst_, cycle_ - q.cycle);
    for (uint32_t b = 0; b < WORD_SIZE; ++b) {
      if (((q.req.byteen >> b) & 1) && data[b] != q.expect[b]) {
        this->fail("port %u %s 0x%" PRIx64 " byte %u: got %02x, expected %02x (accepted at %" PRIu64 ")", p,
                   q.req.amo ? "atomic" : q.req.flush ? "flush" : "load", q.req.addr, b, data[b], q.expect[b], q.cycle);
        std::printf("  op=%u size=%u offset=%u operand=%016" PRIx64 " comparand=%016" PRIx64 "\n", q.req.op, q.req.size,
                    q.req.off, q.req.operand, q.req.cmp);
        this->history(q.req.addr / SECTOR_SIZE);
        break;
      }
    }
    this->note('r', p, q.req.addr, q.cycle);
    pending_[p].erase(it);
  }

  void clock() {
    auto* t = sim_.operator->();
    static const Req idle{};
    if (stall_left_ != 0) {
      --stall_left_;
    } else if (ph_.burst_stall && below(2000) == 0) {
      stall_left_ = 50 + below(1500);
    }
    if (req_stall_left_ != 0) {
      --req_stall_left_;
    } else if (ph_.req_stall && below(500) == 0) {
      req_stall_left_ = 20 + below(600);
    }
    std::array<bool, NUM_REQS> rsp_rdy;
    for (uint32_t i = 0; i < NUM_REQS; ++i) {
      const Req& r = slot_[i] ? *slot_[i] : idle;
      t->core_req_valid[i] = slot_[i].has_value();
      t->core_req_rw[i] = r.rw;
      put(t->core_req_byteen[i], 0, WORD_SIZE, r.byteen);
      put(t->core_req_addr[i], 0, ADDR_BITS - clog2(WORD_SIZE), r.addr / WORD_SIZE);
      std::memset(&t->core_req_attr[i], 0, sizeof(t->core_req_attr[i]));
      put(t->core_req_attr[i], ATTR_FLUSH, 1, r.flush);
      put(t->core_req_attr[i], ATTR_AMO_VALID, 1, r.amo);
      put(t->core_req_attr[i], ATTR_AMO_OP, AMO_OP_BITS, r.op);
      put(t->core_req_attr[i], ATTR_AMO_UNS, 1, r.uns);
      put(t->core_req_attr[i], ATTR_FENCE, 1, r.fence);
      put_bytes(t->core_req_data[i], r.data.data(), WORD_SIZE);
      put(t->core_req_tag[i], 0, TAG_ID_BITS + UUID_BITS, r.tag);
      rsp_rdy[i] = stall_left_ == 0 && pct(ph_.rsp_ready);
      t->core_rsp_ready[i] = rsp_rdy[i];
    }
    uint32_t open = 0;
    for (uint32_t p = 0; p < MEM_PORTS; ++p) {
      open += static_cast<uint32_t>(fills_[p].size()) + cur_[p].has_value();
    }
    for (uint32_t p = 0; p < MEM_PORTS; ++p) {
      if (!cur_[p]) this->pick_fill(p);
      t->mem_rsp_valid[p] = cur_[p].has_value();
      if (cur_[p]) {
        put_bytes(t->mem_rsp_data[p], cur_[p]->data.data(), SECTOR_SIZE);
        put(t->mem_rsp_tag[p], 0, MEM_TAG_BITS, cur_[p]->tag);
      }
      t->mem_req_ready[p] = 0;
    }
    t->eval();
    // The request at a port's head blocks those behind it, a read at the cap too.
    for (uint32_t p = 0; p < MEM_PORTS; ++p) {
      bool rd  = t->mem_req_valid[p] && !t->mem_req_rw[p];
      uint32_t due = cur_[p].has_value();
      for (auto& f : fills_[p]) due += f.ready <= cycle_;
      bool rdy = cycle_ >= next_req_[p] && req_stall_left_ == 0 && !(ph_.coupled && due > ph_.slack) && !(rd && open >= ph_.cap);
      if (rd && rdy) ++open;
      t->mem_req_ready[p] = rdy;
    }
    t->eval();

    bool active = false;
    mem_active_ = false;
    std::array<bool, NUM_REQS> took{};
    for (uint32_t i = 0; i < NUM_REQS; ++i) {
      if (rsp_rdy[i] && t->core_rsp_valid[i]) {
        Block d{};
        get_bytes(t->core_rsp_data[i], d.data(), WORD_SIZE);
        this->respond(i, static_cast<uint32_t>(get(t->core_rsp_tag[i], 0, TAG_ID_BITS)), d);
        active = true;
      }
      if (slot_[i] && t->core_req_ready[i]) {
        took[i] = active = true;
        this->accept(i, *slot_[i]);
      }
    }
    std::array<bool, MEM_PORTS> used{};
    std::vector<std::pair<uint32_t, Fill>> reads;
    for (uint32_t p = 0; p < MEM_PORTS; ++p) {
      used[p] = cur_[p] && t->mem_rsp_ready[p];
      if (!(t->mem_req_valid[p] && t->mem_req_ready[p])) continue;
      active = mem_active_ = true;
      next_req_[p] = cycle_ + ((ph_.gap > 1) ? 1 + below(2 * ph_.gap - 1) : 1);
      uint64_t sector = get(t->mem_req_addr[p], 0, ADDR_BITS - clog2(SECTOR_SIZE));
      Block& m = mem_.block(sector * SECTOR_SIZE);
      this->note(t->mem_req_rw[p] ? 'W' : 'R', p, sector * SECTOR_SIZE,
                 t->mem_req_rw[p] ? get(t->mem_req_byteen[p], 0, SECTOR_SIZE) : 0);
      if (t->mem_req_rw[p]) {
        ++n_wr_;
        if (reading_.count(sector)) {
          ++wr_under_rd_;
          if (TB_WRITEBACK) {
            this->fail("write-back of sector 0x%" PRIx64 " while it is being read", sector);
            this->history(sector);
          }
        }
        uint64_t be = get(t->mem_req_byteen[p], 0, SECTOR_SIZE);
        Block d;
        get_bytes(t->mem_req_data[p], d.data(), SECTOR_SIZE);
        for (uint32_t b = 0; b < SECTOR_SIZE; ++b) {
          if ((be >> b) & 1) m[b] = d[b];
        }
      } else {
        ++n_rd_;
        if (!reading_.insert(sector).second) {
          ++dup_reads_;
          if (TB_WRITEBACK) {
            this->fail("second read of sector 0x%" PRIx64 " while the first is open", sector);
            this->history(sector);
          }
        }
        Fill f;
        f.tag = get(t->mem_req_tag[p], 0, MEM_TAG_BITS);
        f.sector = sector;
        f.ready = cycle_ + ph_.lat_min + below(ph_.lat_max - ph_.lat_min + 1);
        f.data = m;
        reads.emplace_back(p, f);
      }
    }
    tick_ = sim_.step(tick_, 2);
    ++cycle_;
    for (uint32_t i = 0; i < NUM_REQS; ++i) {
      if (took[i]) slot_[i].reset();
    }
    for (uint32_t p = 0; p < MEM_PORTS; ++p) {
      if (used[p]) {
        this->note('F', p, cur_[p]->sector * SECTOR_SIZE, 0);
        reading_.erase(cur_[p]->sector);
        cur_[p].reset();
        active = true;
      }
    }
    for (auto& r : reads) fills_[r.first].push_back(r.second);
    if (asserts() != 0) this->fail("RTL assertion");

    for (uint32_t i = 0; i < NUM_REQS; ++i) {
      if (slot_[i] && cycle_ - slot_since_[i] > 200000) {
        this->fail("port %u: request not accepted for 200000 cycles", i);
      }
    }
    idle_ = (active || !this->busy()) ? 0 : idle_ + 1;
    if (idle_ > 20000) {
      this->fail("no progress for 20000 cycles (circular wait)");
      for (uint32_t i = 0; i < NUM_REQS; ++i) {
        std::printf("  port %u: request waiting=%d, responses waiting=%zu\n", i, slot_[i].has_value(), pending_[i].size());
      }
      for (uint32_t p = 0; p < MEM_PORTS; ++p) {
        std::printf("  memory port %u: replies queued=%zu, offered=%d, taken=%d, request valid=%d rw=%d\n", p,
                    fills_[p].size(), cur_[p].has_value(), t->mem_rsp_ready[p], t->mem_req_valid[p], t->mem_req_rw[p]);
      }
    }
  }

  // The last events of a sector's line, for a failure report.
  void note(char what, uint32_t port, uint64_t addr, uint64_t info, uint32_t op = 0) {
    trace_[n_trace_++ % trace_.size()] = {cycle_, what, port, op, addr, info};
  }
  void history(uint64_t sector) {
    uint64_t line = sector * SECTOR_SIZE / LINE_SIZE, sets = uint64_t(SETS) * NUM_BANKS;
    std::printf("  (l/s/a/f: request accepted, r: response, R/W: memory read/write, F: fill taken)\n");
    for (uint64_t i = n_trace_ - std::min<uint64_t>(n_trace_, trace_.size()); i < n_trace_; ++i) {
      const Event& e = trace_[i % trace_.size()];
      uint64_t l = e.addr / LINE_SIZE;
      if (e.what == 'f' || (l % sets) == (line % sets)) {
        std::printf("  [%" PRIu64 "] %c port %u addr 0x%" PRIx64 "%s %016" PRIx64 " op %u\n", e.cycle, e.what, e.port,
                    e.addr, (l == line) ? " *" : "", e.info, e.op);
      }
    }
  }

  void pick_fill(uint32_t p) {
    std::vector<size_t> ready;
    for (size_t i = 0; i < fills_[p].size(); ++i) {
      if (fills_[p][i].ready <= cycle_) ready.push_back(i);
      if (!ph_.shuffle) break;
    }
    if (ready.empty()) return;
    size_t i = ready[below(static_cast<uint32_t>(ready.size()))];
    cur_[p] = fills_[p][i];
    fills_[p].erase(fills_[p].begin() + i);
  }

  vl_simulator<VVX_cache_top> sim_;
  std::mt19937_64 rng_;
  bool verbose_;
  int  slack_;
  bool walk_amo_;
  Phase ph_{};
  Mem mem_, model_;
  std::array<std::optional<Req>, NUM_REQS> slot_;
  std::array<uint64_t, NUM_REQS> slot_since_{};
  std::array<std::unordered_map<uint32_t, Pending>, NUM_REQS> pending_;
  std::array<std::vector<Fill>, MEM_PORTS> fills_;
  std::array<std::optional<Fill>, MEM_PORTS> cur_;
  std::array<uint64_t, MEM_PORTS> next_req_{};
  std::unordered_set<uint64_t> reading_;
  struct Event {
    uint64_t cycle;
    char     what;
    uint32_t port, op;
    uint64_t addr, info;
  };
  std::array<Event, 512> trace_{};
  uint64_t n_trace_ = 0;
  uint64_t tick_ = 0, cycle_ = 0, idle_ = 0, worst_ = 0, failures_ = 0;
  uint64_t n_load_ = 0, n_store_ = 0, n_amo_ = 0, n_flush_ = 0, n_fence_ = 0, n_rd_ = 0, n_wr_ = 0, n_cmp_ = 0;
  uint64_t dup_reads_ = 0, wr_under_rd_ = 0;
  uint32_t tag_ = 0, stall_left_ = 0, req_stall_left_ = 0;
  bool mem_active_ = false;
};

// Arguments: [seeds] [first seed] [phases] [cycles per phase] [verbose] [slack+1] [flush]
// slack+1 (not 0): every phase runs against a next level that takes no request while
// more than `slack` replies wait. flush: host flushes also beside atomics.
int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  auto arg = [&](int i, uint64_t def) { return (argc > i) ? std::strtoull(argv[i], nullptr, 0) : def; };
  uint64_t seeds = arg(1, 4), first = arg(2, 1), phases = arg(3, 40), cycles = arg(4, 4000), verbose = arg(5, 0);
  for (uint64_t s = first; s < first + seeds; ++s) {
    std::printf("seed %" PRIu64 ": reqs=%u banks=%u sets=%u ways=%u line=%u word=%u mshr=%u latency=%u writeback=%u amo=%u\n",
                s, NUM_REQS, NUM_BANKS, SETS, NUM_WAYS, LINE_SIZE, WORD_SIZE, TB_MSHR_SIZE, TB_LATENCY, TB_WRITEBACK, AMO_EN);
    Bench b(s, verbose != 0, static_cast<int>(arg(6, 0)) - 1, arg(7, 0) != 0);
    if (b.run(static_cast<uint32_t>(phases), static_cast<uint32_t>(cycles)) != 0) return 1;
  }
  return 0;
}
