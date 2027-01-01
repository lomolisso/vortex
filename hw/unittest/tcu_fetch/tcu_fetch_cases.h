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

// Scenarios and checks of the WGMMA operand reader, for the RTL bench
// (hw/unittest/tcu_fetch: VX_tcu_fetch and SimX's TcuFetch cycle by cycle on
// the same inputs) and for SimX alone (tests/unittest/tcu_fetch).
//
// A stream of operations is read from a random shared memory. When a micro-op
// leaves, its step is checked against the order of the specification and every
// operand word of the four blocks against the element addresses of the
// descriptor golden. Every piece must have been read exactly once.
//
//   layout  the 8 chunks of a piece lie in 8 columns, for every layout, start
//           and slot base: one access per piece is always enough
//   rate    operations back to back, for every reply latency from 1 to 8 cycles:
//           cycles per operation and row reads
//   random  descriptors, types, sizes, latency, back-pressure on both sides,
//           pauses between operations and new memory contents

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "VX_config.h"
#include "tcu_desc_ref.h"

namespace tcu_fetch_cases {

using namespace vortex;

constexpr uint32_t NB        = VX_CFG_NUM_TCU_BLOCKS;
constexpr uint32_t LMEM_LOG  = VX_CFG_LMEM_LOG_SIZE;
constexpr uint32_t LMEM_SIZE = 1u << LMEM_LOG;
constexpr uint32_t COLS      = 8;
constexpr uint32_t ROW_BYTES = 16 * COLS;

static_assert(NB == 4, "a warpgroup is one warp per block");

struct Instr {
  uint64_t da = 0, db = 0;
  bool     e16 = true, packed = false;
  uint32_t lg_n = 5;                    // accumulator registers
  uint32_t base = 0;
  uint32_t pause = 0;                   // cycles it comes later than it could
  uint32_t groups() const { return (1u << lg_n) / (packed ? 2 : 4); }
  uint32_t uops() const { return 2 * 4 * groups(); }
  uint32_t pieces() const { return 2 * (2 * NB + groups()); }
};

struct Step {
  uint32_t k = 0, j = 0, h = 0, e = 0;
  bool operator==(const Step& o) const { return k == o.k && j == o.j && h == o.h && e == o.e; }
};

// The micro-op order: k-step, column group, and within a group the register
// halves of a packed accumulator last, so that no two micro-ops in a row write
// the same register.
inline std::vector<Step> make_steps(const Instr& i) {
  std::vector<Step> v;
  for (uint32_t k = 0; k < 2; ++k)
    for (uint32_t j = 0; j < i.groups(); ++j)
      for (uint32_t x = 0; x < 2; ++x)
        for (uint32_t y = 0; y < 2; ++y)
          v.push_back(i.packed ? Step{k, j, y, x} : Step{k, j, x, y});
  return v;
}

struct Inputs {
  bool    start_valid = false;
  Instr   start;
  bool    req_ready = true;
  bool    rsp_valid = false;
  uint8_t rsp_data[ROW_BYTES] = {};
};

struct Req {
  bool     valid = false;
  bool     is_b = false;
  uint32_t block = 0, slot = 0;
  uint32_t col[COLS] = {};   // of each chunk
  uint32_t row[COLS] = {};   // of each column
  uint64_t tag = 0;          // the engine's own
  bool same(const Req& o) const {
    return valid == o.valid && (!valid || (is_b == o.is_b && block == o.block && slot == o.slot
        && !std::memcmp(col, o.col, sizeof(col)) && !std::memcmp(row, o.row, sizeof(row))));
  }
};

struct Outputs {
  bool     start_ready = false;
  bool     ready = false;
  Step     step;
  bool     last = false;
  uint32_t a[NB][32] = {};   // [4 * row + word]
  uint32_t b[NB][16] = {};   // [4 * lane column + word]
  Req      req;
  bool same(const Outputs& o) const {
    return start_ready == o.start_ready && ready == o.ready && req.same(o.req);
  }
};

// One model of the reader. eval() is a cycle's combinational outputs; clock()
// ends the cycle, with whether the micro-op left and the operation was taken.
struct Engine {
  virtual ~Engine() = default;
  virtual const char* name() const = 0;
  virtual void eval(const Inputs& in, uint64_t rsp_tag, Outputs& out) = 0;
  virtual void clock(bool fire, bool start) = 0;
};

struct Run {
  std::vector<Instr> prog;
  uint32_t lat_min = 2, lat_max = 2;
  bool     random = false;              // back-pressure on both sides
};

struct Result {
  std::vector<uint64_t> done;           // cycle each operation's last micro-op left
  uint64_t reads = 0;
  uint32_t in_flight = 0;               // most reads waiting for their reply
};

class Bench {
public:
  Bench(std::vector<Engine*> engines, uint64_t seed) : engines_(std::move(engines)), rng_(seed), lmem_(LMEM_SIZE) {
    this->fill_lmem();
  }

  int run_all(uint32_t phases) {
    this->layouts();
    this->rates();
    this->random(phases);
    this->finish();
    std::printf("%s (%lu checks, %lu errors, %lu cycles, %lu micro-ops, %lu words)\n", errors_ ? "FAILED!" : "PASSED!",
                (unsigned long)checks_, (unsigned long)errors_, (unsigned long)cycle_, (unsigned long)fires_,
                (unsigned long)words_);
    return errors_ ? 1 : 0;
  }

private:
  uint32_t rnd(uint32_t n) { return uint32_t(rng_() % n); }

  void fill_lmem() {
    for (auto& b : lmem_) b = uint8_t(rng_());
  }

  void expect(bool ok, const std::string& what) {
    ++checks_;
    if (ok) return;
    if (errors_++ < 20)
      std::printf("ERROR: %s\n", what.c_str());
  }

  // ---- golden ----

  // Negative controls: deliberately wrong goldens that must disagree with the
  // operands somewhere, so a check that compares nothing cannot pass.
  enum { NEG_NONE = 0, NEG_NO_SWIZZLE, NEG_NO_BASE, NEG_MAJOR, NEG_ROW, NEG_COUNT };

  static uint32_t elem(uint64_t desc, uint32_t base, uint32_t esize, uint32_t mn, uint32_t k, int neg) {
    bool major = tcu_desc_ref::is_mn_major(desc);
    if (neg == NEG_MAJOR) major = !major;
    if (neg == NEG_ROW) mn ^= 1;
    if (neg == NEG_NO_BASE) base = 0;
    const uint32_t rel = (neg == NEG_NO_SWIZZLE)
        ? tcu_desc_ref::linear_addr(tcu_desc_ref::decode(desc), major, esize, mn, k)
        : tcu_desc_ref::operand_addr(desc, major, esize, mn, k);
    return (base + rel) & (LMEM_SIZE - 1);
  }

  uint32_t golden(uint64_t desc, uint32_t base, bool e16, uint32_t mn, uint32_t kstep, uint32_t kw, int neg = NEG_NONE) const {
    const uint32_t esize = e16 ? 2 : 1, per = 4 / esize;
    uint32_t w = 0;
    for (uint32_t t = 0; t < per; ++t) {
      const uint32_t a = elem(desc, base, esize, mn, (kstep * 4 + kw) * per + t, neg);
      for (uint32_t i = 0; i < esize; ++i)
        w |= uint32_t(lmem_[(a + i) & (LMEM_SIZE - 1)]) << (8 * (t * esize + i));
    }
    return w;
  }

  void check_word(const Engine& e, char op, uint32_t b, uint64_t desc, uint32_t base, bool e16, uint32_t mn,
                  uint32_t kstep, uint32_t kw, uint32_t got) {
    const uint32_t exp = this->golden(desc, base, e16, mn, kstep, kw);
    ++words_;
    if (got != exp) {
      char msg[256];
      std::snprintf(msg, sizeof(msg), "%s: %c of block %u, line %u, k-step %u, word %u: got %08x, expected %08x (desc %016llx, base %x)",
                    e.name(), op, b, mn, kstep, kw, got, exp, (unsigned long long)desc, base);
      this->expect(false, msg);
    }
    if (&e != engines_.front())
      return;
    for (int n = 1; n < NEG_COUNT; ++n) {
      if ((n == NEG_MAJOR && !e16) || (n == NEG_NO_SWIZZLE && (desc >> 62) == 0))
        continue;
      neg_[n] += this->golden(desc, base, e16, mn, kstep, kw, n) != got;
    }
  }

  // ---- the clock loop ----

  struct Reply { uint64_t at; uint8_t data[ROW_BYTES]; std::vector<uint64_t> tags; };

  Result run(const Run& r) {
    Result res;
    std::deque<Reply> replies;
    std::vector<Outputs> out(engines_.size());
    const uint64_t t0 = cycle_;
    uint64_t last_fire = cycle_, last_at = 0;
    size_t   next = 0, cur = 0, ui = 0;
    uint32_t pause = r.prog.front().pause;
    auto steps = make_steps(r.prog.front());

    for (; cur < r.prog.size() || !replies.empty(); ++cycle_) {
      if (cycle_ - last_fire > 20000) {
        this->expect(false, "no micro-op left for 20000 cycles");
        std::exit(1);
      }
      Inputs in;
      in.start_valid = next < r.prog.size() && pause == 0;
      if (in.start_valid) in.start = r.prog[next];
      else if (pause > 0) --pause;
      in.req_ready = !r.random || this->rnd(4) != 0;
      in.rsp_valid = !replies.empty() && replies.front().at <= cycle_;
      if (in.rsp_valid)
        std::memcpy(in.rsp_data, replies.front().data, ROW_BYTES);
      else
        for (auto& d : in.rsp_data) d = 0xa5;

      for (size_t e = 0; e < engines_.size(); ++e) {
        out[e] = Outputs{};
        engines_[e]->eval(in, in.rsp_valid ? replies.front().tags[e] : 0, out[e]);
      }
      if (in.rsp_valid)
        replies.pop_front();

      const auto& ref = out.front();
      for (size_t e = 1; e < engines_.size(); ++e) {
        ++checks_;
        if (!ref.same(out[e])) {
          this->diverged(ref, out[e], *engines_[e], cycle_ - t0);
          std::exit(1);
        }
      }

      if (ref.req.valid && in.req_ready) {
        Reply p;
        p.at = std::max(cycle_ + r.lat_min + this->rnd(r.lat_max - r.lat_min + 1), last_at + 1);
        last_at = p.at;
        for (uint32_t c = 0; c < COLS; ++c)
          std::memcpy(p.data + 16 * c, &lmem_[ref.req.row[c] * ROW_BYTES + 16 * c], 16);
        for (auto& o : out) p.tags.push_back(o.req.tag);
        replies.push_back(p);
        ++res.reads;
        res.in_flight = std::max<uint32_t>(res.in_flight, uint32_t(replies.size()));
      }

      if (ref.ready && cur == r.prog.size()) {
        this->expect(false, "a micro-op after the last operation");
        std::exit(1);
      }
      const bool fire = ref.ready && !(r.random && this->rnd(8) == 0);
      const bool start = in.start_valid && ref.start_ready;
      if (fire) {
        ++fires_;
        last_fire = cycle_;
        const auto& i = r.prog[cur];
        const auto& s = steps[ui];
        for (size_t e = 0; e < engines_.size(); ++e) {
          this->expect(out[e].step == s && out[e].last == (ui + 1 == steps.size()),
                       std::string(engines_[e]->name()) + ": micro-op " + std::to_string(ui) + " has the wrong step");
          for (uint32_t b = 0; b < NB; ++b) {
            for (uint32_t kw = 0; kw < 4; ++kw) {
              for (uint32_t l = 0; l < 8; ++l)
                this->check_word(*engines_[e], 'A', b, i.da, i.base, i.e16, 16 * b + 8 * s.h + l, s.k, kw, out[e].a[b][4 * l + kw]);
              for (uint32_t q = 0; q < 4; ++q)
                this->check_word(*engines_[e], 'B', b, i.db, i.base, i.e16, 8 * s.j + 2 * q + s.e, s.k, kw, out[e].b[b][4 * q + kw]);
            }
          }
        }
        this->cover('A', i.da, i.e16);
        this->cover('B', i.db, i.e16);
        if (++ui == steps.size()) {
          res.done.push_back(cycle_ - t0);
          ui = 0;
          if (++cur < r.prog.size()) steps = make_steps(r.prog[cur]);
        }
      }
      if (start && ++next < r.prog.size())
        pause = r.prog[next].pause;
      for (auto* e : engines_)
        e->clock(fire, start);
    }
    uint64_t pieces = 0;
    for (auto& i : r.prog) pieces += i.pieces();
    this->expect(res.reads == pieces, std::to_string(res.reads) + " row reads for " + std::to_string(pieces) + " pieces");
    return res;
  }

  void diverged(const Outputs& a, const Outputs& b, const Engine& eb, uint64_t t) {
    this->expect(false, std::string(engines_.front()->name()) + " and " + eb.name() + " differ in cycle " + std::to_string(t) + " of the run");
    for (auto* o : {&a, &b}) {
      std::printf("  start ready %d, ready %d, request %d: %c%u of block %u, columns", o->start_ready, o->ready,
                  o->req.valid, o->req.is_b ? 'b' : 'a', o->req.slot, o->req.block);
      for (auto c : o->req.col) std::printf(" %u", c);
      std::printf(", rows");
      for (auto c : o->req.row) std::printf(" %x", c);
      std::printf("\n");
    }
  }

  // ---- scenarios ----

  // A piece's chunks take all 8 columns in every layout a descriptor can
  // name. The columns depend on the address bits below 1 KB only.
  void layouts() {
    uint64_t bad = 0, n = 0;
    for (uint32_t layout = 0; layout < 4; ++layout)
      for (uint32_t mn = 0; mn < 2; ++mn)
        for (uint32_t start = 0; start < 2048; start += 16)
          for (uint32_t base = 0; base < ROW_BYTES; base += 16) {
            const uint64_t d = tcu_desc_ref::encode(start, 0, 0, layout, mn != 0);
            uint32_t cols = 0;
            for (uint32_t c = 0; c < COLS; ++c)
              cols |= 1u << (((base + tcu_desc_ref::chunk_addr(d, mn != 0, 2, c, 0)) / 16) % COLS);
            ++n;
            bad += cols != (1u << COLS) - 1;
          }
    std::printf("layout: %lu pieces, %lu that need more than one access\n", (unsigned long)n, (unsigned long)bad);
    this->expect(bad == 0, "a layout needs more than one access per piece");
  }

  // Canonical 128-byte swizzled K-major operands, a new pair per operation. The
  // read port gives one piece per cycle and the datapath takes one micro-op per
  // cycle: the longer of the two is the time of an operation.
  void rates() {
    constexpr uint32_t N = 24, WARM = 8;
    for (uint32_t lg_n = 3; lg_n <= 5; ++lg_n) {
      for (int packed = 0; packed < 2; ++packed) {
        Run r;
        for (uint32_t i = 0; i < N; ++i) {
          Instr x;
          x.packed = packed;
          x.lg_n = lg_n;
          x.base = 0x10000;
          x.da = tcu_desc_ref::encode(16 * (i % 4), 0, 1024, tcu_desc_ref::LAYOUT_128B);
          x.db = tcu_desc_ref::encode(0x8000 + 16 * (i % 4), 0, 1024, tcu_desc_ref::LAYOUT_128B);
          r.prog.push_back(x);
        }
        const auto& op = r.prog.front();
        const uint32_t least = std::max(op.uops(), op.pieces());
        const std::string type = std::string(packed ? "f16" : "f32") + " with " + std::to_string(1u << lg_n) + " registers";
        std::printf("rate: %s, %u micro-ops, %u pieces:", type.c_str(), op.uops(), op.pieces());
        for (uint32_t lat = 1; lat <= 8; ++lat) {
          r.lat_min = r.lat_max = lat;
          const auto res = this->run(r);
          const double t = double(res.done.at(N - 1) - res.done.at(WARM)) / (N - 1 - WARM);
          std::printf(" %.1f", t);
          const std::string what = type + ", latency " + std::to_string(lat);
          this->expect(t <= least, what + ": " + std::to_string(t) + " cycles per operation");
          if (lat == 8)
            this->expect(res.in_flight >= 4, what + ": only " + std::to_string(res.in_flight) + " reads in flight");
        }
        std::printf(" cycles at latency 1-8\n");
      }
    }
  }

  // A random descriptor; half the strides are canonical, the rest anywhere in
  // the 14-bit field.
  uint64_t rand_desc(bool mn) {
    const uint32_t layout = this->rnd(4), w = tcu_desc_ref::swizzle_chunks(layout);
    uint32_t lbo = this->rnd(1u << 14) * 16, sbo = this->rnd(1u << 14) * 16;
    if (this->rnd(2)) {
      sbo = 128 * w * (1 + this->rnd(4));
      lbo = mn ? 128 * w * (1 + this->rnd(8)) : 128 * (1 + this->rnd(32));
    }
    return tcu_desc_ref::encode(this->rnd(1u << 14) * 16, lbo, sbo, layout, mn);
  }

  void random(uint32_t phases) {
    uint64_t reads = 0;
    for (uint32_t p = 0; p < phases && errors_ == 0; ++p) {
      Run r;
      r.random = true;
      r.lat_max = 1 + this->rnd(8);
      r.lat_min = 1 + this->rnd(r.lat_max);
      const uint32_t pauses = this->rnd(3);
      for (uint32_t n = 10 + this->rnd(20); n > 0; --n) {
        Instr i;
        i.e16 = this->rnd(4) != 0;
        i.packed = i.e16 && this->rnd(2);
        i.lg_n = 3 + this->rnd(3);
        i.base = this->rnd(4) ? this->rnd(LMEM_SIZE >> 10) << 10 : this->rnd(LMEM_SIZE >> 4) << 4;
        i.da = this->rand_desc(i.e16 && this->rnd(2));
        i.db = this->rand_desc(i.e16 && this->rnd(2));
        if (pauses != 0 && this->rnd(2)) i.pause = this->rnd(pauses == 1 ? 8 : 300);
        r.prog.push_back(i);
      }
      reads += this->run(r).reads;
      this->fill_lmem();
    }
    std::printf("random: %u phases, %lu row reads\n", phases, (unsigned long)reads);
  }

  void cover(char op, uint64_t desc, bool e16) {
    char key[32];
    std::snprintf(key, sizeof(key), "%c-L%d-%s-e%d", op, int(desc >> 62), tcu_desc_ref::is_mn_major(desc) ? "mn" : "k", e16 ? 16 : 8);
    ++cover_[key];
  }

  void finish() {
    for (char op : {'A', 'B'})
      for (int l = 0; l < 4; ++l)
        for (const char* t : {"k-e16", "k-e8", "mn-e16"}) {
          const std::string key = std::string(1, op) + "-L" + std::to_string(l) + "-" + t;
          this->expect(cover_[key] != 0, "coverage: " + key + " not exercised");
        }
    static const char* const name[NEG_COUNT] = {"", "swizzle dropped", "slot base dropped", "major flipped", "line off by one"};
    for (int n = 1; n < NEG_COUNT; ++n)
      this->expect(neg_[n] != 0, std::string("negative control never caught: ") + name[n]);
  }

  std::vector<Engine*> engines_;
  std::mt19937_64      rng_;
  std::vector<uint8_t> lmem_;
  std::map<std::string, uint64_t> cover_;
  uint64_t neg_[NEG_COUNT] = {};
  uint64_t cycle_ = 0, fires_ = 0, words_ = 0, checks_ = 0, errors_ = 0;
};

inline int main_args(int argc, char** argv, std::vector<Engine*> engines) {
  uint64_t seed = 1;
  uint32_t phases = 60;
  for (int i = 1; i < argc; ++i) {
    if (!std::strncmp(argv[i], "--seed=", 7)) seed = std::strtoull(argv[i] + 7, nullptr, 0);
    else if (!std::strncmp(argv[i], "--phases=", 9)) phases = std::strtoul(argv[i] + 9, nullptr, 0);
  }
  std::printf("tcu_fetch: seed %lu, models:", (unsigned long)seed);
  for (auto* e : engines) std::printf(" %s", e->name());
  std::printf("\n");
  return Bench(std::move(engines), seed).run_all(phases);
}

} // namespace tcu_fetch_cases
