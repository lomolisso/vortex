// Copyright © 2019-2026
// Licensed under the Apache License, Version 2.0; see LICENSE.

// The multiply-add units of VX_fpu_std (F32 and F64) with operands aimed at the
// 53x53 significand product: long carries, all-ones operands, factors whose product
// lies next to a power of two, and addends that cancel the rounded product, so that
// the product's low half is the result. Two references, no softfloat: an exact sum in
// 4480 bits rounded once (all five modes), and the host's own instructions with their
// flags (the four modes it has). Formats and operations alternate back to back, with
// bubbles and stalls; order, stability under a stall and one operation per cycle are
// checked too.
#include "VVX_fpu_std.h"
#include "vl_simulator.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <immintrin.h>

static uint64_t timestamp = 0;
double sc_time_stamp() { return timestamp; }

namespace {
typedef unsigned __int128 u128;
std::mt19937_64 rng(20261230);
uint64_t R() { return rng(); }
uint32_t R(uint32_t n) { return uint32_t(rng() % n); }

enum { RNE, RTZ, RDN, RUP, RMM };
enum { NV = 16, OF = 4, UF = 2, NX = 1 };
enum K { ADD, SUB, MUL, MADD, MSUB, NMADD, NMSUB, NK };
const char* kName[] = {"add", "sub", "mul", "madd", "msub", "nmadd", "nmsub"};

struct Fmt { int e, m; uint64_t man() const { return (1ull << m) - 1; } int top() const { return (1 << e) - 1; }
             int bias() const { return top() >> 1; } uint64_t sign() const { return 1ull << (e + m); }
             uint64_t inf() const { return uint64_t(top()) << m; } uint64_t nan() const { return inf() | 1ull << (m - 1); } };
const Fmt F[2] = {{8, 23}, {11, 52}};
struct Res { uint64_t v; uint32_t ff; };
struct Req { K k; bool d; int rm; uint64_t a, b, c; };

// ---- exact reference: an integer count of 2^-ORG
constexpr int LIMBS = 70, ORG = 2148;
struct Big {
  uint64_t w[LIMBS] = {};
  void set(u128 x, int sh) {
    int q = sh >> 6, r = sh & 63;
    w[q] = uint64_t(x) << r;
    w[q + 1] = r ? uint64_t(x >> (64 - r)) : uint64_t(x >> 64);
    w[q + 2] = r ? uint64_t(x >> 64) >> (64 - r) : 0;
  }
  void add(const Big& o) { u128 c = 0; for (int i = 0; i < LIMBS; ++i) { c += u128(w[i]) + o.w[i]; w[i] = uint64_t(c); c >>= 64; } }
  bool below(const Big& o) const { for (int i = LIMBS; i--;) if (w[i] != o.w[i]) return w[i] < o.w[i]; return false; }
  void sub(const Big& o) { uint64_t br = 0; for (int i = 0; i < LIMBS; ++i) { u128 t = u128(w[i]) - o.w[i] - br; w[i] = uint64_t(t); br = uint64_t(t >> 64) & 1; } }
  int msb() const { for (int i = LIMBS; i--;) if (w[i]) return 64 * i + 63 - __builtin_clzll(w[i]); return -1; }
  uint64_t from(int bit) const {                                     // the value above a bit; the caller knows it is short
    int q = bit >> 6, r = bit & 63;
    return r ? w[q] >> r | (q + 1 < LIMBS ? w[q + 1] << (64 - r) : 0) : w[q];
  }
  bool bit(int i) const { return i >= 0 && (w[i >> 6] >> (i & 63) & 1); }
  bool any_below(int bit) const {
    for (int i = 0; i < bit >> 6; ++i) if (w[i]) return true;
    return bit > 0 && (bit & 63) && (w[bit >> 6] << (64 - (bit & 63)));
  }
};
bool up(const Big& x, int lsb, bool odd, bool neg, int rm) {         // round away at this last place?
  bool half = x.bit(lsb - 1), low = lsb > 0 && x.any_below(lsb - 1);
  switch (rm) {
  case RNE: return half && (low || odd);
  case RDN: return (half || low) && neg;
  case RUP: return (half || low) && !neg;
  case RMM: return half;
  default: return false;
  }
}
Res round(const Big& x, bool neg, const Fmt& f, int rm) {
  int t = x.msb(), least = ORG - f.bias() + 1;                       // position of the least normal
  int lsb = std::max(t, least) - f.m;
  uint64_t q = t < lsb ? 0 : x.from(lsb) & (2 * f.man() + 1);
  bool inexact = lsb > 0 && x.any_below(lsb);
  q += up(x, lsb, q & 1, neg, rm);
  uint64_t s = neg ? f.sign() : 0;
  int e = q >> f.m ? lsb + f.m - ORG + f.bias() : 0;
  if (q >> (f.m + 1)) { q >>= 1; ++e; }
  if (e >= f.top()) {
    bool inf = rm == RNE || rm == RMM || (rm == RUP && !neg) || (rm == RDN && neg);
    return {s | (inf ? f.inf() : f.inf() - 1), OF | NX};
  }
  bool tiny = t < least;                                             // after rounding, with an unbounded exponent
  if (t == least - 1) {
    int l = t - f.m;
    uint64_t p = (l < 0 ? x.from(0) << -l : x.from(l)) & (2 * f.man() + 1);
    if ((p + up(x, l, p & 1, neg, rm)) >> (f.m + 1)) tiny = false;
  }
  return {s | uint64_t(e) << f.m | (q & f.man()), uint32_t((inexact ? NX : 0) | (inexact && tiny ? UF : 0))};
}
struct Un { bool s, zero, inf, nan, snan; uint64_t m; int e; };      // value m * 2^(e - ORG/2)
Un unpack(uint64_t x, const Fmt& f) {
  int e = int(x >> f.m) & f.top(); uint64_t m = x & f.man();
  bool n = e == f.top();
  return {bool(x & f.sign()), !e && !m, n && !m, n && m, n && m && !(m >> (f.m - 1)), e ? m | 1ull << f.m : m, (e ? e : 1) - f.bias() - f.m + ORG / 2};
}
Res exact(const Req& q) {
  const Fmt& f = F[q.d];
  uint64_t bv = q.b, cv = q.c;
  if (q.k <= SUB) { cv = q.b; bv = uint64_t(f.bias()) << f.m; }
  if (q.k == MUL) cv = (q.a ^ q.b) & f.sign();
  Un a = unpack(q.a, f), b = unpack(bv, f), c = unpack(cv, f);
  bool sp = a.s ^ b.s ^ (q.k == NMADD || q.k == NMSUB), sc = c.s ^ (q.k == SUB || q.k == MSUB || q.k == NMADD);
  bool pinf = a.inf || b.inf, inv = (a.inf && b.zero) || (a.zero && b.inf);
  if (a.nan || b.nan || c.nan || inv) return {f.nan(), uint32_t(a.snan || b.snan || c.snan || inv ? NV : 0)};
  if (pinf && c.inf && sp != sc) return {f.nan(), NV};
  if (pinf || c.inf) return {f.inf() | ((pinf ? sp : sc) ? f.sign() : 0), 0};
  Big p, z;
  if (!a.zero && !b.zero) p.set(u128(a.m) * b.m, a.e + b.e);
  if (!c.zero) z.set(c.m, c.e + ORG / 2);
  bool s = sp;
  if (sp == sc) p.add(z);
  else if (p.below(z)) { z.sub(p); p = z; s = sc; }
  else p.sub(z);
  if (p.msb() < 0) return {(sp == sc ? sp : q.rm == RDN) ? f.sign() : 0, 0};
  return round(p, s, f, q.rm);
}

// ---- the host
__m128 vec(uint64_t v) { return _mm_castsi128_ps(_mm_cvtsi64_si128(int64_t(v))); }
#define X86(insn) __asm__ volatile("ldmxcsr %1\n\t" insn "\n\tstmxcsr %1\n\tldmxcsr %4" : "+x"(a), "+m"(c) : "x"(b), "x"(z), "m"(d)); break
#define BOTH(s, x) case 2 * s: X86(x "ss " ARGS); case 2 * s + 1: X86(x "sd " ARGS)
Res host(K k, bool dbl, uint64_t av, uint64_t bv, uint64_t cv, int rm) {
  static const uint32_t rc[] = {0, 3, 1, 2};
  const Fmt& f = F[dbl];
  __m128 a = vec(av), b = vec(bv), z = vec(cv);
  uint32_t c = 0x1f80 | rc[rm] << 13, d = 0x1f80;
  switch (2 * k + dbl) {
#define ARGS "%2, %0, %0"
  BOTH(ADD, "vadd"); BOTH(SUB, "vsub"); BOTH(MUL, "vmul");
#undef ARGS
#define ARGS "%3, %2, %0"                                            // a = +-(a * b) +- z
  BOTH(MADD, "vfmadd213"); BOTH(MSUB, "vfmsub213"); BOTH(NMADD, "vfnmsub213"); BOTH(NMSUB, "vfnmadd213");
#undef ARGS
  }
  uint64_t v = uint64_t(_mm_cvtsi128_si64(_mm_castps_si128(a))) & (2 * (f.sign() - 1) + 1);
  if ((v & (f.sign() - 1)) > f.inf()) v = f.nan();
  return {v, uint32_t((c & 1 ? NV : 0) | (c & 8 ? OF : 0) | (c & 16 ? UF : 0) | (c & 32 ? NX : 0))};
}

// ---- operands
uint64_t frac(const Fmt& f) {
  int lo = f.m == 52 ? 27 : 12;                                      // where the F64 unit parts its second factor
  uint64_t l = (1ull << lo) - 1, h = f.man() & ~l, x = R();
  auto part = [&](uint64_t m) -> uint64_t {
    switch (R(6)) { case 0: return 0; case 1: case 2: return m; case 3: return m & -m; case 4: return m & ~(m >> 1); default: return x & m; } };
  switch (R(5)) {
  case 0: return f.man();
  case 1: return x & f.man();
  case 2: return f.man() ^ (1ull << R(f.m));
  default: return part(l) | part(h);
  }
}
uint64_t num(const Fmt& f) {
  uint64_t s = R() & f.sign(); int e;
  switch (R(24)) {
  case 0: return s;
  case 1: return s | f.inf();
  case 2: return s | f.inf() | frac(f);                              // a NaN of either kind, or infinity
  case 3: case 4: case 5: e = 0; break;
  case 6: e = 1 + R(2); break;
  case 7: e = f.top() - 1 - R(2); break;
  case 8: e = f.bias() / 2 - f.m / 2 + R(f.m + 4); break;            // products about the least normal
  case 9: e = f.bias() + f.bias() / 2 + R(4) - 1; break;             // products about the greatest
  case 10: case 11: e = 1 + R(f.top() - 1); break;
  default: e = f.bias() - 3 + R(7); break;
  }
  return s | uint64_t(e) << f.m | frac(f);
}
uint64_t ulps(uint64_t v, const Fmt& f, int n) { uint64_t m = f.sign() - 1; return (v & f.sign()) | (((v & m) + int64_t(n)) & m); }
Req make() {
  Req q; q.d = R(4) != 0; q.k = K(R(3) ? MADD + R(4) : R(NK)); q.rm = R(5);
  const Fmt& f = F[q.d];
  q.a = num(f); q.b = num(f); q.c = num(f);
  if (R(5) == 0) {                                                   // a * b next to a power of two
    uint64_t p = uint64_t(f.bias() + int(R(9)) - 4) << f.m;
    double a, b; float fa, fb;
    if (q.d) { memcpy(&a, &q.a, 8); memcpy(&b, &p, 8); b /= a; memcpy(&q.b, &b, 8); }
    else { uint32_t x = uint32_t(q.a), y = uint32_t(p); memcpy(&fa, &x, 4); memcpy(&fb, &y, 4); fb /= fa; memcpy(&y, &fb, 4); q.b = y; }
    q.b = ulps(q.b, f, int(R(5)) - 2);
  }
  if (R(8) == 0) std::swap(q.a, q.b);
  if (q.k >= MADD && R(3)) {                                         // the addend against the product
    uint64_t p = host(MUL, q.d, q.a, q.b, 0, R(4)).v;
    if (R(8)) { if (q.k == MADD || q.k == NMADD) p ^= f.sign(); }    // the sign that cancels
    if (R(3) == 0) p = ulps(p, f, int(R(7)) - 3);
    if (R(8) == 0) p = ulps(p, f, int(R(1u << 20)));                 // cancels in part
    q.c = p;
  } else if (q.k <= SUB && R(3) == 0) q.b = ulps(q.a ^ (R() & f.sign()), f, int(R(5)) - 2);
  return q;
}
uint64_t box(bool d, uint64_t v) { return d ? v : v | 0xffffffff00000000ull; }

struct Item { Req q[2]; uint32_t mask, tag, ff; uint64_t v[2]; };
struct Cover { uint64_t carry, ones, low, zero, sub, mix; } cov;
bool isnan(uint64_t v, const Fmt& f) { return (v & (f.sign() - 1)) > f.inf(); }
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  const uint64_t n = argc > 1 ? strtoull(argv[1], nullptr, 0) : 1000000;
  if (argc > 2) rng.seed(strtoull(argv[2], nullptr, 0));
  static vl_simulator<VVX_fpu_std> sim;
  uint64_t tick = 0, bad = 0, refbad = 0, hosted = 0, checked = 0, order = 0, unstable = 0, full = 0, late = 0, held = 0, idle = 0;
  uint64_t sent = 0, ffn[5] = {}, rmn[5] = {};
  std::deque<Item> fifo;
  Item it = {}; bool have = false, last_d = false, was = false; uint32_t pause = 0;
  uint64_t old[2] = {}; uint32_t oldt = 0, oldf = 0;
  sim->valid_in = 0; sim->ready_out = 0; sim->reset = 1; tick = sim.step(tick, 8); sim->reset = 0;
  for (uint64_t cyc = 0; sent < n || have || !fifo.empty(); ++cyc) {
    const int phase = int(cyc >> 10) % 6;                            // 0 and 1: never a stall or a bubble
    if (!have && sent < n && (phase < 4 || R(3))) {
      it.q[0] = make(); it.q[1] = make();
      it.q[1].d = it.q[0].d;
      while (it.q[1].k != it.q[0].k || it.q[1].d != it.q[0].d) it.q[1] = make();
      it.q[1].rm = it.q[0].rm; it.mask = 1 + R(3); it.tag = uint32_t(sent) & 255; it.ff = 0;
      const bool d = it.q[0].d; const Fmt& f = F[d];
      cov.mix += d != last_d; last_d = d;
      for (int l = 0; l < 2; ++l) if (it.mask >> l & 1) {
        const Req& q = it.q[l];
        Res r = exact(q); it.v[l] = box(d, r.v); it.ff |= r.ff; ++checked; ++rmn[q.rm];
        Un a = unpack(q.a, f), b = unpack(q.b, f), c = unpack(q.c, f);
        bool open = q.k >= MADD && c.nan && ((a.inf && b.zero) || (a.zero && b.inf));   // x86 leaves the flag open
        if (q.rm < 4 && !open) {
          Res h = host(q.k, d, q.a, q.b, q.c, q.rm); ++hosted;
          if ((h.v != r.v || h.ff != r.ff) && refbad++ < 10)
            printf("REFERENCES DIFFER %s.%c rm=%d a=%016lx b=%016lx c=%016lx: exact %016lx/%02x host %016lx/%02x\n", kName[q.k], d ? 'd' : 's', q.rm, q.a, q.b, q.c, r.v, r.ff, h.v, h.ff);
        }
        if (d && q.k >= MUL && !a.inf && !a.nan && !b.inf && !b.nan) {
          u128 lo = u128(a.m) * (b.m & 0x7ffffff) >> 27, hi = u128(a.m) * (b.m >> 27), cy = (lo + hi) ^ lo ^ hi;
          int run = 0, best = 0; for (int i = 0; i < 80; ++i) { run = (cy >> i & 1) ? run + 1 : 0; best = std::max(best, run); }
          cov.carry += best >= 40; cov.ones += a.m == (1ull << 53) - 1 && !(~b.m & 0x7ffffff);
          if (q.k >= MADD && !isnan(r.v, f)) { cov.low += !(r.ff & NX) && r.v << 1 && !c.zero && ((c.e + 1) - (int(r.v >> 52 & 2047) - 1075 + ORG / 2)) > 40; cov.zero += !(r.v << 1) && !c.zero; }
          cov.sub += !(r.v >> 52 & 2047) && r.v << 1;
        }
      }
      for (int b = 0; b < 5; ++b) ffn[b] += it.ff >> b & 1;
      static const int op[] = {0, 0, 1, 2, 2, 3, 3}, neg[] = {0, 2, 0, 0, 2, 0, 2};
      sim->op_type = op[it.q[0].k]; sim->fmt = neg[it.q[0].k] | d; sim->frm = it.q[0].rm; sim->tag_in = it.tag; sim->mask_in = it.mask;
      uint64_t w[3][2];
      for (int l = 0; l < 2; ++l) { w[0][l] = box(d, it.q[l].a); w[1][l] = box(d, it.q[l].b); w[2][l] = box(d, it.q[l].c); }
      memcpy(&sim->dataa, w[0], 16); memcpy(&sim->datab, w[1], 16); memcpy(&sim->datac, w[2], 16);
      have = true; ++sent;
    }
    bool rdy = true;
    if (phase == 2 || phase == 4) rdy = R(2);
    if (phase == 3) rdy = R(8) == 0;
    if (phase == 5) { if (!pause && R(8) == 0) pause = 1 + R(40); rdy = !pause; pause -= pause != 0; }
    sim->valid_in = have; sim->ready_out = rdy; sim->eval();
    bool in = have && sim->ready_in, out = sim->valid_out;
    if (phase < 2 && (cyc & 1023) > 64 && have) { ++full; late += !in; }   // one operation per cycle
    if (out) {
      uint64_t v[2]; memcpy(v, &sim->result, 16);
      if (was && (v[0] != old[0] || v[1] != old[1] || sim->tag_out != oldt || sim->fflags != oldf)) ++unstable;
      memcpy(old, v, 16); oldt = sim->tag_out; oldf = sim->fflags;
      if (rdy) {
        idle = 0;
        if (fifo.empty()) { printf("FAIL: a response nobody asked for\n"); return 1; }
        const Item& e = fifo.front();
        order += e.tag != sim->tag_out;
        for (int l = 0; l < 2; ++l) if ((e.mask >> l & 1) && (v[l] != e.v[l] || sim->fflags != e.ff) && bad++ < 20)
          printf("RED %s.%c rm=%d a=%016lx b=%016lx c=%016lx: got %016lx/%02x expected %016lx/%02x\n", kName[e.q[l].k], e.q[l].d ? 'd' : 's', e.q[l].rm, e.q[l].a, e.q[l].b, e.q[l].c, v[l], unsigned(sim->fflags), e.v[l], e.ff);
        fifo.pop_front();
      } else ++held;
    } else unstable += was;
    was = out && !rdy;
    tick = sim.step(tick, 2);
    if (in) { fifo.push_back(it); have = false; }
    if (++idle > 5000) { printf("FAIL: no response for 5000 cycles\n"); return 1; }
  }
  printf("fma_x86: results=%lu wrong=%lu, host agreed on %lu of %lu, out of order=%lu, changed under a stall=%lu (%lu stalled cycles), refused at full rate=%lu of %lu\n",
         checked, bad, hosted - refbad, hosted, order, unstable, held, late, full);
  printf("  F64: carries of 40 bits and more=%lu, all-ones factors=%lu, product's low half is the result=%lu, sums of exactly zero=%lu, subnormal results=%lu; format changes=%lu\n",
         cov.carry, cov.ones, cov.low, cov.zero, cov.sub, cov.mix);
  printf("  modes %lu %lu %lu %lu %lu, flags NV=%lu OF=%lu UF=%lu NX=%lu\n", rmn[0], rmn[1], rmn[2], rmn[3], rmn[4], ffn[4], ffn[2], ffn[1], ffn[0]);
  bool empty = !cov.carry || !cov.ones || !cov.low || !cov.zero || !cov.sub || !cov.mix || !held || !full || !ffn[4] || !ffn[2] || !ffn[1] || !ffn[0];
  for (auto x : rmn) empty |= !x;
  if (empty) printf("FAIL: a case was never seen\n");
  bool ok = !(bad || refbad || order || unstable || late || empty);
  printf(ok ? "PASSED\n" : "FAILED\n");
  return ok ? 0 : 1;
}
