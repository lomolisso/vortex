// Copyright © 2019-2026
// Licensed under the Apache License, Version 2.0; see LICENSE.

// Reference for the RISC-V conversions of the F, D and Zfhmin (fcvt.s.h, fcvt.h.s)
// extensions, computed by the conversion instructions of the x86 host with their
// own flags (F16C for half precision). No softfloat and no arithmetic of ours,
// except for what x86 does not have: round to nearest with ties away (a tie is
// recognised from the two neighbours the host gives), the RISC-V values of
// invalid integer conversions, and unsigned 64-bit sources.
#pragma once

#if !defined(__x86_64__)
#error "fcvt_x86.h needs an x86-64 host"
#endif

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace fcvt_x86 {

struct Res { uint64_t bits; uint32_t ff; };

enum { RNE, RTZ, RDN, RUP, RMM };
constexpr uint32_t NV = 0x10, OF = 0x04, UF = 0x02, NX = 0x01;

inline uint32_t csr_of(int rm) { static const uint32_t rc[] = {0, 3, 1, 2, 0}; return 0x1f80 | (rc[rm] << 13); }
inline uint32_t flags_of(uint32_t c) {
  return ((c & 1) ? NV : 0) | ((c & 8) ? OF : 0) | ((c & 16) ? UF : 0) | ((c & 32) ? NX : 0);
}

template <typename T, typename F> inline T as(F f) { static_assert(sizeof(T) == sizeof(F), ""); T t; std::memcpy(&t, &f, sizeof(t)); return t; }
template <typename T> inline __m128 vec(T v) { __m128 x = _mm_setzero_ps(); std::memcpy(&x, &v, sizeof(v)); return x; }
template <typename T> inline T low(__m128 x) { T v; std::memcpy(&v, &x, sizeof(v)); return v; }

// One instruction between loading and storing the control and status register.
#define FCVT_X86_OP(insn, out, in, rm, ff) FCVT_X86_OPC("x", insn, out, in, rm, ff)
#define FCVT_X86_OPC(cons, insn, out, in, rm, ff) do { \
    uint32_t c_ = csr_of(rm), d_ = 0x1f80; \
    __asm__ volatile("ldmxcsr %1\n\t" insn "\n\tstmxcsr %1\n\tldmxcsr %3" : "=&x"(out), "+m"(c_) : cons(in), "m"(d_)); \
    ff = flags_of(c_); } while (0)

inline Res half_to_single(uint16_t h) {
  __m128 o; uint32_t ff;
  FCVT_X86_OP("vcvtph2ps %2, %0", o, vec(uint32_t(h)), RNE, ff);
  uint32_t r = low<uint32_t>(o);
  if ((r & 0x7fffffff) > 0x7f800000) r = 0x7fc00000;
  return {r, ff};
}
inline Res single_to_half_hw(uint32_t s, int rm) {
  __m128 o; uint32_t ff;
  FCVT_X86_OP("vcvtps2ph $4, %2, %0", o, vec(s), rm, ff);
  uint32_t r = low<uint32_t>(o) & 0xffff;
  if ((r & 0x7fff) > 0x7c00) r = 0x7e00;
  return {r, ff};
}
inline Res double_to_single_hw(uint64_t d, int rm) {
  __m128 o; uint32_t ff;
  FCVT_X86_OP("vxorps %0, %0, %0\n\tvcvtsd2ss %2, %0, %0", o, vec(d), rm, ff);
  uint32_t r = low<uint32_t>(o);
  if ((r & 0x7fffffff) > 0x7f800000) r = 0x7fc00000;
  return {r, ff};
}
inline Res single_to_double(uint32_t s) {
  __m128 o; uint32_t ff;
  FCVT_X86_OP("vxorps %0, %0, %0\n\tvcvtss2sd %2, %0, %0", o, vec(s), RNE, ff);
  uint64_t r = low<uint64_t>(o);
  if ((r & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) r = 0x7ff8000000000000ull;
  return {r, ff};
}

// Ties away: the host's nearest result, unless the value lies exactly between its two
// neighbours. The flags are those of ties to even (at the overflow and underflow
// limits the even neighbour is the one further from zero). inf_as: the value the next
// binade would start with.
template <typename Hw, typename Val>
inline Res ties_away(Hw hw, Val val, bool neg, long double mag, long double inf_as) {
  Res n = hw(RNE);
  const Res lo = hw(RTZ), up = hw(neg ? RDN : RUP);
  if (lo.bits == up.bits) return n;
  long double l = val(lo.bits), u = val(up.bits);
  if (__builtin_isinf(u)) u = inf_as;
  if (mag - l == u - mag) n.bits = up.bits;
  return n;
}
inline long double mag_s(uint64_t b) { return __builtin_fabsf(as<float>(uint32_t(b))); }
inline long double mag_d(uint64_t b) { return __builtin_fabs(as<double>(b)); }
inline long double mag_h(uint64_t b) { return mag_s(half_to_single(uint16_t(b)).bits); }

inline Res single_to_half(uint32_t s, int rm) {
  const uint32_t a = s & 0x7fffffff;
  if (rm != RMM || a >= 0x7f800000) return single_to_half_hw(s, rm);
  return ties_away([&](int r) { return single_to_half_hw(s, r); }, mag_h, s >> 31, mag_s(s), 65536.0L);
}
inline Res double_to_single(uint64_t d, int rm) {
  const uint64_t a = d & 0x7fffffffffffffffull;
  if (rm != RMM || a >= 0x7ff0000000000000ull) return double_to_single_hw(d, rm);
  return ties_away([&](int r) { return double_to_single_hw(d, r); }, mag_s, d >> 63, mag_d(d), 0x1p128L);
}

// Integer to float. v64: the integer already extended to 64 bits.
inline Res int_to_hw(uint64_t v, bool is_signed, bool dbl, int rm) {
  uint32_t ff; __m128 o;
  const bool big = !is_signed && (v >> 63);
  const int64_t i = big ? int64_t((v >> 1) | (v & 1)) : int64_t(v); // halved, the lost bit kept as sticky
  if (dbl) FCVT_X86_OPC("r", "vxorps %0, %0, %0\n\tvcvtsi2sdq %2, %0, %0", o, i, rm, ff);
  else     FCVT_X86_OPC("r", "vxorps %0, %0, %0\n\tvcvtsi2ssq %2, %0, %0", o, i, rm, ff);
  uint64_t r = dbl ? low<uint64_t>(o) : low<uint32_t>(o);
  if (big) r += dbl ? (1ull << 52) : (1ull << 23);
  return {r, ff};
}
#undef FCVT_X86_OP
#undef FCVT_X86_OPC
#define FCVT_X86_ROUND(out, in, rm) do { \
    uint32_t c_ = csr_of(rm), d_ = 0x1f80; \
    __asm__ volatile("ldmxcsr %1\n\tvroundsd $4, %2, %2, %0\n\tldmxcsr %3" : "=&x"(out), "+m"(c_) : "x"(in), "m"(d_)); } while (0)

inline Res int_to_float(uint64_t v, bool is_signed, bool dbl, int rm) {
  if (rm != RMM) return int_to_hw(v, is_signed, dbl, rm);
  const bool neg = is_signed && (v >> 63);
  const long double mag = (long double)(neg ? 0 - v : v); // 64 significant bits, exact
  return ties_away([&](int r) { return int_to_hw(v, is_signed, dbl, r); }, dbl ? mag_d : mag_s, neg, mag, 0);
}

// Float to integer; a single comes in as a double. The result is extended to 64 bits
// from its own width, 32-bit unsigned ones too, as RV64 does.
inline Res double_to_int(uint64_t d, bool is_signed, bool i64, int rm) {
  const double v = as<double>(d);
  const uint64_t max = i64 ? (is_signed ? 0x7fffffffffffffffull : ~0ull) : (is_signed ? 0x7fffffffull : ~0ull);
  const uint64_t min = is_signed ? (i64 ? 1ull << 63 : 0xffffffff80000000ull) : 0;
  if (v != v) return {max, NV};
  double r;
  if (rm == RMM) {
    const double a = __builtin_fabs(v);
    FCVT_X86_ROUND(r, a, RTZ);
    if (a - r >= 0.5) r += 1;
    if (v < 0) r = -r;
  } else {
    FCVT_X86_ROUND(r, v, rm);
  }
  const double top = i64 ? (is_signed ? 0x1p63 : 0x1p64) : (is_signed ? 0x1p31 : 0x1p32); // first value above
  if (r >= top) return {max, NV};
  if (r < (is_signed ? -top : 0.0)) return {min, NV};
  uint64_t i = r >= 0x1p63 ? uint64_t(int64_t(r - 0x1p63)) + (1ull << 63) : uint64_t(int64_t(r));
  if (!i64) i = uint64_t(int64_t(int32_t(uint32_t(i))));
  return {i, r != v ? NX : 0};
}
inline Res single_to_int(uint32_t s, bool is_signed, bool i64, int rm) {
  return double_to_int(single_to_double(s).bits, is_signed, i64, rm);
}

#undef FCVT_X86_ROUND
} // namespace fcvt_x86
