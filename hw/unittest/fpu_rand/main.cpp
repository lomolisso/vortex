// Random test of the whole floating-point unit (VX_fpu_std or VX_fpu_dsp):
// every operation the decoder can send, F32 and F64, all five rounding modes,
// operands built to land on rounding boundaries, cancellation, subnormals and
// overflow, badly boxed F32 operands, stalled results. Result (all XLEN bits)
// and flags must equal the values the simulator's softfloat path gives; for
// add/mul/fma/div/sqrt and the conversions the host's own FPU is a second,
// independent judge in the four rounding modes it has.
#include "verilated.h"
#define STR2(x) #x
#define STR(x) STR2(x.h)
#include STR(VTOP)
#include "vl_simulator.h"
#include "rvfloats.h"
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <immintrin.h>

static uint64_t timestamp = 0;
double sc_time_stamp() { return timestamp; }
bool sim_trace_enabled() { return false; }
void sim_trace_enable(bool) {}

namespace {
constexpr bool X64 = VX_CFG_XLEN == 64;
#ifdef VX_CFG_FLEN_64
constexpr bool D = true;
#else
constexpr bool D = X64;
#endif
std::mt19937_64 rng;
uint64_t R() { return rng(); }
uint32_t R(uint32_t n) { return uint32_t(rng() % n); }

float  f32(uint32_t x) { float f; memcpy(&f, &x, 4); return f; }
uint32_t u32(float f) { uint32_t x; memcpy(&x, &f, 4); return x; }
double f64(uint64_t x) { double f; memcpy(&f, &x, 8); return f; }
uint64_t u64(double f) { uint64_t x; memcpy(&x, &f, 8); return x; }

enum K { ADD, SUB, MUL, MADD, MSUB, NMADD, NMSUB, DIV, SQRT, F2I, F2U, F2L, F2LU, I2F, U2F, L2F, LU2F, LE, LT, EQ, F2F, H2S, S2H,
         SGNJ, SGNJN, SGNJX, CLASS, MVXW, MVWX, FMIN, FMAX, NK };
const char* kName[] = {"add","sub","mul","madd","msub","nmadd","nmsub","div","sqrt","f2i","f2u","f2l","f2lu","i2f","u2f","l2f","lu2f",
  "le","lt","eq","f2f","h2s","s2h","sgnj","sgnjn","sgnjx","class","mvxw","mvwx","min","max"};

// ---- operands, as sign/exponent/fraction of either width
struct W { int e, m; };                       // exponent and fraction bits
W wid(bool d) { return d ? W{11, 52} : W{8, 23}; }
uint64_t mk(bool d, uint64_t s, uint64_t e, uint64_t f) {
  W w = wid(d);
  return (s & 1) << (w.e + w.m) | (e & ((1ull << w.e) - 1)) << w.m | (f & ((1ull << w.m) - 1));
}
uint64_t frac(bool d) {
  int m = wid(d).m;
  uint64_t all = (1ull << m) - 1;
  switch (R(10)) {
  case 0: return 0;
  case 1: return all;
  case 2: return 1ull << R(m);
  case 3: return all ^ (1ull << R(m));
  case 4: return (1ull << R(m)) - 1;
  case 5: return all & ~((1ull << R(m)) - 1);
  case 6: return R() & 7;
  case 7: return all - (R() & 7);
  default: return R() & all;
  }
}
uint64_t any(bool d) {
  W w = wid(d);
  uint64_t top = (1ull << w.e) - 1, bias = top >> 1;
  switch (R(16)) {
  case 0: return mk(d, R(), 0, 0);
  case 1: return mk(d, R(), top, 0);
  case 2: return mk(d, R(), top, R(2) ? 1ull << (w.m - 1) : R() | 1);
  case 3: case 4: return mk(d, R(), 0, frac(d));                       // subnormal or zero
  case 5: return mk(d, R(), 1 + R(3), frac(d));
  case 6: return mk(d, R(), top - 1 - R(3), frac(d));
  case 7: case 8: case 9: return mk(d, R(), bias - 2 + R(5), frac(d));
  case 10: return mk(d, R(), bias + R(70), frac(d));
  case 11: return mk(d, R(), bias / 2 - 30 + R(60), frac(d));          // products near the least normal
  case 12: return mk(d, R(), bias + bias / 2 - 3 + R(6), frac(d));     // products near the greatest
  default: return mk(d, R(), 1 + R() % (top - 1), frac(d));
  }
}
uint64_t nudge(uint64_t x) { return x + int64_t(R(5)) - 2; }
uint64_t integer() {
  uint64_t x;
  switch (R(6)) {
  case 0: x = (1ull << R(64)) + int64_t(R(5)) - 2; break;
  case 1: { int s = R(64); x = (((1ull << 53) | (R() & 7)) << 1 | R(2)) >> R(8) << (s & 10); break; }
  case 2: x = R() >> R(64); break;
  case 3: x = (R() & (R() | R())) >> R(64); break;
  case 4: { int hi = R(64), lo = R(64); x = (1ull << hi) | (1ull << lo) | R(2); break; }  // ties and just past them
  default: x = R();
  }
  return R(2) ? ~x + 1 : x;
}

struct Req { K k; bool d; uint32_t frm; uint64_t a, b, c; };
struct Exp { uint64_t res; uint32_t ff; };

// Only the sign, compare, min/max and class unit checks an F32 operand's NaN box;
// the arithmetic units take the low half. Their operands are boxed well unless
// the third argument asks for bad ones.
bool all_boxes = false;

Req make() {
  Req q;
  do { q.k = K(R(3) ? R(S2H + 1) : R(NK)); } while (!X64 && (q.k == F2L || q.k == F2LU || q.k == L2F || q.k == LU2F));
  q.d = D && R(2) && q.k != H2S && q.k != S2H;
  q.frm = R(5);
  bool d = q.d;
  q.a = any(d); q.b = any(d); q.c = any(d);
  if (R(3) == 0) q.b = mk(d, R(), (q.a >> wid(d).m) + R(5) - 2, frac(d));                // near exponents
  std::fesetround(R(2) ? FE_TONEAREST : FE_TOWARDZERO);
  if (q.k == MADD || q.k == MSUB || q.k == NMADD || q.k == NMSUB) {
    int v = R(5);
    volatile double pd = f64(q.a) * f64(q.b); volatile float ps = f32(uint32_t(q.a)) * f32(uint32_t(q.b));
    uint64_t p = d ? u64(pd) : u32(ps);
    if (v == 0) q.c = nudge(p) ^ (uint64_t(R(2)) << (d ? 63 : 31));                       // cancellation of the product
    if (v == 1) q.c = mk(d, R(), (p >> wid(d).m) + R(2 * wid(d).m + 8) - wid(d).m - 4, frac(d));
    if (v == 2) q.c = mk(d, R(), (p >> wid(d).m) + R(3) - 1, frac(d));
  } else if (q.k == DIV && R(3) == 0) {
    volatile double pd = f64(q.a) * f64(q.b); volatile float ps = f32(uint32_t(q.a)) * f32(uint32_t(q.b));
    q.a = nudge(d ? u64(pd) : u32(ps));                                                    // quotient near a representable
  } else if (q.k == SQRT) {
    if (R(3) == 0) { volatile double pd = f64(q.a) * f64(q.a); volatile float ps = f32(uint32_t(q.a)) * f32(uint32_t(q.a)); q.a = nudge(d ? u64(pd) : u32(ps)); }
    if (R(8)) q.a &= ~(1ull << (d ? 63 : 31));
  } else if (q.k == LE || q.k == LT || q.k == EQ || q.k >= SGNJ) {
    if (R(3) == 0) q.b = R(2) ? q.a : nudge(q.a);
  } else if (q.k >= F2I && q.k <= F2LU) {
    if (R(3)) {                                                                            // around a half or a limit
      int64_t i = int64_t(integer());
      if (R(2)) i >>= R(64);
      volatile double pd = double(i) + (int(R(5)) - 2) * 0.5; volatile float ps = float(i) + (int(R(5)) - 2) * 0.5f;
      q.a = d ? u64(pd) : u32(ps);
      if (R(2)) q.a = nudge(q.a);
    } else if (R(2)) q.a = mk(d, R(), (d ? 1023 : 127) - 3 + R(70), frac(d));
  } else if (q.k == F2F && !d) {                                                           // narrow F64 to F32
    q.a = any(true);
    if (R(3)) { volatile double w = f32(uint32_t(any(false))); q.a = u64(w) + (R(3) ? (int64_t(R(7)) - 3) * (1ll << R(31)) : 0); }
    if (R(3) == 0) q.a = mk(true, R(), 1023 - 151 + R(28), frac(true));                    // F32 subnormals
  }
  if (q.k == H2S) q.a = R() & 0xffff;
  if (q.k == S2H && R(4)) {                                                                // on, beside and between halves
    uint32_t ff, h = rv_htof_s(R(4) ? R() & 0xffff : 0x7bff - R(3) + (R(2) << 15), 0, &ff);
    q.a = R(4) ? h + (R(5) - 2) * (R(2) ? 1 : 0x1000) : h ^ (R() & 0x3fff);
    if (R(4) == 0) q.a = mk(false, R(), 127 - 27 + R(14), frac(false));                    // F16 subnormals
  }
  std::fesetround(FE_TONEAREST);
  bool src_int = (q.k >= I2F && q.k <= LU2F) || q.k == MVWX;
  if (src_int) q.a = integer();
  else if (X64) {
    bool src_f32 = q.k == F2F ? d : !d;
    auto box = [&](uint64_t v) { return ((R(64) || !(all_boxes || q.k == LE || q.k == LT || q.k == EQ || q.k >= SGNJ)) ? 0xffffffffull << 32 : (R() << 32)) | (v & 0xffffffffu); };
    if (q.k == S2H || q.k == H2S) {
      uint64_t ones = q.k == S2H ? 0xffffffffull << 32 : ~0xffffull;
      q.a = (q.a & ~ones) | (R(16) ? ones : ones & ~(1ull << R(64)) & (R(2) ? ~0ull : R()));
    } else if (src_f32) { q.a = box(q.a); q.b = box(q.b); q.c = box(q.c); }
  }
  if (!X64 && q.k == H2S) q.a |= R(16) ? 0xffff0000u : uint32_t(R()) & 0xffff0000u;
  if (!X64) { q.a = uint32_t(q.a); q.b = uint32_t(q.b); q.c = uint32_t(q.c); }
  return q;
}

uint64_t box(uint32_t x) { return X64 ? 0xffffffff00000000ull | x : x; }
uint32_t unbox(uint64_t x) { return !X64 || (x >> 32) == 0xffffffffu ? uint32_t(x) : 0x7fc00000u; }
uint64_t sx(uint32_t x) { return X64 ? uint64_t(int64_t(int32_t(x))) : x; }

Exp golden(const Req& q) {
  uint32_t ff = 0, r = q.frm; uint64_t v = 0, a = q.a, b = q.b, c = q.c;
  uint32_t sa = unbox(a), sb = unbox(b), sc = unbox(c);
#define BOTH(n) v = q.d ? rv_f##n##_d(a, b, r, &ff) : box(rv_f##n##_s(sa, sb, r, &ff)); break
#define TRI(n) v = q.d ? rv_f##n##_d(a, b, c, r, &ff) : box(rv_f##n##_s(sa, sb, sc, r, &ff)); break
  switch (q.k) {
  case ADD: BOTH(add); case SUB: BOTH(sub); case MUL: BOTH(mul); case DIV: BOTH(div);
  case MADD: TRI(madd); case MSUB: TRI(msub); case NMADD: TRI(nmadd); case NMSUB: TRI(nmsub);
  case SQRT: v = q.d ? rv_fsqrt_d(a, r, &ff) : box(rv_fsqrt_s(sa, r, &ff)); break;
  case F2I:  v = sx(q.d ? rv_ftoi_d(a, r, &ff) : rv_ftoi_s(sa, r, &ff)); break;
  case F2U:  v = sx(q.d ? rv_ftou_d(a, r, &ff) : rv_ftou_s(sa, r, &ff)); break;
  case F2L:  v = q.d ? rv_ftol_d(a, r, &ff) : rv_ftol_s(sa, r, &ff); break;
  case F2LU: v = q.d ? rv_ftolu_d(a, r, &ff) : rv_ftolu_s(sa, r, &ff); break;
  case I2F:  v = q.d ? rv_itof_d(uint32_t(a), r, &ff) : box(rv_itof_s(uint32_t(a), r, &ff)); break;
  case U2F:  v = q.d ? rv_utof_d(uint32_t(a), r, &ff) : box(rv_utof_s(uint32_t(a), r, &ff)); break;
  case L2F:  v = q.d ? rv_ltof_d(a, r, &ff) : box(rv_ltof_s(a, r, &ff)); break;
  case LU2F: v = q.d ? rv_lutof_d(a, r, &ff) : box(rv_lutof_s(a, r, &ff)); break;
  case LE: v = q.d ? rv_fle_d(a, b, &ff) : rv_fle_s(sa, sb, &ff); break;
  case LT: v = q.d ? rv_flt_d(a, b, &ff) : rv_flt_s(sa, sb, &ff); break;
  case EQ: v = q.d ? rv_feq_d(a, b, &ff) : rv_feq_s(sa, sb, &ff); break;
  case F2F: v = q.d ? rv_ftod(sa, r, &ff) : box(rv_dtof(a, r, &ff)); break;
  case H2S: v = box(rv_htof_s((a | (X64 ? 0 : ~0ull << 32)) >> 16 == 0xffffffffffffull ? a : 0x7e00, r, &ff)); break;
  case S2H: v = (X64 ? ~0xffffull : 0xffff0000ull) | rv_ftoh_s(sa, r, &ff); break;
  case SGNJ: v = q.d ? rv_fsgnj_d(a, b) : box(rv_fsgnj_s(sa, sb)); break;
  case SGNJN: v = q.d ? rv_fsgnjn_d(a, b) : box(rv_fsgnjn_s(sa, sb)); break;
  case SGNJX: v = q.d ? rv_fsgnjx_d(a, b) : box(rv_fsgnjx_s(sa, sb)); break;
  case CLASS: v = q.d ? rv_fclss_d(a) : rv_fclss_s(sa); break;
  case MVXW: v = q.d ? a : sx(uint32_t(a)); break;
  case MVWX: v = q.d ? a : box(uint32_t(a)); break;
  case FMIN: v = q.d ? rv_fmin_d(a, b, &ff) : box(rv_fmin_s(sa, sb, &ff)); break;
  case FMAX: v = q.d ? rv_fmax_d(a, b, &ff) : box(rv_fmax_s(sa, sb, &ff)); break;
  default: abort();
  }
  return {v, ff};
}

// The host FPU as the second judge. False if it has no say (RMM, integers whose
// out-of-range result differs by ISA, unsigned forms).
__attribute__((target("fma"))) float  hfma(float a, float b, float c) { return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c))); }
__attribute__((target("fma"))) double hfma(double a, double b, double c) { return _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c))); }

template <typename T> bool host_op(K k, volatile T a, volatile T b, volatile T c, volatile T* r) {
  switch (k) {
  case ADD: *r = a + b; return true;
  case SUB: *r = a - b; return true;
  case MUL: *r = a * b; return true;
  case DIV: *r = a / b; return true;
  case SQRT: if (sizeof(T) == 4) *r = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(float(a)))); else *r = _mm_cvtsd_f64(_mm_sqrt_sd(_mm_set_sd(0), _mm_set_sd(double(a)))); return true;
  case MADD: *r = hfma(a, b, c); return true;
  case MSUB: *r = hfma(a, b, -c); return true;
  case NMADD: *r = hfma(-a, b, -c); return true;
  case NMSUB: *r = hfma(-a, b, c); return true;
  default: return false;
  }
}
__attribute__((target("f16c"))) uint16_t host_s2h(volatile float a) { return uint16_t(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(a), _MM_FROUND_CUR_DIRECTION), 0)); }
bool host(const Req& q, Exp* e) {
  static const int mode[] = {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD};
  static const bool has_fma = __builtin_cpu_supports("fma");
  if (q.frm > 3 || (q.k >= MADD && q.k <= NMSUB && !has_fma)) return false;
  std::fesetround(mode[q.frm]); _mm_setcsr(_mm_getcsr() & ~0x3fu);
  volatile double rd = 0; volatile float rs = 0; bool ok = true, out_d = q.d;
  if (q.k <= SQRT) {
    ok = q.d ? host_op<double>(q.k, f64(q.a), f64(q.b), f64(q.c), &rd) : host_op<float>(q.k, f32(unbox(q.a)), f32(unbox(q.b)), f32(unbox(q.c)), &rs);
  } else if (q.k == I2F) { volatile int32_t i = int32_t(q.a); if (q.d) rd = i; else rs = i; }
  else if (q.k == L2F) { volatile int64_t i = int64_t(q.a); if (q.d) rd = double(i); else rs = float(i); }
  else if (q.k == F2F) { if (q.d) { volatile float x = f32(unbox(q.a)); rd = x; } else { volatile double x = f64(q.a); rs = float(x); } }
  else if (q.k == S2H && __builtin_cpu_supports("f16c")) {
    uint16_t h = host_s2h(f32(unbox(q.a)));
    uint32_t m = _mm_getcsr();
    std::fesetround(FE_TONEAREST);
    e->ff = (m & 1 ? 16 : 0) | (m & 8 ? 4 : 0) | (m & 16 ? 2 : 0) | (m & 32 ? 1 : 0);
    if ((h & 0x7fff) > 0x7c00) h = 0x7e00;
    e->res = (X64 ? ~0xffffull : 0xffff0000ull) | h;
    return true;
  }
  else ok = false;
  uint32_t m = _mm_getcsr();
  std::fesetround(FE_TONEAREST);
  if (!ok) return false;
  e->ff = (m & 1 ? 16 : 0) | (m & 4 ? 8 : 0) | (m & 8 ? 4 : 0) | (m & 16 ? 2 : 0) | (m & 32 ? 1 : 0);
  uint64_t v = out_d ? u64(rd) : u32(rs);
  bool nan = out_d ? std::isnan(double(rd)) : std::isnan(float(rs));
  if (nan) v = out_d ? 0x7ff8000000000000ull : 0x7fc00000u;       // RISC-V returns the canonical NaN
  // inf * 0 + qNaN raises invalid in RISC-V, x86 leaves it open
  if (nan && q.k >= MADD && q.k <= NMSUB) return false;
  e->res = out_d ? v : box(uint32_t(v));
  return true;
}

void encode(const Req& q, uint32_t* op, uint32_t* fmt, uint32_t* frm) {
  uint32_t junk = R(2) << 1;                                       // a register number's bit where the decoder leaves it
  *frm = q.frm; *fmt = q.d;
  switch (q.k) {
  case ADD: *op = 0; break; case SUB: *op = 0; *fmt |= 2; break; case MUL: *op = 1; break;
  case MADD: *op = 2; break; case MSUB: *op = 2; *fmt |= 2; break;
  case NMADD: *op = 3; break; case NMSUB: *op = 3; *fmt |= 2; break;
  case DIV: *op = 4; *fmt |= junk; break; case SQRT: *op = 5; break;
  case F2I: *op = 8; break; case F2U: *op = 9; break; case F2L: *op = 8; *fmt |= 2; break; case F2LU: *op = 9; *fmt |= 2; break;
  case I2F: *op = 10; break; case U2F: *op = 11; break; case L2F: *op = 10; *fmt |= 2; break; case LU2F: *op = 11; *fmt |= 2; break;
  case LE: case LT: case EQ: *op = 12; *frm = q.k - LE; *fmt |= junk; break;
  case F2F: *op = 13; break;
  case H2S: *op = 13; *fmt = 2; break; case S2H: *op = 13; *fmt = 3; break;
  default: *op = 14; *frm = q.k - SGNJ; if (q.k <= SGNJX || q.k >= FMIN) *fmt |= junk; break;
  }
}
template <typename P> void put(P& p, int lane, uint64_t v) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&p);
  if (X64) { w[2 * lane] = uint32_t(v); w[2 * lane + 1] = uint32_t(v >> 32); } else w[lane] = uint32_t(v);
}
template <typename P> uint64_t get(P& p, int lane) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&p);
  return X64 ? uint64_t(w[2 * lane]) | uint64_t(w[2 * lane + 1]) << 32 : w[lane];
}
struct Slot { bool busy = false; uint32_t mask; Req q[LANES]; };
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  uint64_t n = argc > 1 ? strtoull(argv[1], nullptr, 0) : 2000000;
  uint64_t seed = argc > 2 ? strtoull(argv[2], nullptr, 0) : 1;
  all_boxes = argc > 3 && atoi(argv[3]);
  rng.seed(seed);
  vl_simulator<VTOP> sim;
  uint64_t tick = 0, sent = 0, got = 0, cycle = 0, idle = 0, hostn = 0, hostbad = 0;
  std::map<std::string, std::pair<uint64_t, uint64_t>> cnt;        // per op: vectors, failures
  uint64_t bad = 0, ffseen[5] = {}, subn = 0;
  Slot slot[64]; int inflight = 0;
  sim->valid_in = 0; sim->ready_out = 0;
  sim->reset = 1; tick = sim.step(tick, 8); sim->reset = 0;
  bool have = false; int tag = 0;
  while (got < n) {
    if (!have && sent < n && inflight < 60 && (cycle & 0x3ff) < 1000) {
      do { tag = R(64); } while (slot[tag].busy);
      Slot& s = slot[tag];
      s.busy = true; ++inflight; have = true; ++sent;
      s.mask = LANES == 1 ? 1 : (R(3) ? 1u << R(LANES) : 1 + R((1u << LANES) - 1));
      uint32_t op, fmt, frm;
      s.q[0] = make();
      for (int l = 1; l < LANES; ++l) { Req q; do { q = make(); } while (q.k != s.q[0].k || q.d != s.q[0].d); q.frm = s.q[0].frm; s.q[l] = q; }
      encode(s.q[0], &op, &fmt, &frm);
      sim->op_type = op; sim->fmt = fmt; sim->frm = frm; sim->tag_in = tag; sim->mask_in = s.mask;
      for (int l = 0; l < LANES; ++l) { put(sim->dataa, l, s.q[l].a); put(sim->datab, l, s.q[l].b); put(sim->datac, l, s.q[l].c); }
    }
    sim->valid_in = have;
    sim->ready_out = (cycle >> 9) & 1 ? R(2) : 1;
    sim->eval();
    bool in_fire = have && sim->ready_in, out_fire = sim->valid_out && sim->ready_out;
    if (out_fire) {
      Slot& s = slot[sim->tag_out];
      if (!s.busy) { printf("FAIL: response with a free tag %d\n", int(sim->tag_out)); return 1; }
      uint32_t ff = 0; bool wrong = false; uint32_t gotff = sim->has_fflags ? sim->fflags : 0;
      Exp e[LANES];
      for (int l = 0; l < LANES; ++l) if (s.mask >> l & 1) {
        e[l] = golden(s.q[l]); ff |= e[l].ff;
        if (get(sim->result, l) != e[l].res) wrong = true;
        Exp h;
        if (host(s.q[l], &h)) { ++hostn; if (h.res != e[l].res || h.ff != e[l].ff) { if (hostbad++ < 20)
          printf("HOST DIFFERS %s.%c frm=%u a=%016lx b=%016lx c=%016lx: softfloat %016lx/%02x host %016lx/%02x\n", kName[s.q[l].k], s.q[l].d ? 'd' : 's', s.q[l].frm, s.q[l].a, s.q[l].b, s.q[l].c, e[l].res, e[l].ff, h.res, h.ff); } }
      }
      wrong |= gotff != ff;
      for (int b = 0; b < 5; ++b) ffseen[b] += ff >> b & 1;
      if (ff & 2) ++subn;
      auto& c = cnt[std::string(kName[s.q[0].k]) + (s.q[0].d ? ".d" : ".s")];
      ++c.first;
      if (wrong) {
        ++bad;
        if (c.second++ < 4) for (int l = 0; l < LANES; ++l) if (s.mask >> l & 1)
          printf("RED %s.%c frm=%u a=%016lx b=%016lx c=%016lx: got %016lx/%02x expected %016lx/%02x (lane %d)\n", kName[s.q[l].k], s.q[l].d ? 'd' : 's', s.q[l].frm, s.q[l].a, s.q[l].b, s.q[l].c, uint64_t(get(sim->result, l)), gotff, e[l].res, ff, l);
      }
      s.busy = false; --inflight; ++got; idle = 0;
    }
    tick = sim.step(tick, 2);
    if (in_fire) have = false;
    ++cycle;
    if (++idle > 5000) { printf("FAIL: no response for 5000 cycles, %d in flight\n", inflight); return 1; }
  }
  for (auto& c : cnt) printf("  %-8s %10lu vectors %lu failures\n", c.first.c_str(), c.second.first, c.second.second);
  printf("seed=%lu vectors=%lu lanes=%d cycles=%lu failures=%lu host_checked=%lu host_differs=%lu flags NV=%lu DZ=%lu OF=%lu UF=%lu NX=%lu\n",
    seed, got, LANES, cycle, bad, hostn, hostbad, ffseen[4], ffseen[3], ffseen[2], ffseen[1], ffseen[0]);
  bool vac = false; for (auto x : ffseen) vac |= x == 0;
  if (vac) printf("FAIL: a flag was never raised\n");
  if (bad || hostbad || vac) { printf("FAILED\n"); return 1; }
  printf("PASSED\n"); return 0;
}
