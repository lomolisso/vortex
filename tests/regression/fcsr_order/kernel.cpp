#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// Order of a warp's fflags/frm accesses with its floating-point operations.
// fflags and frm are shared by the warp, so every thread checks the same value,
// worked out by hand from the RISC-V definition. The warps run different cases
// at the same time: an operation of one warp must never be counted for another.

#define NX 0x01
#define OF 0x04
#define DZ 0x08
#define NV 0x10

static inline __attribute__((always_inline)) float f32(uint32_t x) {
  float f;
  __asm__ volatile("fmv.w.x %0, %1" : "=f"(f) : "r"((long)(int)x));
  return f;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto bad_ptr  = reinterpret_cast<uint32_t*>(arg->bad_addr);
  auto runs_ptr = reinterpret_cast<uint32_t*>(arg->runs_addr);
  auto info_ptr = reinterpret_cast<uint32_t*>(arg->info_addr);

  uint32_t tid  = vx_thread_id();
  uint32_t nt   = vx_num_threads();
  uint32_t me   = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t warp = me / nt;

  float one  = f32(0x3f800000);
  float tiny = f32(0x2f800000);                  // 2^-32: 1 + tiny is inexact
  float zero = f32(0);
  float three = f32(0x40400000);
  float frac = f32(0x33c00000);                  // 1.5 * 2^-24: RNE rounds up, RTZ down
  // only the first thread divides by zero, only the last one is inexact
  float den  = (tid == 0) ? zero : one;
  float add  = (tid == nt - 1) ? tiny : zero;
  float neg  = (tid == nt / 2) ? f32(0xbf800000) : one;  // whose square root is invalid
  float big  = f32(0x7f000000);                  // its square overflows

  float snan = f32(0x7f800001);

  uint32_t bad = 0, runs = 0, info = 0;
  uint32_t h = warp * 0x9e3779b9u + 12345;       // the same in every thread of the warp

  for (uint32_t i = 0; i < arg->iters; ++i) {
    h = h * 1664525u + 1013904223u;
    uint32_t c = (h >> 16) % FO_NUM_CASES;
    long got = 0, exp = 0;
    switch (c) {
    case FO_FLAGS_RAW: {
      float q, r, s;
      __asm__ volatile(
        "csrwi fflags, 0\n\t"
        "fdiv.s %0, %4, %5, rne\n\t"
        "fadd.s %1, %4, %6, rne\n\t"
        "fmul.s %2, %4, %4, rne\n\t"
        "csrr %3, fflags\n\t"
        : "=&f"(q), "=&f"(r), "=&f"(s), "=&r"(got) : "f"(one), "f"(den), "f"(add));
      exp = DZ | NX;
    } break;
    case FO_FLAGS_WAR: {
      float q, r;
      long f2;
      __asm__ volatile(
        "fdiv.s %0, %4, %5, rne\n\t"
        "csrrwi zero, fflags, 0\n\t"
        "csrr %2, fflags\n\t"
        "fadd.s %1, %4, %6, rne\n\t"
        "csrr %3, fflags\n\t"
        : "=&f"(q), "=&f"(r), "=&r"(got), "=&r"(f2) : "f"(one), "f"(den), "f"(add));
      got = (got << 8) | f2;
      exp = NX;
    } break;
    case FO_FRM_WAR: {
      float q0, q1, q2, r;
      __asm__ volatile(
        "csrwi frm, 0\n\t"
        "fdiv.s %0, %5, %6, rne\n\t"
        "fdiv.s %1, %5, %6, rne\n\t"
        "fdiv.s %2, %5, %6, rne\n\t"
        "fadd.s %3, %5, %7, dyn\n\t"
        "csrwi frm, 1\n\t"
        "fmv.x.w %4, %3\n\t"
        : "=&f"(q0), "=&f"(q1), "=&f"(q2), "=&f"(r), "=&r"(got) : "f"(one), "f"(three), "f"(frac));
      exp = 0x3f800001;
    } break;
    case FO_FRM_RAW: {
      float r, s;
      long b;
      __asm__ volatile(
        "csrwi frm, 1\n\t"
        "fadd.s %0, %4, %5, dyn\n\t"
        "csrwi frm, 3\n\t"
        "fadd.s %1, %4, %6, dyn\n\t"
        "fmv.x.w %2, %0\n\t"
        "fmv.x.w %3, %1\n\t"
        "csrwi frm, 0\n\t"
        : "=&f"(r), "=&f"(s), "=&r"(got), "=&r"(b) : "f"(one), "f"(frac), "f"(tiny));
      got = (got & 0xffff) << 16 | (b & 0xffff);  // RTZ: 1.0, RUP: next above 1.0
      exp = 1;
    } break;
    case FO_BARRIER: {
      float q, r;
      __asm__ volatile(
        "csrwi fflags, 0\n\t"
        "fdiv.s %0, %2, %3, rne\n\t"
        "fadd.s %1, %2, %4, rne\n\t"
        : "=&f"(q), "=&f"(r) : "f"(one), "f"(den), "f"(add));
      vx_fence();
      __asm__ volatile("csrr %0, fflags" : "=r"(got));
      exp = DZ | NX;
    } break;
    case FO_LAST_THREAD: {
      uint32_t mask = (h >> 3) & ((nt < 32) ? ((1u << nt) - 1) : ~0u);
      if (mask == 0) mask = 1;
      uint32_t last = 31 - __builtin_clz(mask);
      long mine = (tid * 3 + 1) % 5;
      exp = (last * 3 + 1) % 5;
      if ((mask >> tid) & 1) {
        __asm__ volatile("csrw frm, %1\n\tcsrr %0, frm" : "=r"(got) : "r"(mine));
      } else {
        got = exp;
      }
      __asm__ volatile("csrwi frm, 0");
    } break;
    case FO_FLAGS_CHAIN: {
      // each flag comes from another operation: the slowest first, and only the fast ones are inexact
      __asm__ volatile(
        "csrwi fflags, 0\n\t"
        "fdiv.s ft0, %1, %2, rne\n\t"
        "fsqrt.s ft1, %3, rne\n\t"
        "fdiv.s ft2, %1, %1, rne\n\t"
        "fmul.s ft3, %4, %4, rne\n\t"
        "fadd.s ft4, %1, %5, rne\n\t"
        "fadd.s ft5, %1, %1, rne\n\t"
        "csrr %0, fflags\n\t"
        : "=&r"(got) : "f"(one), "f"(den), "f"(neg), "f"(big), "f"(add)
        : "ft0", "ft1", "ft2", "ft3", "ft4", "ft5");
      exp = NV | DZ | OF | NX;
    } break;
    case FO_FRM_CHAIN: {
      // 1/3 ends in 1 rounded to nearest and in 0 rounded to zero
      long a, b;
      __asm__ volatile(
        "csrwi frm, 0\n\t"
        "fdiv.s ft0, %3, %4, dyn\n\t"
        "fdiv.s ft1, %3, %4, dyn\n\t"
        "fdiv.s ft2, %3, %4, dyn\n\t"
        "fdiv.s ft3, %3, %4, dyn\n\t"
        "csrwi frm, 1\n\t"
        "fdiv.s ft4, %3, %4, dyn\n\t"
        "fdiv.s ft5, %3, %4, dyn\n\t"
        "fdiv.s ft6, %3, %4, dyn\n\t"
        "fdiv.s ft7, %3, %4, dyn\n\t"
        "csrwi frm, 0\n\t"
        "fdiv.s ft8, %3, %4, dyn\n\t"
        "fmv.x.w %0, ft0\n\t"
        "andi %0, %0, 1\n\t"
        "fmv.x.w %1, ft1\n\t"
        "andi %1, %1, 1\n\t"
        "add %0, %0, %1\n\t"
        "fmv.x.w %1, ft2\n\t"
        "andi %1, %1, 1\n\t"
        "add %0, %0, %1\n\t"
        "fmv.x.w %1, ft3\n\t"
        "andi %1, %1, 1\n\t"
        "add %0, %0, %1\n\t"
        "fmv.x.w %1, ft4\n\t"
        "fmv.x.w %2, ft5\n\t"
        "or %1, %1, %2\n\t"
        "fmv.x.w %2, ft6\n\t"
        "or %1, %1, %2\n\t"
        "fmv.x.w %2, ft7\n\t"
        "or %1, %1, %2\n\t"
        "andi %1, %1, 1\n\t"
        "fmv.x.w %2, ft8\n\t"
        "andi %2, %2, 1\n\t"
        : "=&r"(got), "=&r"(a), "=&r"(b) : "f"(one), "f"(three)
        : "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8");
      got = (got << 8) | (a << 4) | b;
      exp = 0x401;
    } break;
    case FO_FLAGS_FAST: {
      // comparing a signalling NaN is invalid; the accesses read DZ, NV and nothing
      long f2, f3;
      __asm__ volatile(
        "csrwi fflags, 0\n\t"
        "fdiv.s ft0, %3, %4, rne\n\t"
        "csrrwi %0, fflags, 0\n\t"
        "feq.s t0, %5, %3\n\t"
        "feq.s t1, %5, %3\n\t"
        "csrrwi %1, fflags, 0\n\t"
        "csrr %2, fflags\n\t"
        "feq.s t0, %5, %3\n\t"
        "feq.s t1, %5, %3\n\t"
        : "=&r"(got), "=&r"(f2), "=&r"(f3) : "f"(one), "f"(den), "f"(snan)
        : "ft0", "t0", "t1");
      got = (got << 10) | (f2 << 5) | f3;
      exp = (DZ << 10) | (NV << 5);
    } break;
    default: {
      float r;
      long v = 0x20;                              // frm = RTZ, flags clear
      __asm__ volatile(
        "csrw fcsr, %2\n\t"
        "fadd.s %0, %3, %4, dyn\n\t"
        "csrr %1, fcsr\n\t"
        "csrwi fcsr, 0\n\t"
        : "=&f"(r), "=&r"(got) : "r"(v), "f"(one), "f"(add));
      exp = 0x20 | NX;
    } break;
    }
    if (got != exp) {
      bad |= 1u << c;
      info = (c << 24) | ((got & 0xfff) << 12) | (exp & 0xfff);
    }
    runs |= 1u << c;
  }
  // every warp of the block passes a barrier with FP ops and flag reads pending elsewhere
  __syncthreads();
  bad_ptr[me]  = bad;
  runs_ptr[me] = runs;
  info_ptr[me] = info;
}
