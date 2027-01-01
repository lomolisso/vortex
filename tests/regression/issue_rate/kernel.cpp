#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

#define STR_(x) #x
#define STR(x) STR_(x)

// Cycles from the barrier to the window: the caches fill and every warp reaches its loop.
#define WARM_CYCLES 6000

#define ROW_BYTES (VX_CFG_NUM_THREADS * WORD_BYTES)

// The loop is assembly, so that nothing else shares its slots. The operands are in fixed registers
// of different register-file banks, so that none waits for another's read.
#define LOOP(OPS, RESULTS, SOURCES...)                                                             \
  __asm__ volatile (".option push\n\t.option norvc\n\t.balign 128\n1:\n\t.rept " STR(BODY_REPS) "\n\t" OPS ".endr\n\t" \
                    "csrr %[t], " STR(VX_CSR_MCYCLE) "\n\tcsrr %[c], " STR(VX_CSR_MINSTRET) "\n\taddi %[n], %[n], 1\n\t" \
                    "bltu %[t], %[e], 1b\n\t.option pop"                                           \
                    : [t] "+r"(now), [c] "+r"(instrs), [n] "+r"(passes) RESULTS                    \
                    : [e] "r"(end), SOURCES : "memory")

#define X_RESULTS , "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3), "+r"(x4), "+r"(x5), "+r"(x6), "+r"(x7)
#define F_RESULTS , "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3), "+f"(f4), "+f"(f5), "+f"(f6), "+f"(f7)
#define EACH_X(OP, ARGS) \
  OP " t0, " ARGS "\n\t" OP " t1, " ARGS "\n\t" OP " t2, " ARGS "\n\t" OP " t3, " ARGS "\n\t" \
  OP " t4, " ARGS "\n\t" OP " t5, " ARGS "\n\t" OP " t6, " ARGS "\n\t" OP " a2, " ARGS "\n\t"
#define EACH_F(OP, ARGS) \
  OP " ft0, " ARGS "\n\t" OP " ft1, " ARGS "\n\t" OP " ft2, " ARGS "\n\t" OP " ft3, " ARGS "\n\t" \
  OP " ft4, " ARGS "\n\t" OP " ft5, " ARGS "\n\t" OP " ft6, " ARGS "\n\t" OP " ft7, " ARGS "\n\t"
#define LOADS \
  "lw t0, 0*%[row](a0)\n\tlw t1, 1*%[row](a0)\n\tlw t2, 2*%[row](a0)\n\tlw t3, 3*%[row](a0)\n\t" \
  "lw t4, 4*%[row](a0)\n\tlw t5, 5*%[row](a0)\n\tlw t6, 6*%[row](a0)\n\tlw a2, 7*%[row](a0)\n\t"
#define STORES \
  "sw a1, 0*%[row](a0)\n\tsw a1, 1*%[row](a0)\n\tsw a1, 2*%[row](a0)\n\tsw a1, 3*%[row](a0)\n\t" \
  "sw a1, 4*%[row](a0)\n\tsw a1, 5*%[row](a0)\n\tsw a1, 6*%[row](a0)\n\tsw a1, 7*%[row](a0)\n\t"

__kernel void issue_rate(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t tid = threadIdx.x, lane = tid % VX_CFG_NUM_THREADS, warp = tid / VX_CFG_NUM_THREADS;
  auto out = reinterpret_cast<int32_t*>(arg->out_addr) + tid * BODY_OPS;
  auto rec = reinterpret_cast<rec_t*>(arg->rec_addr) + warp;
  auto start = reinterpret_cast<volatile uint64_t*>(arg->start_addr);
  auto mine = reinterpret_cast<int32_t*>(__local_mem()) + warp * (BODY_OPS * VX_CFG_NUM_THREADS) + lane;
  const uint32_t unit = arg->unit, wid = csr_read(VX_CSR_WARP_ID);

  for (uint32_t k = 0; k < BODY_OPS; ++k)
    mine[k * VX_CFG_NUM_THREADS] = operand(tid, k);
  __syncthreads();
  if (tid == 0)
    *start = csr_read(VX_CSR_MCYCLE) + WARM_CYCLES;
  __syncthreads();

  if (wid % VX_CFG_ISSUE_WIDTH < arg->slices) {
    const uint64_t first = *start, last = first + arg->window;
    register int64_t x0 __asm__("t0") = 0;
    register int64_t x1 __asm__("t1") = 0;
    register int64_t x2 __asm__("t2") = 0;
    register int64_t x3 __asm__("t3") = 0;
    register int64_t x4 __asm__("t4") = 0;
    register int64_t x5 __asm__("t5") = 0;
    register int64_t x6 __asm__("t6") = 0;
    register int64_t x7 __asm__("a2") = 0;
    register float f0 __asm__("ft0") = 0;
    register float f1 __asm__("ft1") = 0;
    register float f2 __asm__("ft2") = 0;
    register float f3 __asm__("ft3") = 0;
    register float f4 __asm__("ft4") = 0;
    register float f5 __asm__("ft5") = 0;
    register float f6 __asm__("ft6") = 0;
    register float f7 __asm__("ft7") = 0;
    uint64_t now = 0, instrs = 0, passes = 0;
    mark_t mark[2];
    // The same code runs up to the window and through it: a second copy would miss in the
    // instruction cache inside the window.
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < 2; ++i) {
      const uint64_t end = i ? last : first;
      if (unit == UNIT_ALU) {
        register int64_t a __asm__("a0") = tid;
        register int64_t b __asm__("a1") = 5;
        LOOP(EACH_X("add", "a0, a1"), X_RESULTS, "r"(a), "r"(b));
      } else if (unit == UNIT_FPU) {
        register float a __asm__("fa0") = (float)tid;
        register float b __asm__("fa1") = 3.0f;
        register float c __asm__("fa2") = 5.0f;
        LOOP(EACH_F("fmadd.s", "fa0, fa1, fa2"), F_RESULTS, "f"(a), "f"(b), "f"(c));
      } else if (unit == UNIT_LOAD) {
        register int32_t* a __asm__("a0") = mine;
        LOOP(LOADS, X_RESULTS, "r"(a), [row] "i"(ROW_BYTES));
      } else {
        register int32_t* a __asm__("a0") = mine;
        register int64_t b __asm__("a1") = tid + 9;
        LOOP(STORES, , "r"(a), "r"(b), [row] "i"(ROW_BYTES));
      }
      mark[i] = {now, instrs, passes};
    }
    if (unit == UNIT_FPU) {
      out[0] = f0; out[1] = f1; out[2] = f2; out[3] = f3;
      out[4] = f4; out[5] = f5; out[6] = f6; out[7] = f7;
    } else if (unit == UNIT_STORE) {
      for (uint32_t k = 0; k < BODY_OPS; ++k)
        out[k] = mine[k * VX_CFG_NUM_THREADS];
    } else {
      out[0] = x0; out[1] = x1; out[2] = x2; out[3] = x3;
      out[4] = x4; out[5] = x5; out[6] = x6; out[7] = x7;
    }
    if (lane == 0) {
      rec->mark[0] = mark[0];
      rec->mark[1] = mark[1];
    }
  }
  if (lane == 0) {
    rec->wid = wid;
    rec->issue_width = VX_CFG_ISSUE_WIDTH;
    rec->datapath_bytes = VX_CFG_SM_DATAPATH_BYTES;
  }
}
