#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

#define STR_(x) #x
#define STR(x) STR_(x)
#define EACH(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

#if __riscv_xlen == 64
#define STORE_WORD "sd"
#else
#define STORE_WORD "sw"
#endif

// The loop is assembly, so that no other instruction class shares its slots.
#define BODY(IND, DEP)                                                                          \
  do {                                                                                          \
    uint32_t n = count;                                                                         \
    if (chain)                                                                                  \
      __asm__ volatile (".balign 64\n1:\n.rept " STR(CHAIN_OPS) "\n\t" DEP ".endr\n\t"                         \
                        "addi %[n], %[n], -1\n\tbnez %[n], 1b\n\t"                              \
                        : [n] "+r"(n), [r] "+f"(r0) : [b] "f"(b0));                             \
    else                                                                                        \
      __asm__ volatile (".balign 64\n1:\n.rept " STR(LOOP_REPS) "\n\t" IND(0) IND(1) IND(2) IND(3) IND(4) IND(5) IND(6) IND(7) ".endr\n\t" \
                        "csrr %[t], " STR(VX_CSR_MCYCLE) "\n\t" STORE_WORD " %[t], 0(%[p])\n\taddi %[p], %[p], " STR(__SIZEOF_POINTER__) "\n\t" \
                        "bltu %[t], %[e], 1b\n\t"                                                \
                        : [t] "+r"(t1), [p] "+r"(pass), [r0] "=&f"(r0), [r1] "=&f"(r1), [r2] "=&f"(r2), [r3] "=&f"(r3), \
                          [r4] "=&f"(r4), [r5] "=&f"(r5), [r6] "=&f"(r6), [r7] "=&f"(r7)        \
                        : [e] "r"(end), [a0] "f"(a0), [a1] "f"(a1), [a2] "f"(a2), [a3] "f"(a3), [a4] "f"(a4), \
                          [a5] "f"(a5), [a6] "f"(a6), [a7] "f"(a7), [b0] "f"(b0), [b1] "f"(b1), \
                          [b2] "f"(b2), [b3] "f"(b3), [b4] "f"(b4), [b5] "f"(b5), [b6] "f"(b6), \
                          [b7] "f"(b7) : "memory");                                              \
  } while (0)

#define DIV_S(i)  "fdiv.s %[r" #i "], %[a" #i "], %[b" #i "]\n\t"
#define DIV_D(i)  "fdiv.d %[r" #i "], %[a" #i "], %[b" #i "]\n\t"
#define SQRT_S(i) "fsqrt.s %[r" #i "], %[a" #i "]\n\t"
#define SQRT_D(i) "fsqrt.d %[r" #i "], %[a" #i "]\n\t"
#define MADD_S(i) "fmadd.s %[r" #i "], %[a" #i "], %[b" #i "], %[b" #i "]\n\t"

__kernel void fpu_rate(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t tid = threadIdx.x;
  auto in  = reinterpret_cast<const double*>(arg->in_addr) + tid * 2 * RATE_OPS;
  auto out = reinterpret_cast<double*>(arg->out_addr) + tid * RATE_OPS;
  auto rec = reinterpret_cast<uint64_t*>(arg->rec_addr) + (tid / VX_CFG_NUM_THREADS) * REC_WORDS;

#define DECL(i) const double a##i = in[i], b##i = in[RATE_OPS + i]; double r##i = a##i;
  EACH(DECL)

  const uint32_t chain = arg->chain, op = arg->op;
  size_t* const passes = reinterpret_cast<size_t*>(arg->pass_addr) + (tid / VX_CFG_NUM_THREADS) * arg->max_passes;
  size_t* pass = passes;
  size_t t0 = 0, t1 = 0;
  // The same code runs twice and the times of the second run stay: a copy per run
  // would take its instruction misses inside the timed part.
  #pragma clang loop unroll(disable)
  for (uint32_t timed = 0; timed < 2; ++timed) {
    const uint32_t count = timed ? arg->length : WARM_PASSES;
    const uint32_t window = timed ? arg->length : 0;
    __syncthreads();
    pass = passes;
    t1 = t0 = csr_read(VX_CSR_MCYCLE);
    const size_t end = t0 + window;
    switch (op) {
    case OP_FDIV_S:  BODY(DIV_S,  "fdiv.s %[r], %[r], %[b]\n\t"); break;
    case OP_FSQRT_S: BODY(SQRT_S, "fsqrt.s %[r], %[r]\n\t"); break;
    case OP_FDIV_D:  BODY(DIV_D,  "fdiv.d %[r], %[r], %[b]\n\t"); break;
    case OP_FSQRT_D: BODY(SQRT_D, "fsqrt.d %[r], %[r]\n\t"); break;
    default:         BODY(MADD_S, "fmadd.s %[r], %[r], %[b], %[b]\n\t"); break;
    }
    if (chain)
      t1 = csr_read(VX_CSR_MCYCLE);
  }

#define STORE(i) out[i] = r##i;
  EACH(STORE)
  if (tid % VX_CFG_NUM_THREADS == 0) {
    rec[0] = t0;
    rec[1] = t1;
    rec[2] = pass - passes;
    rec[3] = VX_CFG_ISSUE_WIDTH;
    rec[4] = csr_read(VX_CSR_WARP_ID);
  }
}
