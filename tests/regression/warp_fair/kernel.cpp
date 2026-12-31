#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

#define STR_(x) #x
#define STR(x) STR_(x)

// The loops are assembly, so that the warps run the same instructions and nothing
// but the counted ones. A waiting warp leaves when the flag is set or its passes
// are used up; both are one branch.
#define WAIT_LOOP(OPS, OP)                                                        \
  __asm__ volatile (".balign 64\n1:\n.rept " STR(OPS) "\n\t" OP "\n\t.endr\n\t"   \
                    "lw %[f], 0(%[p])\n\taddi %[n], %[n], 1\n\t"                  \
                    "sltu %[c], %[n], %[e]\n\tseqz %[t], %[f]\n\t"                \
                    "and %[c], %[c], %[t]\n\tbnez %[c], 1b\n\t"                   \
                    : [n] "+r"(passes), [x] "+r"(x), [f] "=&r"(seen), [t] "=&r"(t), [c] "=&r"(c) \
                    : [p] "r"(flag), [e] "r"(limit) : "memory")

#define WORK_LOOP(OPS, OP)                                                        \
  __asm__ volatile (".balign 64\n1:\n.rept " STR(OPS) "\n\t" OP "\n\t.endr\n\t"   \
                    "addi %[n], %[n], 1\n\tbltu %[n], %[e], 1b\n\t"               \
                    : [n] "+r"(passes), [x] "+r"(x) : [p] "r"(flag), [e] "r"(work) : "memory")

#define LOAD "lw %[x], 0(%[p])"
#define STORE_FENCE "sw %[x], 4(%[p])\n\tfence iorw, iorw"
#define ADD  "addi %[x], %[x], 1"
#define CSR  "csrr %[x], " STR(VX_CSR_MCYCLE)

__kernel void warp_fair(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t wid = vx_warp_id();
  auto flag = reinterpret_cast<volatile uint32_t*>(__local_mem());
  auto rec  = reinterpret_cast<uint64_t*>(arg->rec_addr) + (blockIdx.x * vx_num_warps() + wid) * REC_WORDS;

  if (threadIdx.x == 0)
    *flag = 0;

  const uint32_t mode   = arg->mode;
  const uint32_t setter = arg->setter;
  const size_t   work   = arg->work;
  const size_t   length = arg->length;
  const bool     waits  = (mode == MODE_SFU) ? (wid % VX_CFG_ISSUE_WIDTH == 0) : true;
  size_t passes = 0, x = 0, seen = 1, t = 0, c = 0;
  size_t t0 = 0, t1 = 0;

  // The first run brings the loops into the caches; the setter then leaves the
  // flag alone, and the waiting warps make one pass.
  #pragma clang loop unroll(disable)
  for (uint32_t timed = 0; timed < 2; ++timed) {
    const size_t limit = timed ? length : 1;
    __syncthreads();
    passes = 0;
    seen = 1;
    t1 = t0 = csr_read(VX_CSR_MCYCLE);
    if (mode == MODE_RATE) {
      const size_t end = t0 + (timed ? length : 0);
      __asm__ volatile (".balign 64\n1:\n.rept " STR(RATE_OPS) "\n\t" ADD "\n\t.endr\n\t"
                        "csrr %[t], " STR(VX_CSR_MCYCLE) "\n\taddi %[n], %[n], 1\n\tbltu %[t], %[e], 1b\n\t"
                        : [n] "+r"(passes), [x] "+r"(x), [t] "+r"(t1) : [e] "r"(end));
    } else if (wid == setter) {
      if (mode == MODE_STORE)
        WORK_LOOP(UNIT_OPS, STORE_FENCE);
      else if (mode == MODE_SFU || mode == MODE_CSR)
        WORK_LOOP(UNIT_OPS, CSR);
      else
        WORK_LOOP(SPIN_OPS, ADD);
      if (timed) {
        *flag = 1;
        t1 = csr_read(VX_CSR_MCYCLE);
      }
    } else if (waits) {
      if (mode == MODE_SFU)
        WAIT_LOOP(UNIT_OPS, CSR);
      else if (mode == MODE_STORE || mode == MODE_CSR)
        WAIT_LOOP(UNIT_OPS, LOAD);
      else
        WAIT_LOOP(SPIN_OPS, ADD);
      t1 = csr_read(VX_CSR_MCYCLE);
    }
  }

  if (vx_thread_id() == 0) {
    rec[0] = t0;
    rec[1] = t1;
    rec[2] = passes;
    rec[3] = seen;
    rec[4] = VX_CFG_ISSUE_WIDTH;
    rec[5] = wid;
  }
}
