#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

#if __riscv_xlen == 64
#define TO_F "fmv.d.x "
#define TO_X "fmv.x.d "
#else
#define TO_F "fmv.w.x "
#define TO_X "fmv.x.w "
#endif
#define TMC(r) ".insn r 0x0b, 0, 0, x0, " r ", x0\n\t"
#define S_H(d, s) ".insn r 0x53, 7, 0x20, " d ", " s ", f2\n\t"
#define H_S(d, s, rm) ".insn r 0x53, " rm ", 0x22, " d ", " s ", f0\n\t"

// One block of conversions of every kind, a new format in each cycle, under the
// lane mask of the block; every destination starts as the sentinel. Register use:
// ft0-ft3 operands, fa0-fa7 and ft4-ft9 results.
static inline __attribute__((always_inline)) unsigned long
mix(const hm_in_t& v, unsigned long rm, unsigned long lanes, unsigned long all, unsigned long* x) {
  unsigned long ff;
  const unsigned long sent = (unsigned long)HM_SENTINEL;
  unsigned long x0 = sent, x1 = sent, x2 = sent, x3 = sent;
  __asm__ volatile(
      TO_F "ft0, %[h]\n\t" TO_F "ft1, %[s]\n\t" TO_F "ft2, %[d]\n\t"
      TO_F "fa0, %[z]\n\t" TO_F "fa1, %[z]\n\t" TO_F "fa2, %[z]\n\t" TO_F "fa3, %[z]\n\t" TO_F "fa4, %[z]\n\t"
      TO_F "fa5, %[z]\n\t" TO_F "fa6, %[z]\n\t" TO_F "fa7, %[z]\n\t" TO_F "ft4, %[z]\n\t" TO_F "ft5, %[z]\n\t"
      "csrw frm, %[rm]\n\t"
      "csrw fflags, zero\n\t"
      TMC("%[lanes]")
#if __riscv_xlen == 64
      S_H("fa0", "ft0")
      "fcvt.s.d fa1, ft2\n\t"
      H_S("fa2", "ft1", "7")
      "fcvt.d.s fa3, ft1\n\t"
      H_S("fa4", "ft1", "1")
      "fcvt.l.s %[x0], ft1\n\t"
      S_H("fa5", "ft0")
      "fcvt.s.lu fa6, %[i]\n\t"
      H_S("fa7", "ft1", "3")
      "fcvt.wu.d %[x1], ft2\n\t"
      "fcvt.d.w ft4, %[i]\n\t"
      H_S("ft5", "ft1", "4")
      "fcvt.lu.d %[x2], ft2, rdn\n\t"
      "fcvt.w.s %[x3], ft1, rmm\n\t"
#else
      S_H("fa0", "ft0")
      "fcvt.s.w fa1, %[i]\n\t"
      H_S("fa2", "ft1", "7")
      "fcvt.s.wu fa3, %[i]\n\t"
      H_S("fa4", "ft1", "1")
      "fcvt.w.s %[x0], ft1\n\t"
      S_H("fa5", "ft0")
      "fcvt.s.w fa6, %[i], rup\n\t"
      H_S("fa7", "ft1", "3")
      "fcvt.wu.s %[x1], ft1\n\t"
      "fcvt.s.wu ft4, %[i], rdn\n\t"
      H_S("ft5", "ft1", "4")
      "fcvt.wu.s %[x2], ft1, rdn\n\t"
      "fcvt.w.s %[x3], ft1, rmm\n\t"
#endif
      TMC("%[all]")
      "csrr %[ff], fflags\n\t"
      "csrwi frm, 0\n\t"
      : [ff] "=&r"(ff), [x0] "+&r"(x0), [x1] "+&r"(x1), [x2] "+&r"(x2), [x3] "+&r"(x3)
      : [h] "r"((unsigned long)v.h), [s] "r"((unsigned long)v.s), [d] "r"((unsigned long)v.d), [i] "r"((unsigned long)v.i),
        [z] "r"(sent), [rm] "r"(rm), [lanes] "r"(lanes), [all] "r"(all)
      : "ft0", "ft1", "ft2", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7", "ft4", "ft5");
  __asm__ volatile(TO_X "%0, fa0\n\t" TO_X "%1, fa1\n\t" TO_X "%2, fa2\n\t" TO_X "%3, fa3\n\t" TO_X "%4, fa4"
                   : "=&r"(x[0]), "=&r"(x[1]), "=&r"(x[2]), "=&r"(x[3]), "=&r"(x[4]));
  __asm__ volatile(TO_X "%0, fa5\n\t" TO_X "%1, fa6\n\t" TO_X "%2, fa7\n\t" TO_X "%3, ft4\n\t" TO_X "%4, ft5"
                   : "=&r"(x[5]), "=&r"(x[6]), "=&r"(x[7]), "=&r"(x[8]), "=&r"(x[9]));
  x[10] = x0; x[11] = x1; x[12] = x2; x[13] = x3;
  return ff;
}

// Independent conversions in both directions, two kinds alternating.
#define PASS(A, B) \
  A("fa0", "ft0") B("fa1", "ft1") A("fa2", "ft0") B("fa3", "ft1") A("fa4", "ft0") B("fa5", "ft1") A("fa6", "ft0") B("fa7", "ft1") \
  A("ft2", "ft0") B("ft3", "ft1") A("ft4", "ft0") B("ft5", "ft1") A("ft6", "ft0") B("ft7", "ft1") A("ft8", "ft0") B("ft9", "ft1")
#define LOOP(A, B) \
  __asm__ volatile(TO_F "ft0, %1\n\t" TO_F "ft1, %2\n\t" \
                   "1:\n\t" PASS(A, B) "addi %0, %0, -1\n\t" "bnez %0, 1b\n\t" \
                   : "+r"(n) : "r"(a), "r"(b) \
                   : "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "ft8", "ft9", \
                     "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7")
#define H_S7(d, s) H_S(d, s, "7")
#if __riscv_xlen == 64
#define OTHER_A(d, s) "fcvt.d.s " d ", " s "\n\t"
#define OTHER_B(d, s) "fcvt.s.d " d ", " s "\n\t"
#else
// RV32 has one float format: the other two-register operation of the unit's port.
#define OTHER_A(d, s) "fsgnj.s " d ", " s ", " s "\n\t"
#define OTHER_B(d, s) "fsgnj.s " d ", " s ", " s "\n\t"
#endif

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t block = blockIdx.x, lane = threadIdx.x;
  if (arg->op == HM_MIX) {
    const uint32_t i = block * blockDim.x + lane;
    const hm_in_t v = reinterpret_cast<const hm_in_t*>(arg->in_addr)[i];
    const unsigned long lanes = reinterpret_cast<const uint32_t*>(arg->mask_addr)[block];
    const unsigned long all = blockDim.x == 32 ? 0xfffffffful : (1ul << blockDim.x) - 1;
    auto out = reinterpret_cast<hm_out_t*>(arg->out_addr) + i;
    unsigned long x[HM_OUTS];
    const unsigned long ff = mix(v, arg->rm, lanes, all, x);
    for (int k = 0; k < HM_OUTS; ++k) out->r[k] = x[k];
    out->fflags = (uint32_t)ff;
    return;
  }
  if (arg->op == HM_REFUSE) {
    unsigned long r = 0;
    switch (arg->rm) {
#define X(f7, r2, ok, name) case HM_ENC(f7, r2): __asm__ volatile(TO_F "ft0, %1\n\t.insn r 0x53, 7, " #f7 ", ft1, ft0, f" #r2 "\n\t" TO_X "%0, ft1" : "=r"(r) : "r"(~0xfffffffful | 0x3fc00000ul) : "ft0", "ft1"); break;
    HM_NEIGHBOURS
#undef X
    }
    if (lane == 0) *reinterpret_cast<uint64_t*>(arg->out_addr) = r;
    return;
  }
  unsigned long n = arg->passes;
#if __riscv_xlen == 64
  const unsigned long a = arg->op == HM_RATE_HALF ? 0xffffffffffff3c01ul : 0xffffffff3f801001ul;
  const unsigned long b = arg->op == HM_RATE_HALF ? 0xffffffff3f801001ul : 0x3ff0000000000001ul;
#else
  const unsigned long a = arg->op == HM_RATE_HALF ? 0xffff3c01ul : 0x3f801001ul, b = 0x3f801001ul;
#endif
  const uint64_t t0 = vx_rdcycle_sync();
  if (arg->op == HM_RATE_HALF) LOOP(S_H, H_S7);
  else LOOP(OTHER_A, OTHER_B);
  const uint64_t t1 = vx_rdcycle_sync();
  if (lane == 0) {
    auto out = reinterpret_cast<uint64_t*>(arg->out_addr) + 2 * block;
    out[0] = t0;
    out[1] = t1;
  }
}
