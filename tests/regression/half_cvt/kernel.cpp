#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

#if __riscv_xlen == 64
#define FMV_F_X "fmv.d.x"
#define FMV_X_F "fmv.x.d"
#else
#define FMV_F_X "fmv.w.x"
#define FMV_X_F "fmv.x.w"
#endif

// The flags are cleared before and read after in program order, by the same
// assembly block, so that the compiler cannot move another operation between.
#define RAW(insn)                                                              \
  __asm__ volatile(FMV_F_X " %0, %3\n\t"                                       \
                   "csrw frm, %4\n\t"                                          \
                   "csrw fflags, zero\n\t"                                     \
                   insn "\n\t"                                                 \
                   "csrr %2, fflags\n\t"                                       \
                   "csrwi frm, 0\n\t"                                          \
                   FMV_X_F " %1, %0\n\t"                                       \
                   : "=&f"(f), "=&r"(res), "=&r"(ff)                           \
                   : "r"((unsigned long)in), "r"((unsigned long)arg->rm))

static inline __attribute__((always_inline)) float bits_f(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
static inline __attribute__((always_inline)) uint32_t f_bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t in = reinterpret_cast<const uint64_t*>(arg->src_addr)[i];
  auto out = reinterpret_cast<hc_out_t*>(arg->dst_addr) + i;
  unsigned long res = 0, ff = 0;
  float f;
  switch (arg->op) {
  case HC_FCVT_S_H: RAW(".insn r 0x53, 7, 0x20, %0, %0, f2"); break;
  case HC_FCVT_H_S: RAW(".insn r 0x53, 7, 0x22, %0, %0, f0"); break;
  case HC_LIB_S_H:  res = f_bits(vx_fcvt_s_h((uint16_t)in)); break;
  case HC_LIB_H_S:  res = vx_fcvt_h_s(bits_f((uint32_t)in)); break;
  case HC_F16_EXTEND: {
    _Float16 h;
    uint16_t u = (uint16_t)in;
    __builtin_memcpy(&h, &u, 2);
    res = f_bits((float)h);
  } break;
  case HC_F16_TRUNC: {
    _Float16 h = (_Float16)bits_f((uint32_t)in);
    uint16_t u;
    __builtin_memcpy(&u, &h, 2);
    res = u;
  } break;
  case HC_CUDA_H2F: {
    __half_raw r;
    r.x = (uint16_t)in;
    res = f_bits((float)__half(r));
  } break;
  case HC_CUDA_F2H: res = __half(bits_f((uint32_t)in)).__x; break;
  case HC_CUDA_OPS: res = cuda_op(in); break;
  default: break;
  }
  out->result = res;
  out->fflags = (uint32_t)ff;
}
