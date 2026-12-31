#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>
#include <vx_cuda_fp.h>

enum {
  HC_FCVT_S_H = 0,  // fcvt.s.h on the raw register value
  HC_FCVT_H_S,      // fcvt.h.s on the raw register value, rounding mode from frm
  HC_LIB_S_H,       // vx_fcvt_s_h
  HC_LIB_H_S,       // vx_fcvt_h_s
  HC_F16_EXTEND,    // _Float16 to float, the compiler's helper call
  HC_F16_TRUNC,     // float to _Float16, the same
  HC_CUDA_H2F,      // __half to float
  HC_CUDA_F2H,      // float to __half
  HC_CUDA_OPS,      // cuda_op
  HC_NUM_OPS,
};

// result: the whole destination register for the two raw operations. fflags: of
// the warp, so of all items of the item's block.
typedef struct {
  uint64_t result;
  uint32_t fflags;
  uint32_t pad;
} hc_out_t;

typedef struct {
  uint32_t op;
  uint32_t rm;
  uint64_t src_addr;  // uint64_t per item
  uint64_t dst_addr;  // hc_out_t per item
} kernel_arg_t;

// The __half operations on operands a, b, c in bits 0, 16 and 32, selected by
// bits 48 and up. The host and the kernel run this same code.
#define HC_CUDA_NUM_OPS 14
static inline __attribute__((always_inline)) uint32_t cuda_op(uint64_t in) {
  const __half a = __ushort_as_half((unsigned short)in), b = __ushort_as_half((unsigned short)(in >> 16)),
               c = __ushort_as_half((unsigned short)(in >> 32));
  switch (in >> 48) {
  case 0:  return __hadd(a, b).__x;
  case 1:  return __hsub(a, b).__x;
  case 2:  return __hmul(a, b).__x;
  case 3:  return __hdiv(a, b).__x;
  case 4:  return hsqrt(a).__x;
  case 5:  return __hfma(a, b, c).__x;
  case 6:  return __hmax(a, b).__x;
  case 7:  return __hmin(a, b).__x;
  case 8:  return __hmax_nan(a, b).__x;
  case 9:  return __hmin_nan(a, b).__x;
  case 10: return __heq(a, b) | (__hne(a, b) << 1) | (__hlt(a, b) << 2) | (__hle(a, b) << 3) | (__hgt(a, b) << 4) | (__hge(a, b) << 5);
  case 11: return __hequ(a, b) | (__hneu(a, b) << 1) | (__hltu(a, b) << 2) | (__hleu(a, b) << 3) | (__hgtu(a, b) << 4) | (__hgeu(a, b) << 5);
  case 12: return __float2half(__vx_half2float_val(a)).__x;
  case 13: return __float2half(__vx_half2float_val(a) * __vx_half2float_val(b) + __vx_half2float_val(c)).__x;
  }
  return 0;
}

#endif
