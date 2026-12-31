#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// One launch per operation, on halves a, b, c in bits 0, 16 and 32 of each item.
#define HO_OPS(X) \
  X(ADD, __hadd(a, b).__x)   X(SUB, __hsub(a, b).__x)   X(MUL, __hmul(a, b).__x) \
  X(DIV, __hdiv(a, b).__x)   X(SQRT, hsqrt(a).__x)      X(FMA, __hfma(a, b, c).__x) \
  X(MAX, __hmax(a, b).__x)   X(MIN, __hmin(a, b).__x) \
  X(MAXN, __hmax_nan(a, b).__x) X(MINN, __hmin_nan(a, b).__x) \
  X(CMP, __heq(a, b) | (__hne(a, b) << 1) | (__hlt(a, b) << 2) | (__hle(a, b) << 3) | (__hgt(a, b) << 4) | (__hge(a, b) << 5)) \
  X(CMPU, __hequ(a, b) | (__hneu(a, b) << 1) | (__hltu(a, b) << 2) | (__hleu(a, b) << 3) | (__hgtu(a, b) << 4) | (__hgeu(a, b) << 5)) \
  X(MACF, f_bits(__vx_half2float_val(a) * __vx_half2float_val(b) + __vx_half2float_val(c))) \
  X(TOF, f_bits(__half2float(a)))

enum {
#define X(n, e) HO_##n,
  HO_OPS(X)
#undef X
  HO_NUM
};

typedef struct {
  uint32_t op;
  uint32_t pad;
  uint64_t in_addr;   // uint64_t per item
  uint64_t out_addr;  // uint32_t per item
} kernel_arg_t;

#endif
