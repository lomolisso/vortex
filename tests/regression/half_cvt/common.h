#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

enum {
  HC_FCVT_S_H = 0,  // fcvt.s.h on the raw register value
  HC_FCVT_H_S,      // fcvt.h.s on the raw register value, rounding mode from frm
  HC_LIB_S_H,       // vx_fcvt_s_h
  HC_LIB_H_S,       // vx_fcvt_h_s
  HC_F16_EXTEND,    // _Float16 to float, the compiler's helper call
  HC_F16_TRUNC,     // float to _Float16, the same
  HC_CUDA_H2F,      // __half to float
  HC_CUDA_F2H,      // float to __half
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

#endif
