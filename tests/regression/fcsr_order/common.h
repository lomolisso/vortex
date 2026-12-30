#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Cases checked per warp; a bit of the result is set when the case was wrong.
enum {
  FO_FLAGS_RAW = 0,  // a flags read sees every older FP op, whatever its latency and lane
  FO_FLAGS_WAR,      // and none of the younger ones
  FO_FRM_WAR,        // a dynamic-rounding op uses the frm in effect before a younger write
  FO_FRM_RAW,        // and the one written by an older write
  FO_BARRIER,        // flags of ops issued before a barrier, read after it
  FO_LAST_THREAD,    // a CSR write takes the highest active thread's value
  FO_FCSR,           // fcsr writes both fields and reads both back
  FO_NUM_CASES,
};

typedef struct {
  uint32_t iters;
  uint32_t pad;
  uint64_t bad_addr;    // per thread: mask of wrong cases
  uint64_t runs_addr;   // per thread: cases run
  uint64_t info_addr;   // per thread: last wrong case, got, expected
} kernel_arg_t;

#endif
