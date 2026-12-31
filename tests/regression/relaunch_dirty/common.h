#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint64_t in;
  uint64_t out;
  uint64_t fill;
  uint64_t stamps;  // [warps][3]: cycle counter at the first and after the last access, SM
  uint32_t words;
  uint32_t step;    // 1: every word of out, n: one word in n; fill alike
  uint32_t seed;
} kernel_arg_t;

#endif
