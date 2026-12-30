#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

typedef struct {
  uint64_t out_addr;   // one word per lane of every block, `stride` lanes per block
  uint32_t stride;
} kernel_arg_t;

#endif
