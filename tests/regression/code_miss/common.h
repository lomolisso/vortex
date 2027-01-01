#ifndef _CODE_MISS_COMMON_H_
#define _CODE_MISS_COMMON_H_

#include <stdint.h>

#define LINE  64
#define LINES 512   // 32 KB: twice the instruction cache
#define NEAR  64    // 4 KB: within every cache

enum { CODE_COLD, CODE_L2, CODE_L1, FULL_COLD, FULL_L2, DATA_COLD, DATA_L2, DATA_L1, STEPS };

typedef struct {
  uint64_t list_addr;   // LINES lines, each holds the address of the next
  uint64_t out_addr;    // per warp [STEPS] cycles, then the end of the chase
} kernel_arg_t;

#endif
