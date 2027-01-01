#ifndef _TRAFFIC_HAND_COMMON_H_
#define _TRAFFIC_HAND_COMMON_H_

#include <stdint.h>

#define LINE 128
#define LINES_PER_ROUND 3

typedef struct {
  uint32_t rounds;     // per warp
  uint64_t gmem_addr;  // [SMs][warps][rounds][LINES_PER_ROUND] lines
} kernel_arg_t;

#endif
