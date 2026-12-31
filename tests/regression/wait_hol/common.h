#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define LINE_BYTES 128
#define ROUNDS     4      // the first one fills the instruction cache
#define WARPS      3
#define SAMPLES    32     // times the other warp takes per round

// What the other warp needs meanwhile.
enum { NEED_SFU, NEED_LSU, NUM_NEEDS };
enum { OP_NONE, OP_SYNC, OP_ARRIVE, OP_WSYNC, OP_FENCE_CTA, OP_FENCE_PROXY, OP_RELEASE, OP_FENCE, NUM_OPS };

typedef struct {
  uint64_t src_addr;   // one line per thread for each round of each op and for the exits
  uint64_t rec_addr;   // rec_t [NUM_NEEDS][2][NUM_OPS][ROUNDS], then the exit's; [1] with a load that misses
  uint64_t sum_addr;   // one per thread
  uint32_t exit_need;  // the need warp 1 has while warp 0 exits
} arg_t;

typedef struct {
  uint32_t op_start;   // warp 0 ahead of the load
  uint32_t op_end;     // warp 0 past the op
  uint32_t gap;        // warp 1's longest time between two samples
} rec_t;

#endif
