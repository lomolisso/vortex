#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define LINE_BYTES 128
#define ROUNDS     4      // the first one fills the instruction cache
#define COLD       16     // threads whose access misses; the others hit

// The older access of the warp. The *_X0 forms drop their result.
enum { OLD_NONE, OLD_LOAD, OLD_LOAD_X0, OLD_AMO, OLD_AMO_X0, NUM_OLDS };
enum { OP_USE, OP_RELEASE, OP_FENCE_CTA, OP_WSYNC, NUM_OPS };

typedef struct {
  uint64_t cold_addr;  // a line per cold thread for each round of each pair
  uint64_t warm_addr;  // a word per thread
  uint64_t time_addr;  // uint32_t [NUM_OLDS][NUM_OPS][ROUNDS]
} arg_t;

#endif
