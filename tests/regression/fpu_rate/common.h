#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

enum { OP_FDIV_S = 0, OP_FSQRT_S = 1, OP_FDIV_D = 2, OP_FSQRT_D = 3, OP_FMADD_S = 4, OP_COUNT = 5 };

// Independent operations, each on its own operand pair, and their repeats in one loop pass.
#define RATE_OPS 8
#define LOOP_REPS 4
// Dependent operations of one loop pass.
#define CHAIN_OPS 32
// Loop passes of the untimed run before the timed one, which brings the loop into the caches.
#define WARM_PASSES 1

// Per warp: {start cycle, end cycle, loop passes, issue width, hardware warp}.
#define REC_WORDS 5

typedef struct {
  uint64_t in_addr;   // uint64_t[threads][2][RATE_OPS]: operand bits, single precision NaN-boxed
  uint64_t out_addr;  // uint64_t[threads][RATE_OPS]: result bits
  uint64_t rec_addr;  // uint64_t[warps][REC_WORDS]
  uint64_t pass_addr; // size_t[warps][max_passes]: the cycle at which each loop pass ended
  uint32_t max_passes;
  uint32_t op;
  uint32_t length;    // independent operations: cycles to keep going; chained: loop passes
  uint32_t chain;     // each operation takes the one before it as an operand
} kernel_arg_t;

#endif
