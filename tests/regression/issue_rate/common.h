#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

enum { UNIT_ALU = 0, UNIT_FPU = 1, UNIT_LOAD = 2, UNIT_STORE = 3, UNIT_COUNT = 4 };

// Independent instructions, each with its own result register, and their repeats in one loop pass.
#define BODY_OPS 8
#define BODY_REPS 32
// With the four instructions that close a pass: two counter reads, an addition, the branch.
#define PASS_INSTRS (BODY_OPS * BODY_REPS + 4)
#define WORD_BYTES 4

// At one end of the window: the first end of a loop pass after it, the warp instructions that the
// SM had completed then, and the passes that this warp had done.
typedef struct {
  uint64_t cycle, instrs, passes;
} mark_t;

typedef struct {
  mark_t mark[2];
  uint64_t wid;
  uint64_t issue_width;
  uint64_t datapath_bytes; // what the shared memory moves per cycle
} rec_t;

typedef struct {
  uint64_t out_addr;   // int32_t[threads][BODY_OPS]: the last results, the stored words for the stores
  uint64_t rec_addr;   // rec_t[warps]
  uint64_t start_addr; // uint64_t: first cycle of the window, written by the kernel
  uint32_t unit;
  uint32_t slices;     // issue slices whose warps take part
  uint32_t window;     // cycles
} kernel_arg_t;

static inline int32_t operand(uint32_t tid, uint32_t k) { return (int32_t)(tid * 7 + k * 1000 + 3); }

#endif
