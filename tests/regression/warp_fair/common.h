#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

enum { MODE_SPIN = 0, MODE_RATE = 1, MODE_SFU = 2, MODE_STORE = 3, MODE_CSR = 4, MODE_COUNT = 5 };

// Instructions of one loop pass besides the loop's own handful: adds in the spin
// and rate loops, counter reads or loads in the others.
#define SPIN_OPS 28
#define RATE_OPS 13
#define UNIT_OPS 8

// Per warp: {start cycle, end cycle, loop passes, flag seen, issue width, hardware warp}.
#define REC_WORDS 6

typedef struct {
  uint64_t rec_addr;  // uint64_t[SMs][warps][REC_WORDS]
  uint32_t mode;
  uint32_t setter;    // warp that sets the flag
  uint32_t work;      // passes the setter makes first
  uint32_t length;    // passes a waiting warp makes at most; rate: cycles to keep going
} kernel_arg_t;

#endif
