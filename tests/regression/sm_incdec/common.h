#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Shared memory of the block: one row of the SM array, then one 32-bit word per
// thread. The row holds two mbarriers with the inc and the dec counter as the
// two halves of the doubleword between them.
enum {
  W_MBAR_A = 0,
  W_COUNT  = 1,  // low half: inc counter, high half: dec counter
  W_MBAR_B = 2,
  W_OWN    = 16  // 32-bit words 32, 33, ...
};

typedef struct {
  uint32_t rounds;     // a multiple of 3
  uint32_t inc_limit;
  uint32_t dec_limit;
  uint32_t arrives;    // arrivals per mbarrier before the closing one
  uint64_t inc_addr;   // u32 per limit value: how often inc returned it
  uint64_t dec_addr;   // the same for dec
  uint64_t own_addr;   // u32[threads]: each thread's own word at the end
  uint64_t bad_addr;   // u32[threads]: own-word results that were wrong
  uint64_t row_addr;   // u64[8]: row before and after the closing arrives, flags
} arg_t;

#endif
