#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define MAX_WARPS 32
#define MAX_DEPTH 128

typedef struct {
  uint64_t src_addr;
  uint64_t time_addr;  // per round and SM two words of 64 bits: its clock before and after the timed copies
  uint64_t err_addr;   // one word per thread: the words it found wrong
  uint32_t warps;      // issuing warps of each SM
  uint32_t depth;      // phases under way per warp, each with its barrier and its place
  uint32_t bytes;      // that one phase of a barrier waits for
  uint32_t piece;      // bytes of one copy, a part of `bytes`
  uint32_t piece0;     // the same for SM 0
  uint32_t relaxed;    // the arrives order no earlier access
  uint32_t copies;     // phases per warp and pass, a multiple of depth
  uint32_t passes;     // timed ones; one before them brings the lines into the L2
  uint32_t passes0;    // the same for SM 0
  uint32_t among;      // bit n: SM number n of the GPU runs in the last round
  uint32_t alone;      // rounds: each SM by itself, one after the other, then all together; 0 = all together only
  uint32_t starts;     // rounds of all together
  uint32_t late;       // cycles by which the SMs after SM 0 start later in each of these than in the one before
  uint32_t skew;       // bytes by which the sources of SM 0 miss the 128-byte rows
  uint64_t turn_addr;  // a word: how many SMs have ended their round, over all rounds; then per SM its number in the GPU
} rate_arg_t;

static inline uint32_t src_word(uint32_t i) { return i * 2654435761u + 1u; }

// After the mbarriers, on a 128-byte line: a copy's destination rows are whole.
static inline uint32_t data_off(uint32_t warps, uint32_t depth) { return (warps * depth * 8 + 127) & ~127u; }

#endif
