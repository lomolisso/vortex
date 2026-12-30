#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define MAX_WARPS 32
#define LM_DATA   0x100   // after one mbarrier per warp: the loads' destinations, then the stores' sources

typedef struct {
  uint64_t gsrc_addr;
  uint64_t gdst_addr;
  uint64_t err_addr;   // one word per thread: the words it found wrong
  uint32_t loaders;    // warps 0 .. loaders-1 load, the others store
  uint32_t rounds;
  uint32_t copies;     // bulk copies per warp and round
  uint32_t bytes;      // of one copy
} mix_arg_t;

// The word at `i` of the loads' source, and of what copy `c` of storing warp `w` sends.
static inline uint32_t src_word(uint32_t i) { return i * 2654435761u + 1u; }
static inline uint32_t st_word(uint32_t w, uint32_t c, uint32_t i) { return ((w + 1u) << 24) | (c << 16) | i; }

#endif
