#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define MAX_RANKS   8
#define COUNTERS    4       // per block, added to by the other blocks
#define TILE_ELEMS  1000    // uint32 per copy
#define TILE_STRIDE 4096
#define TILE_SHIFT  16      // a copy starts here in its slot: no line of it lies whole but in the middle
#define SLOTS       2       // landing slots per sender
#define DESC_SLOT   0
#define LINE_WORDS  32

// A block's local memory: the mbarrier, the counters, one word per thread of
// every rank, then the landing slots by sender and slot.
#define LM_MBAR     0
#define LM_COUNT    64
#define LM_WORDS    128

#define REC_ERRS    0       // wrong values read back from another SM or from global memory
#define REC_DONE    1
#define REC_START   2       // cycles, by thread
#define REC_END     3
#define REC_WORDS   4

typedef struct {
  uint64_t rec_addr;
  uint64_t dump_addr;
  uint64_t glob_addr;
  uint32_t k;               // blocks of the cluster, each on its own SM
  uint32_t threads;         // per block
  uint32_t copies;          // per block, a multiple of k - 1
  uint32_t iters;           // per thread of the other warps, a multiple of k - 1
  uint32_t lm_tiles;
  uint32_t lm_bytes;
} cross_arg_t;

static inline uint32_t mix32(uint32_t a, uint32_t b) {
  uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  return h;
}

static inline uint32_t glob_word(uint32_t i)               { return mix32(0x61u, i); }
static inline uint32_t src_word(uint32_t i)                { return mix32(0xD2u, i); }
static inline uint32_t canary(uint32_t r, uint32_t w)      { return mix32(0xCA00u + r, w); }
static inline uint32_t word_val(uint32_t r, uint32_t t, uint32_t i) { return mix32(0x570000u + r * 4096u + t, i); }

// The i-th access or copy of rank r goes to the other ranks in turn.
static inline uint32_t target(uint32_t r, uint32_t i, uint32_t k) { return (r + 1 + i % (k - 1)) % k; }

#endif
