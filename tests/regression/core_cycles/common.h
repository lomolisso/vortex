#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define LINE_BYTES 64

typedef struct {
  uint32_t num_threads;
  uint32_t blocks;
  uint32_t lines;      // lines each thread copies
  uint32_t spin;       // block b first runs b * spin cycles
  uint64_t key;
  uint64_t src_addr;
  uint64_t dst_addr;
  uint64_t rec_addr;   // rec_t per warp
} arg_t;

typedef struct {
  uint64_t core;       // core id + 1
  uint64_t start, end; // mcycle
} rec_t;

#endif
