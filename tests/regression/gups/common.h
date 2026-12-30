#ifndef _GUPS_COMMON_H_
#define _GUPS_COMMON_H_

#include <stdint.h>

// HPCC RandomAccess: the update stream is a linear-feedback shift register
// over GF(2), a(i+1) = (a(i) << 1) ^ (a(i) < 0 ? POLY : 0).
#define GUPS_POLY 0x0000000000000007ULL

constexpr uint32_t kBlockThreads = 1024;

// table: uint64 [table_mask + 1]; starts: uint64 [threads], each thread's
// first stream value.
typedef struct {
  uint64_t table, starts, table_mask;
  uint32_t updates_per_thread;
} kernel_arg_t;

#endif
