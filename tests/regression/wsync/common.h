#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// Source buffer layout: WSYNC_BUF_LINES cache lines, each WSYNC_LINE_WORDS
// uint32_t words (= one 128-byte cache line).  Total buffer = 512 KiB, which
// is twice the SM's 256 KiB array that holds the L1, so the loads of an iteration miss.
#define WSYNC_BUF_LINES  4096u
#define WSYNC_LINE_WORDS 32u

typedef struct {
  uint32_t failures;
  uint32_t first_iteration;
  uint32_t baseline_gap;
  uint32_t raw_cycle;
  uint32_t sync_cycle;
  uint32_t gap;
  uint32_t checksum;
} lane_result_t;

typedef struct {
  uint32_t num_threads;
  uint32_t iterations;
  uint64_t src_addr;
  uint64_t results_addr;
} kernel_arg_t;

#endif
