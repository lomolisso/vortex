#ifndef _FFT_TRANSPOSE_COMMON_H_
#define _FFT_TRANSPOSE_COMMON_H_

#include <stdint.h>

constexpr uint32_t kColumns = 8; // columns a block transforms together: 64 bytes of a row

typedef struct {
  uint64_t src, dst;
  uint64_t w1024;      // e^(-2 pi i k / 1024), k < 1024
  uint64_t w_n;        // e^(-2 pi i k / N), k < 1024
  uint32_t len;        // points per column
  uint32_t columns;
  uint32_t n_step;     // 2^20 / N
  uint32_t pad;
} kernel_arg_t;

#endif
