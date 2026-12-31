#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define SJ_CASES 14

typedef struct {
  uint32_t passes;
  uint32_t pad;
  uint64_t in_addr;   // uint32_t {case, a, b} per thread
  uint64_t out_addr;  // uint32_t per thread and pass
} kernel_arg_t;

// Every case is a few register operations: nothing the compiler must keep in order.
// The host evaluates the same function.
static inline __attribute__((always_inline)) uint32_t sj_eval(uint32_t c, uint32_t a, uint32_t b) {
  uint32_t r = a;
  switch (c) {
  case 0: r = a + b; break;
  case 1: r = a * 0xffff0013u + 7; break;
  case 2: r = (a ^ b) >> 3; break;
  case 3: r = (a | 0xffff0000u) - b; break;
  case 4: r = (a & b) * 5; break;
  case 5: r = (a << 7) ^ (b >> 5); break;
  case 6: r = a - (b | 0x7f800000u); break;
  case 7: r = (uint32_t)(((uint64_t)a * b) >> 32); break;
  case 8: r = ~a + (b << 2); break;
  case 9: r = (a >> 9) | (b << 23); break;
  case 10: r = (a + 0x12345678u) ^ b; break;
  case 11: r = a * b + 1; break;
  case 12: r = (a & 0xffff8000u) + (b & 0x7fff); break;
  case 13: r = (b - a) ^ 0xffff0000u; break;
  }
  return r;
}

#endif
