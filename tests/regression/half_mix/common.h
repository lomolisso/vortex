#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define HM_OUTS 14      // conversions of the mixed block
#define HM_UNROLL 16    // conversions of one pass of a rate loop

enum { HM_MIX = 0, HM_RATE_HALF, HM_RATE_OTHER, HM_REFUSE };

// Operand registers of one lane, as raw bits.
typedef struct { uint64_t h, s, d, i; } hm_in_t;

typedef struct {
  uint64_t r[HM_OUTS];  // destination registers
  uint32_t fflags;      // of the warp after the block
  uint32_t pad;
} hm_out_t;

typedef struct {
  uint32_t op;
  uint32_t rm;
  uint32_t passes;
  uint32_t pad;
  uint64_t in_addr;    // hm_in_t per lane; rate loops: none
  uint64_t mask_addr;  // uint32_t per block: lanes that execute the block of conversions
  uint64_t out_addr;   // hm_out_t per lane; rate loops: uint64_t {start, end} per block
} kernel_arg_t;

// Operations of the group fcvt.<format>.<format>: X(funct7, rs2, exists, name).
// The four that exist must complete; the others must stop the simulator.
#define HM_NEIGHBOURS \
  X(0x20, 1, 1, "fcvt.s.d") X(0x20, 2, 1, "fcvt.s.h") X(0x21, 0, 1, "fcvt.d.s") X(0x22, 0, 1, "fcvt.h.s") \
  X(0x20, 0, 0, "reserved") X(0x20, 3, 0, "fcvt.s.q") X(0x20, 4, 0, "fround.s") X(0x20, 6, 0, "fcvt.s.bf16") \
  X(0x21, 1, 0, "reserved") X(0x21, 2, 0, "fcvt.d.h") X(0x21, 3, 0, "fcvt.d.q") X(0x21, 4, 0, "fround.d") \
  X(0x22, 1, 0, "fcvt.h.d") X(0x22, 2, 0, "reserved") X(0x22, 3, 0, "fcvt.h.q") X(0x22, 4, 0, "fround.h") X(0x22, 8, 0, "fcvt.bf16.s")
#define HM_ENC(f7, r2) ((f7) << 8 | (r2))

#define HM_SENTINEL 0x7ff1234589abcdefull

#endif
