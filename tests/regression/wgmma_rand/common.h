#ifndef _WGMMA_RAND_COMMON_H_
#define _WGMMA_RAND_COMMON_H_

#include <stdint.h>

enum : uint32_t { PAIR_F16F32 = 0, PAIR_F16F16, PAIR_BF16F32, PAIR_E4M3F32, PAIR_E5M2F32, PAIR_COUNT };

// What a warp does next. Every warp of every block has its own list.
enum : uint32_t {
  OP_END = 0,
  OP_INIT,      // accumulators from c + p0 (32-bit words [r][lane]), then wgmma fence
  OP_OUT,       // accumulators to out + p0
  OP_MMA,       // wgmma(da, db), commit
  OP_BURST,     // n x 8 wgmmas alternating (da, db), (da2, db2), no wait
  OP_WAIT0,
  OP_WAIT1,
  OP_SPIN,      // n cycles
  OP_BAR,       // bar.sync id p0, n warps
  OP_FBLK,      // threadfence_block
  OP_FGLB,      // threadfence
  OP_PROXY,     // fence.proxy.async
  OP_COPY,      // n bytes by stores: shared p0 <- image + p1; this warp is p2 of p3
  OP_MBINIT,    // mbarrier at shared p0
  OP_TMA,       // n bytes by a bulk copy: shared p0 <- image + p1, completes on mbarrier p2
  OP_MBWAIT,    // mbarrier p0, parity p1
  OP_STAMP,     // cycle into stamp p0
  // n turns of an access whose latency is timed; the longest goes to stamp p2, the turns to p2 + 1
  OP_LSH,       // shared loads, rows from p0
  OP_LGL,       // global loads that miss L1
  OP_SSH,       // shared stores + fence
  OP_ASH,       // shared atomics
  OP_TMALOOP,   // 4 x 2 KB bulk loads to p0, mbarrier p1
  OP_BSTORE,    // 2 KB bulk store from p0 + bulk wait
  OP_SFLOOD,    // shared stores without any wait
  OP_LFLOOD,    // eight shared loads in flight
  OP_ARRIVE,    // arrive on the mbarrier at shared p0
  OP_COUNT
};

typedef struct {
  uint32_t code, n, p0, p1, p2, p3;
  uint64_t da, db, da2, db2;
} op_t;

constexpr uint32_t kStamps = 8;

typedef struct {
  uint64_t ops, prog, c, out, img, stamp, scratch;
  uint32_t pair, n, tnsp_a, tnsp_b, warps;
} __attribute__((aligned(64))) kernel_arg_t;

#endif
