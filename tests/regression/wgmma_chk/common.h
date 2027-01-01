#ifndef _WGMMA_CHK_COMMON_H_
#define _WGMMA_CHK_COMMON_H_

#include <stdint.h>

enum : uint32_t { PAIR_F16F32 = 0, PAIR_F16F16, PAIR_BF16F32, PAIR_E4M3F32, PAIR_E5M2F32, PAIR_COUNT };

// What a warp does next. Every warp of every block has its own list.
enum : uint32_t {
  OP_END = 0,
  OP_INIT,      // accumulators from c + p0 (32-bit words [r][lane]), then wgmma fence
  OP_OUT,       // accumulators to out + p0
  OP_MMA,       // wgmma(da, db), commit
  OP_BURST,     // n x 8 wgmmas alternating (da, db), (da2, db2), no wait;
                // p0 != 0: wait_group 0 behind them, cycles before and after to stamps p0 - 1 and p0
  OP_MIXED,     // wgmma(da, db), then one of half the columns (da2, db2); warp p1 reads the other half of
                // the registers, to out + p0, before bar.sync p2, the others execute it between the two
  OP_GROUPS,    // after n cycles 24 wgmmas with a commit each, then wait_group 7, 6 .. 0: cycle of each to stamps 0..7
  OP_EDGE,      // n times a wgmma, 0 .. n-1 instructions, commit, wait_group 0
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
  OP_CALC,      // n turns of calc_turn on four chains from seed p1, results to out + p0
  OP_BEHIND,    // wgmma, the clock, one instruction, the clock: the cycles between the two clock
                // reads to stamp p0; p1 = 0: the instruction names no
                // accumulator, 1-3: it reads one of f0-7, f8-15, f16-31, 4-6: it writes one
  OP_FORMATS,   // chain p1 of kChain n times on the registers from c + p0 (32 of them, then the descriptors of A
                // and B of each input type), registers to out + p2. p3: 1 a commit behind every wgmma, not one
                // at the end; 2 wait_group 0 before the registers are read; from 4 on, p3 >> 2 is the stamp of
                // the start plus one, the next one the end
  OP_COUNT
};

typedef struct {
  uint32_t code, n, p0, p1, p2, p3;
  uint64_t da, db, da2, db2;
} op_t;

constexpr uint32_t kStamps = 8;

// Chains of wgmmas of different types and widths, all on the registers from f0
// on, whatever the one before left there: {pair, N}.
typedef struct { uint32_t pair, n; } link_t;
constexpr uint32_t kChainCount = 3, kLinks = 8;
constexpr link_t kChain[kChainCount][kLinks] = {
  {{PAIR_F16F32, 64}, {PAIR_F16F16, 128}, {PAIR_F16F32, 16}, {PAIR_F16F16, 32},
   {PAIR_BF16F32, 32}, {PAIR_F16F16, 64}, {PAIR_E4M3F32, 16}, {PAIR_E5M2F32, 64}},
  {{PAIR_F16F16, 32}, {PAIR_E4M3F32, 64}, {PAIR_F16F16, 128}, {PAIR_F16F32, 16},
   {PAIR_BF16F32, 16}, {PAIR_F16F16, 32}, {PAIR_BF16F32, 64}, {PAIR_F16F16, 64}},
  {{PAIR_F16F32, 16}, {PAIR_F16F16, 32}, {PAIR_E4M3F32, 16}, {PAIR_F16F16, 32},
   {PAIR_E5M2F32, 16}, {PAIR_BF16F32, 32}, {PAIR_F16F16, 64}, {PAIR_E4M3F32, 32}},
};
// The input type of a pair: f16, bf16, e4m3, e5m2.
constexpr uint32_t kInputs = 4;
constexpr uint32_t input_of(uint32_t pair) { return pair <= PAIR_F16F16 ? 0 : pair - 1; }

// Loads, integer, float and special-register results of one warp: `word` is a
// word of the image (4 KB), `special` the lane's number. The product is exact, so
// that a fused multiply-add gives the same bits.
constexpr uint32_t kChains = 4, kCalcWords = 1024;
inline __attribute__((always_inline)) uint32_t calc_int(uint32_t x, uint32_t word, uint32_t special) {
  return (x ^ word) * 1664525u + special * 2654435761u + 1013904223u;
}
inline __attribute__((always_inline)) float calc_float(float f, uint32_t x) {
  return f * 0.5f + (float)(int32_t)(x >> 4);
}

typedef struct {
  uint64_t ops, prog, c, out, img, stamp, scratch;
  uint32_t pair, n, tnsp_a, tnsp_b, warps;
} __attribute__((aligned(64))) kernel_arg_t;

#endif
