#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define FENCE_MODE_VECADD  0
#define FENCE_MODE_STORM   1
#define FENCE_MODE_CLUSTER 2
#define FENCE_MODE_ORDER   3

// Order mode: a message is order_lines() scattered stores to lines 128 bytes
// apart, the upper 64-byte half of each. No line is used twice.
// Two lanes store bytes 9 apart, which one request carries with a byte mask;
// every byte between the stores must keep ORDER_FILL.
#define ORDER_FILL    0xA5
#define ORDER_LINES   16
#define ORDER_STRIDE  128
#define ORDER_SPREAD_LINES 64

// With -s the messages are spread so that all their lines have the last of the
// cache's slices as their home, and the flags have others. The cores that pass
// no message keep that slice busy with ORDER_FLOOD_LINES lines of their own, and
// a message has ORDER_SPREAD_LINES stores, so that they are still on their way
// when a fence that asks another slice has come back and the reader has the flag.
#define ORDER_FLOOD_LINES 4096

// Per-thread record of the order mode.
#define ORDER_REC_DONE     0  // 1 writer, 2 reader
#define ORDER_REC_STALE    1  // reader: bytes read after the flag that were still old
#define ORDER_REC_TIMEOUT  2  // reader: messages whose flag never came
#define ORDER_REC_WORDS    4

static inline uint32_t order_lines(uint32_t slices) {
  return (slices > 1) ? ORDER_SPREAD_LINES : ORDER_LINES;
}

// Line n homed in the last of the slices, for lines of 64 or 128 bytes.
static inline uint32_t order_line(uint32_t n, uint32_t slices) {
  return ((n + 1) * slices - 1) * ORDER_STRIDE + 64;
}

static inline uint32_t order_offset(uint32_t round, uint32_t line, uint32_t lane, uint32_t slices) {
  return order_line(round * order_lines(slices) + line, slices) + (lane * 9) % 64;
}

static inline uint8_t order_value(uint32_t round, uint32_t line, uint32_t lane) {
  return (uint8_t)(1 + (round * 7 + lane) % 64 + line);  // never ORDER_FILL
}

// One 256-byte line per block, wider than any cache line.
#define CLUSTER_LINE_WORDS 64

// Per-block record of the cluster mode, written by lane 0.
#define CLUSTER_REC_CORE     0  // vx_core_id()
#define CLUSTER_REC_RANK     1  // rank in the cluster
#define CLUSTER_REC_STALE    2  // stale words read, summed over the warp
#define CLUSTER_REC_TIMEOUT  3  // rounds whose flag never came
#define CLUSTER_REC_CFENCE   4  // cycles of the vx_fence_cluster() loop
#define CLUSTER_REC_GFENCE   5  // cycles of the vx_fence() loop
#define CLUSTER_REC_DONE     6  // 1 once the block finished
#define CLUSTER_REC_WORDS    8

static inline uint32_t cluster_tag(uint32_t round, uint32_t block, uint32_t lane) {
  return ((round + 1) << 16) ^ (block << 8) ^ lane;
}

// The cluster mode's argument; mode sits where kernel_arg_t has it.
typedef struct {
  uint32_t mode;
  uint32_t rounds;        // messages each block of a pair sends
  uint32_t fences;        // iterations of each timed fence loop
  uint32_t bound;         // polls of a flag before giving up
  uint32_t num_threads;
  uint64_t data_addr;     // one line per block
  uint64_t flag_addr;     // one line per block
  uint64_t scratch_addr;  // one line per block, stored to before every timed fence
  uint64_t rec_addr;      // CLUSTER_REC_WORDS per block
} cluster_arg_t;

// Storm control block: one word per 256-byte line, wider than any cache line,
// so no two control words share a line at any level.
#define STORM_LINE_WORDS  64
#define STORM_STARTED     (0 * STORM_LINE_WORDS)
#define STORM_DONE        (1 * STORM_LINE_WORDS)
#define STORM_COUNTER     (2 * STORM_LINE_WORDS)
#define STORM_CTRL_WORDS  (3 * STORM_LINE_WORDS)

// The timer loads one fresh line per iteration, a word per lane.
#define STORM_ITER_WORDS  STORM_LINE_WORDS

// Per-thread storm record, written once at the end.
#define STORM_REC_KIND    0  // STORM_KIND_*
#define STORM_REC_COUNT   1  // timer: iterations; fencer: fences issued
#define STORM_REC_FLAG    2  // timer: fencer lanes running at its start; fencer: saw the done flag
#define STORM_REC_CYCLES  3  // timer: timed-phase cycles; fencer: cycles it ran
#define STORM_REC_MAXLAT  4  // timer: slowest iteration in cycles
#define STORM_REC_ERRORS  5  // timer: wrong load values
#define STORM_REC_WAIT    6  // timer: cycles waiting for the fencers to start
#define STORM_REC_SEEN    7  // fencer: counter read after its acquire fence
#define STORM_REC_LAST    8  // fencer: counter read in its last pass
#define STORM_REC_WORDS   16

#define STORM_KIND_TIMER  1u
#define STORM_KIND_FENCER 2u
#define STORM_KIND_IDLE   3u
#define STORM_UNWRITTEN   0xFFFFFFFFu

static inline uint32_t storm_value(uint32_t iter, uint32_t lane) {
  return 0x51000000u ^ (iter << 8) ^ lane;
}

typedef struct {
  uint32_t mode;
  uint32_t num_tasks;
  uint32_t task_size;
  uint32_t storm_iters;   // timed load+AMO iterations of each timer lane
  uint32_t storm_fencers; // fencing warps
  uint32_t storm_budget;  // cycles the timer may take, and a fencer waits for it
  uint64_t src0_addr;
  uint64_t src1_addr;
  uint64_t dst_addr;
  uint64_t ctrl_addr;
  uint64_t rec_addr;
  uint64_t flood_addr;    // order mode: lines of the cores that pass no message
  uint32_t order_slices;  // order mode: slices the messages' lines are apart
} kernel_arg_t;

#endif
