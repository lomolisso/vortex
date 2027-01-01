#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// The ranks of a cluster, one block of one warp on each SM; the fourth idles.
#define WRITER  0
#define FLOODER 1        // in the writer's CPC
#define READER  2        // in another CPC
#define RANKS   4

#define WRITE_STORES 0   // every lane of the writer stores its words
#define WRITE_BULK   1   // one bulk store from shared memory, then wait_group

#define SIGNAL_MBAR  0   // arrive on the reader's mbarrier through the window
#define SIGNAL_COPY  1   // a bulk copy into the reader completes its mbarrier

typedef struct {
  uint64_t data_addr;    // rounds x bytes, zero at launch; one region per round
  uint64_t flood_addr;   // FLOOD_LINES lines
  uint64_t out_addr;     // OUT_WORDS per block
  uint32_t rounds;       // the first half releases at cluster scope, the rest does not
  uint32_t bytes;        // per round, a multiple of 128
} publish_arg_t;

#define OUT_RAN      0
#define OUT_RANK     1
#define OUT_CORE     2
#define OUT_STALE    3   // reader: old words read in rounds with the release
#define OUT_CONTROL  4   // reader: old words read in rounds without it
#define OUT_ROUNDS   5   // reader: control rounds with an old word
#define OUT_WORDS    8

// Doubleword indexes in each block's shared memory.
#define LM_FULL   0      // the reader's: the round's data is written
#define LM_EMPTY  1      // the writer's: the reader has read it
#define LM_NOTE   2      // the 16 bytes that SIGNAL_COPY moves, and where they land
#define LM_NOTE_D 4
#define LM_COUNTS 6      // the reader's CNT_* words
#define LM_STOP   8      // the flooder's: the reader has read the last round
#define LM_DATA   16     // the bulk store's source

#define CNT_STALE    0
#define CNT_CONTROL  1
#define CNT_ROUNDS   2

#define FLOOD_LINES  256 // of 128 bytes

#define HOLD_READS   1024 // exit_hold: reads of the cycle counter while the other warp exits

#define COST_ITERS   16  // fence_cost: per iteration the cycles of a fence alone and behind a store

static inline uint32_t publish_word(uint32_t round, uint32_t i) {
  return ((round + 1) << 20) | (i + 1);
}

#endif
