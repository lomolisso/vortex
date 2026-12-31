#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// The producer's one access before its release.
#define OP_ST    0   // sd
#define OP_AMO   1   // amoswap.d without a result
#define OP_LD    2   // ld; the consumer overwrites the word once released
#define OP_BULK  3   // bulk store to global memory and its wait_group
#define NUM_OPS  4

#define AT_OWN   0   // DATA in the producer's own shared memory
#define AT_PEER  1   // DATA in the other SM's shared memory
#define AT_GLOB  2   // DATA in global memory
#define NUM_AT   3

#define REL_RL   0   // amoswap.d.rl of a flag word per lane
#define REL_ARR  1   // mbarrier arrive of every lane
#define NUM_REL  2

#define TO_WARP  0   // the consumer is another warp of the producer's SM
#define TO_SM    1   // the consumer is a warp of the other SM
#define NUM_TO   2

#define NT       32
#define GAPS     9   // 0..8 instructions between the access and the release
#define LEADS    7   // steps of idle time between the fence and the access

typedef struct {
  uint64_t out_addr;    // OUT_WORDS per lane of the producer, then of the consumer
  uint64_t data_addr;   // NT doublewords, then the noise lines
  uint32_t op, at, rel, to;
  uint32_t rounds;
  uint32_t noise;
} rel_arg_t;

#define OUT_RAN    0
#define OUT_CORE   1
#define OUT_ERRS   2
#define OUT_ROUND  3   // of the first error
#define OUT_GOT    4   // the word read there
#define OUT_LATE   5   // rounds given up on
#define OUT_NOISE  6
#define OUT_CYCLES 7
#define OUT_WORDS  8

// Doublewords of each block's shared memory.
#define LM_DATA   0
#define LM_FLAG   64
#define LM_OBJ    128
#define LM_ACK    192
#define LM_DONE   256
#define LM_SRC    320
#define LM_NOISE  512
#define LM_WORDS  1024

#define NOISE_STEP  4096   // bytes: the noise stays on the L1 bank of DATA's first line
#define NOISE_LINES 512
#define DATA_BYTES  (NOISE_STEP * (NOISE_LINES + 1))

// The split mode (split_k): every warp has two loads open whose packets are
// answered far apart, half of the lanes from cold global lines.
#define SPLIT_BLOCKS 4
#define SPLIT_WARPS  8
#define SPLIT_ROUNDS 18   // 3 waits x 2 halves x 3; the first 6 warm the code
#define SPLIT_WARM   6
#define SPLIT_LINES  (SPLIT_BLOCKS * SPLIT_WARPS * (SPLIT_ROUNDS + 1) * 2)
#define SPLIT_BYTES  (SPLIT_LINES * 128)
#define SPLIT_WORD(i) (0xC01D000000000000ull | (i))   // doubleword i of the cold lines

// OUT_WORDS per warp.
#define SP_RAN   0
#define SP_VAL   1   // lanes that loaded a wrong value
#define SP_REG   2   // lanes whose registers a former block's load changed
#define SP_NONE  3   // shortest time to the loads' values with no wait
#define SP_WSYNC 4   // longest behind a warp sync
#define SP_BAR   5   // longest behind a barrier

#endif
