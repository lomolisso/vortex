#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

// What a thread does in a round is a function of (seed, thread, round) alone,
// so the host replays it and knows every final value.

#define OWN_WORDS   32    // words a thread owns in each of the two word regions
#define OWN_BYTES   64
#define COUNTERS    1024
#define HEADS       16    // ticket counters, a line apart
#define HEAD_WORDS  32
#define MSG_EVERY   4     // rounds from one message, and one ticket, to the next
#define MSG_WORDS   2
#define POLL_LIMIT  (1u << 20)

enum { ERR_OWN_AMO, ERR_OWN_LOAD, ERR_BYTE, ERR_BACK, ERR_ATOMIC, ERR_STALE, ERR_LIMIT, REC_DONE, REC_WORDS };

typedef struct {
  uint32_t rounds;
  uint32_t seed;
  uint32_t threads;     // of the device, a power of two
  uint32_t lanes;       // of a warp
  uint64_t full_addr;   // words of a warp's lanes side by side: whole lines
  uint64_t word_addr;   // words of a warp's lanes apart, SMs mixed in a line
  uint64_t byte_addr;
  uint64_t count_addr;
  uint64_t head_addr;
  uint64_t slot_addr;
  uint64_t msg_addr;
  uint64_t flag_addr;
  uint64_t rec_addr;
} kernel_arg_t;

static inline uint32_t mix(uint32_t x) {
  x ^= x >> 15; x *= 0x2c1b3c6du;
  x ^= x >> 12; x *= 0x297a2d39u;
  return x ^ (x >> 15);
}

static inline uint32_t draw(uint32_t seed, uint32_t who, uint32_t round, uint32_t salt) {
  return mix(mix(who * 0x9e3779b1u + seed) + round * 64 + salt);
}

// What the lanes of a warp have in common in a round.
static inline uint32_t plan(uint32_t seed, uint32_t warp, uint32_t round) { return draw(seed, warp, round, 32); }
static inline uint32_t plan_full(uint32_t p)   { return p & 1; }
static inline uint32_t plan_stores(uint32_t p) { return 1 + (p >> 1) % 3; }

static inline uint32_t apart(uint32_t g, uint32_t threads) { return (g * 13) & (threads - 1); }

// Rises with the round, so a word never goes back.
static inline uint32_t value(uint32_t round, uint32_t n) { return round * 4 + n + 1; }
static inline uint8_t  byte_value(uint32_t g, uint32_t round) { return (uint8_t)(1 + (g * 5 + round * 3) % 255); }
static inline uint32_t msg_value(uint32_t g, uint32_t m, uint32_t j) { return ((m + 1) << 20) ^ (g << 2) ^ j; }

#endif
