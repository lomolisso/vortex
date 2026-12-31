#ifndef _COMMON_H_
#define _COMMON_H_

typedef struct {
  uint32_t num_points;
  uint64_t src_addr;
  uint64_t dst_addr;
  uint32_t atomic;     // add to the word instead of loading it
  uint32_t bytes;      // stores of 1 to 8 bytes and messages, all in I/O memory
  uint64_t io_addr;    // of their area
} kernel_arg_t;

// The area of -b: for each size of 1, 2, 4 and 8 bytes a table whose neighbouring
// elements belong to different harts, then the words of the messages.
#define BYTES_TURNS   4     // elements of a hart in each table
#define MSG_ROUNDS    8
#define MSG_WORDS     4     // of one message
#define MSG_FIELDS    (MSG_WORDS + 2)

static inline uint64_t bytes_value(uint32_t size, uint32_t turn, uint32_t gid) {
  return (0x9e3779b97f4a7c15ull * (1 + gid * 64 + turn * 8 + size)) >> (64 - 8 * size);
}
static inline uint32_t bytes_table(uint32_t size, uint32_t points) {
  return (size - 1) * points * BYTES_TURNS;     // 1 + 2 + 4 = 7 bytes before the last
}
static inline uint32_t msg_value(uint32_t round, uint32_t gid, uint32_t word) {
  return (round << 24) | (gid << 8) | (word + 1);
}

#endif