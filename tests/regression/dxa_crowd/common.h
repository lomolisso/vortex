#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define MAX_WARPS 16
#define LANES     32
#define SLOTS     12   // tensors behind descriptor slots; the numbers above them are tensor maps
#define MAPS      20   // more than the engine caches

enum { K_NONE, K_BLOAD, K_TLOAD, K_BPREFETCH, K_TPREFETCH, K_COPY, K_STORE };

typedef struct {
  uint32_t kind;
  uint32_t dst;     // offset in the block's shared memory (a store: of its source)
  uint32_t size;    // bytes; bulk kinds
  uint32_t slot;    // tensor kinds: the descriptor, or SLOTS + the map
  int32_t  c[3];    // tensor kinds: the box's first element
  uint32_t mask;    // multicast: the receiving ranks; 0 = none
  uint32_t rank;    // the receiving block through the cluster window; ~0 = the issuer, by a local address
  uint32_t src;     // K_COPY: offset of the source in the issuer's shared memory
  uint64_t gaddr;   // bulk kinds: the global address
} job_t;

// What a warp needs for one round, kept in shared memory so that the jobs follow each other closely.
typedef struct {
  uint32_t tx;            // bytes that land for this warp
  uint32_t jobs;
  uint32_t probe[LANES];  // offsets of words that are read as soon as the phase ends
  uint32_t pad[2];
} round_t;

typedef struct {
  uint64_t image_addr;  // per block its shared memory before the first round
  uint64_t dump_addr;   // per block, warp and round the warp's region after the round
  uint64_t probe_addr;  // per block, warp and round LANES words
  uint64_t final_addr;  // per block its shared memory after the last round
  uint64_t err_addr;    // per thread one word
  uint64_t maps_addr;   // MAPS tensor maps
  uint32_t warps, rounds, jobs;
  uint32_t lm_bytes;
  uint32_t region;      // bytes per warp that copies land in
  uint32_t region_off, round_off, job_off;
  uint32_t cluster;     // the rounds of the two blocks start together, copies cross between them
} crowd_arg_t;

#define ERR_WAIT  1u
#define ERR_STORE 2u

#endif
