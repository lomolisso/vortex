#ifndef _TRAFFIC_COMMON_H_
#define _TRAFFIC_COMMON_H_

#include <stdint.h>

// What one launch does. Every warp of every SM works on `lines` rows of 4 bytes per lane.
enum {
  T_LDS = 0,      // load from the shared memory
  T_STS,          // store to the shared memory
  T_LDS_ATOM,     // atomic add on the shared memory
  T_LOAD,         // load global lines that nothing has touched
  T_LOAD_SECTOR,  // the first eight lanes only: one sector of such a line
  T_STORE,        // store whole global lines
  T_STORE_BYTE,   // store one byte of each word: a quarter of every sector
  T_ATOM,         // atomic add on global words
  T_SM2SM,        // store into the shared memory of the next SM of the cluster
  T_COPY,         // the copy engine loads the same bytes from global to shared memory
  T_MCAST,        // the first SM of each cluster copies the bytes of its warps to all SMs of the cluster
  T_REREAD,       // load, drop the L1, load again, then store to every second line
  T_L2_LOAD,      // every SM loads the same rows, `passes` times: too many for its L1, few for the L2
  T_L2_STORE,     // every SM stores to the rows of all SMs, `passes` times
  T_L2_ATOM,      // every SM adds to the rows of all SMs, `passes` times
  T_L2_COPY,      // the copy engine loads the SM's rows `passes` times, asked by several warps
  T_LDS_FENCE,    // load from the shared memory while one warp of each issue slice fences behind loads that miss
  T_ONE_SLICE,    // load, then store to lines that the address hash puts on slice 0
  T_WARPS,        // every warp loads from the shared memory until cycle `until`, and says how often it went round
  T_KINDS
};

#define COPY_WARPS 8  // of an SM, that issue the copies of T_L2_COPY
#define WARPS_LOOP 12 // instructions of one round of T_WARPS

typedef struct {
  uint32_t kind;
  uint32_t lines;      // per warp, a multiple of 16, for the copies of 8
  uint32_t passes;
  uint32_t copy_bytes; // of one copy, a power of two up to 8192, of T_L2_COPY up to 16384
  uint64_t gmem_addr;  // [SMs][warps][lines] rows
  struct { uint32_t lines, in_shared; } turn[2]; // of the rate_ kernels
  uint32_t until;      // T_WARPS: cycle of the SM
  uint64_t list_addr;  // T_ONE_SLICE: [SMs][lines / slices][warps] addresses of lines
} kernel_arg_t;

#endif
