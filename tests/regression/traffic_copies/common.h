#ifndef _TRAFFIC_COPIES_COMMON_H_
#define _TRAFFIC_COPIES_COMMON_H_

#include <stdint.h>

#define RANKS 4
#define STRIDE 512       // global bytes per round
#define MC_FROM 48       // the multicast: offset in the round's global bytes, size, offset in its place
#define MC_BYTES 400
#define MC_TO 80
#define CP_FROM 16       // the copy into the next SM
#define CP_BYTES 208
#define CP_TO 48

typedef struct {
  uint32_t rounds;
  uint64_t gmem_addr;    // [rounds][STRIDE]
} kernel_arg_t;

#endif
