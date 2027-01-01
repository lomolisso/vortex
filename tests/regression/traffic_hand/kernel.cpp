#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_dlmem.h>

#include "common.h"

// The load is done when this returns: the next access finds what it left.
static inline __attribute__((always_inline)) void load(uint64_t p) {
  uint32_t r;
  __asm__ volatile ("lw %0, 0(%1)" : "=r"(r) : "r"(p) : "memory");
  __asm__ volatile ("add %0, %0, zero" : "+r"(r));
}

static inline __attribute__((always_inline)) void store(uint64_t p, uint32_t v) {
  __asm__ volatile ("sw %0, 0(%1)" :: "r"(v), "r"(p) : "memory");
}

// main.cpp counts by hand what one round costs. 32 lanes, one word each.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t lane = vx_thread_id(), wid = vx_warp_id(), rounds = arg->rounds;
  char* own = reinterpret_cast<char*>(__local_mem()) + wid * LINE;
  const uint32_t next = (vx_cluster_block_rank() + 1) % vx_cluster_num_blocks();
  const uint64_t peer = reinterpret_cast<uint64_t>(vx_cluster_map_shared_rank(own, next)) + lane * 4;
  uint64_t p = arg->gmem_addr
             + (uint64_t)(blockIdx.x * vx_num_warps() + wid) * rounds * LINES_PER_ROUND * LINE + lane * 4;

  for (uint32_t i = 0; i < rounds; ++i, p += LINES_PER_ROUND * LINE) {
    load(p);                  // line 0, whole: from the DRAM
    load(p);                  // again: the L1 has it
    if (lane < 16)
      load(p + LINE);         // line 1, its first half
    if (lane < 5)
      store(p + LINE, i);     // five words of what is there now
    if (lane >= 8 && lane < 14) {
      uint32_t old;           // line 2, six words that nobody has read
      __asm__ volatile ("amoadd.w %0, %1, (%2)" : "=r"(old) : "r"(1), "r"(p + 2 * LINE) : "memory");
      __asm__ volatile ("add %0, %0, zero" : "+r"(old));
    }
    if (lane < 3)
      store(peer, i);         // three words into the shared memory of the cluster's other SM
  }
}
