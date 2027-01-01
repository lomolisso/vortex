#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_dlmem.h>
#include <vx_mbar.h>
#include <vx_dxa.h>

#include "common.h"

#define INL static inline __attribute__((always_inline))

INL uint64_t* in_rank(uint64_t* p, uint32_t rank) {
  return reinterpret_cast<uint64_t*>(vx_cluster_map_shared_rank(p, rank));
}

INL void wait(uint64_t* bar, uint32_t phase) {
  while (!vx_mbar_try_wait_parity(bar, phase & 1)) {
  }
}

// One warp per SM, a cluster of four. main.cpp counts by hand what a round costs.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t lane = vx_thread_id(), rounds = arg->rounds;
  const uint32_t rank = vx_cluster_block_rank(), next = (rank + 1) % RANKS, prev = (rank + RANKS - 1) % RANKS;
  const char* global = reinterpret_cast<const char*>(arg->gmem_addr);
  char* own = reinterpret_cast<char*>(__local_mem());
  auto bar = reinterpret_cast<uint64_t*>(own);
  uint64_t *mc_here = bar, *cp_here = bar + 1, *mc_ready = bar + 2, *cp_ready = bar + 3;
  char *mc_place = own + 1024, *cp_source = own + 2048, *cp_place = own + 3072, *words = own + 4096;
  const uint64_t there = reinterpret_cast<uint64_t>(vx_cluster_map_shared_rank(words, next)) + lane * 4;

  if (lane == 0) {
    vx_mbar_init(mc_here, 1);
    vx_mbar_init(cp_here, 1);
    vx_mbar_init(mc_ready, RANKS);
    vx_mbar_init(cp_ready, 1);
  }
  vx_cluster_sync();

  for (uint32_t i = 0; i < rounds; ++i) {
    if (lane == 0) {
      // what arrives here is announced, then the senders are told
      vx_mbar_arrive_tx(mc_here, MC_BYTES);
      vx_mbar_arrive_tx(cp_here, CP_BYTES);
      if (rank == 0)
        vx_mbar_arrive(mc_ready, 1);
      else
        vx_mbar_arrive(in_rank(mc_ready, 0), 1);
      vx_mbar_arrive(in_rank(cp_ready, prev), 1);
    }
    if (rank == 0) {
      wait(mc_ready, i);
      vx_dxa_bulk_load_multicast(mc_place + MC_TO, global + i * STRIDE + MC_FROM, MC_BYTES, mc_here, (1u << RANKS) - 1);
    }
    wait(cp_ready, i);
    vx_dxa_bulk_copy(vx_cluster_map_shared_rank(cp_place + CP_TO, next), cp_source + CP_FROM, CP_BYTES, in_rank(cp_here, next));
    // the load/store unit's messages go out beside the copy engine's lines
    if (lane < 3)
      __asm__ volatile ("sw %0, 0(%1)" :: "r"(i), "r"(there) : "memory");
    if (lane >= 8 && lane < 13) {
      uint32_t r;
      __asm__ volatile ("lw %0, 0(%1)" : "=r"(r) : "r"(there) : "memory");
      __asm__ volatile ("add %0, %0, zero" : "+r"(r));
    }
    if (lane >= 16 && lane < 18) {
      uint32_t r;
      __asm__ volatile ("amoadd.w %0, %1, (%2)" : "=r"(r) : "r"(1), "r"(there) : "memory");
      __asm__ volatile ("add %0, %0, zero" : "+r"(r));
    }
    wait(mc_here, i);
    wait(cp_here, i);
  }
}
