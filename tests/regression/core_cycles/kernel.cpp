#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include <vx_dlmem.h>
#include "common.h"

static inline void spin_for(uint64_t n) {
  const uint64_t t = csr_read(VX_CSR_MCYCLE);
  while (csr_read(VX_CSR_MCYCLE) - t < n);
}

static inline void record(arg_t* __UNIFORM__ a, uint64_t t0, uint64_t t1) {
  if (threadIdx.x % a->num_threads)
    return;
  auto r = (rec_t*)a->rec_addr + blockIdx.x * get_num_sub_groups() + get_sub_group_id();
  r->core  = vx_core_id() + 1;
  r->start = t0;
  r->end   = t1;
}

// Every thread writes one doubleword of each of its lines, no two on one line:
// each store misses, and leaves a dirty line in the level that writes back.
__kernel void copy_k(arg_t* __UNIFORM__ a) {
  const uint64_t t0 = csr_read(VX_CSR_MCYCLE);
  if (a->spin)
    spin_for((uint64_t)a->spin * blockIdx.x);
  const uint32_t all = a->blocks * blockDim.x;
  uint32_t line = blockIdx.x * blockDim.x + threadIdx.x;
  for (uint32_t i = 0; i < a->lines; ++i, line += all) {
    const uint32_t w = line * (LINE_BYTES / 8) + (line & 7);
    ((uint64_t*)a->dst_addr)[w] = ((const uint64_t*)a->src_addr)[w] + a->key;
  }
  record(a, t0, csr_read(VX_CSR_MCYCLE));
}

// All blocks but the first only wait: none of their warps has an open instruction.
__kernel void wait_k(arg_t* __UNIFORM__ a) {
  auto cluster = vortex::this_cluster();
  cluster.sync();
  const uint64_t t0 = csr_read(VX_CSR_MCYCLE);
  if (cluster.block_rank() == 0)
    spin_for(a->spin);
  cluster.sync();
  record(a, t0, csr_read(VX_CSR_MCYCLE));
}
