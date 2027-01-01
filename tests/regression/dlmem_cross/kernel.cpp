#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include <vx_dlmem.h>
#include <vx_dxa.h>
#include <vx_mbar.h>
#include "common.h"

// Warp 0 of every block copies tiles from global memory into all other blocks,
// so every SM's copy engine sends lines to SMs whose engines send to it. The
// other warps meanwhile store to, add to and load from the other blocks'
// local memory and load global memory lines nobody has read.
__kernel void cross_k(cross_arg_t* __UNIFORM__ arg) {
  const uint32_t tid = threadIdx.x, nthr = arg->threads, k = arg->k;
  const vortex::cluster_group cl = vortex::this_cluster();
  const uint32_t r = cl.block_rank();
  auto lm    = reinterpret_cast<uint8_t*>(__local_mem());
  auto lw    = reinterpret_cast<volatile uint32_t*>(lm);
  auto mbar  = reinterpret_cast<uint64_t*>(lm + LM_MBAR);
  auto count = reinterpret_cast<uint32_t*>(lm + LM_COUNT);
  auto words = reinterpret_cast<uint32_t*>(lm + LM_WORDS);
  auto rec   = reinterpret_cast<uint32_t*>(arg->rec_addr) + (r * nthr + tid) * REC_WORDS;
  auto glob  = reinterpret_cast<volatile uint32_t*>(arg->glob_addr);
  const uint32_t total = arg->lm_bytes / 4;

  for (uint32_t w = 2 + tid; w < total; w += nthr)
    lw[w] = canary(r, w);
  __syncthreads();
  if (tid < COUNTERS)
    count[tid] = 0;
  if (tid == 0) {
    vx_mbar_init(mbar, 1);
    vx_mbar_arrive_tx(mbar, arg->copies * TILE_ELEMS * 4);
  }
  cl.sync();

  uint32_t errs = 0;
  const uint32_t t0 = (uint32_t)vx_rdcycle();
  if (get_sub_group_id() == 0) {
    for (uint32_t i = 0; i < arg->copies; ++i) {
      const uint32_t q = target(r, i, k), s = (i / (k - 1)) % SLOTS;
      const uint32_t n = r * SLOTS + s;
      void* tile = lm + arg->lm_tiles + n * TILE_STRIDE + TILE_SHIFT;
      vx_dxa_issue_1d_mbar_cluster(DESC_SLOT, cl.map_shared_rank(mbar, q), cl.map_shared_rank(tile, q), n * TILE_ELEMS);
    }
  } else {
    for (uint32_t i = 0; i < arg->iters; ++i) {
      const uint32_t q = target(r, i, k), v = word_val(r, tid, i);
      uint32_t* w = cl.map_shared_rank(&words[r * nthr + tid], q);
      vx_st_relaxed_cluster_u32(w, v);
      const uint32_t g = ((r * nthr + tid) * arg->iters + i) * LINE_WORDS + (tid % LINE_WORDS);
      const uint32_t gv = glob[g];
      vx_atom_add_relaxed_cluster_u32(cl.map_shared_rank(&count[tid % COUNTERS], q), 1);
      errs += (vx_ld_relaxed_cluster_u32(w) != v);
      errs += (gv != glob_word(g));
    }
    vx_fence_release_cluster();
  }
  if (get_sub_group_id() == 0) {
    while (!vx_mbar_try_wait_parity(mbar, 0)) {}
  }
  const uint32_t t1 = (uint32_t)vx_rdcycle();
  cl.sync();

  auto dump = reinterpret_cast<uint32_t*>(arg->dump_addr + (uint64_t)r * arg->lm_bytes);
  for (uint32_t w = tid; w < total; w += nthr)
    dump[w] = lw[w];
  rec[REC_ERRS]  = errs;
  rec[REC_START] = t0;
  rec[REC_END]   = t1;
  rec[REC_DONE]  = 1;
}
