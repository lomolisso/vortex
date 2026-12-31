#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include <vx_dlmem.h>
#include <vx_dxa.h>
#include <vx_mbar.h>
#include "common.h"

// Every warp issues its round's jobs at once, waits for its own mbarrier, reads the probed
// words first and then its whole region, and last waits for its stores and reads the end of
// the last one back.
__kernel void crowd_k(crowd_arg_t* __UNIFORM__ arg) {
  const uint32_t w = get_sub_group_id(), lane = threadIdx.x % LANES, b = blockIdx.x;
  const uint32_t warps = arg->warps, rounds = arg->rounds, max_jobs = arg->jobs, region = arg->region;
  const vortex::cluster_group cl = vortex::this_cluster();
  auto lm = reinterpret_cast<uint8_t*>(__local_mem());
  auto lw = reinterpret_cast<volatile uint32_t*>(lm);
  auto mb = reinterpret_cast<uint64_t*>(lm) + w;
  const uint32_t words = arg->lm_bytes / 4, nthr = warps * LANES;
  auto image = reinterpret_cast<const uint32_t*>(arg->image_addr) + b * words;
  auto all = reinterpret_cast<uint32_t*>(arg->final_addr) + b * words;
  auto maps = reinterpret_cast<const vx_tensor_map_t*>(arg->maps_addr);
  uint32_t err = 0;

  for (uint32_t i = threadIdx.x; i < words; i += nthr)
    lw[i] = image[i];
  __syncthreads();
  if (lane == 0)
    vx_mbar_init(mb, 1);
  vx_fence_proxy_async();
  cl.sync();

  auto rnd = reinterpret_cast<volatile round_t*>(lm + arg->round_off) + w * rounds;
  auto job = reinterpret_cast<const job_t*>(lm + arg->job_off) + w * rounds * max_jobs;
  auto my = lw + (arg->region_off + w * region) / 4;
  auto dump = reinterpret_cast<uint32_t*>(arg->dump_addr) + (b * warps + w) * rounds * (region / 4);
  auto probed = reinterpret_cast<uint32_t*>(arg->probe_addr) + (b * warps + w) * rounds * LANES;

  for (uint32_t r = 0; r < rounds; ++r, job += max_jobs, dump += region / 4, probed += LANES) {
    const uint32_t jobs = rnd[r].jobs, probe = rnd[r].probe[lane] / 4, tx = rnd[r].tx;
    uint32_t st_words = 0, st_src = 0;
    uint64_t st_dst = 0;
    for (uint32_t i = 0; i < jobs; ++i) {
      if (job[i].kind == K_STORE) {
        st_words = job[i].size / 4;
        st_src = job[i].dst / 4;
        st_dst = job[i].gaddr;
      }
    }
    if (lane == 0)
      vx_mbar_arrive_tx(mb, tx);
    vx_fence_proxy_async();
    if (arg->cluster)
      cl.sync();
    if (lane == 0) {
      for (uint32_t i = 0; i < jobs; ++i) {
        const job_t& j = job[i];
        void* dst = lm + j.dst;
        uint64_t* m = mb;
        if (j.rank != ~0u) {
          dst = cl.map_shared_rank(dst, j.rank);
          m = cl.map_shared_rank(m, j.rank);
        }
        auto g = reinterpret_cast<void*>(j.gaddr);
        switch (j.kind) {
        case K_BLOAD:
          if (j.mask)
            vx_dxa_bulk_load_multicast(dst, g, j.size, m, (uint16_t)j.mask);
          else
            vx_dxa_bulk_load(dst, g, j.size, m);
          break;
        case K_TLOAD:
          if (j.slot >= SLOTS)
            __vx_dxa_tload_map(0, maps + (j.slot - SLOTS), dst, m, j.c[0], j.c[1], j.c[2], 0, 0, 0, 0, 0, j.mask);
          else
            __vx_dxa_tload(j.slot, dst, m, j.c[0], j.c[1], j.c[2], 0, 0, 0, 0, 0, j.mask);
          break;
        case K_BPREFETCH:
          vx_dxa_prefetch_l2(g, j.size);
          break;
        case K_TPREFETCH:
          if (j.slot >= SLOTS)
            vx_dxa_prefetch_3d(maps + (j.slot - SLOTS), j.c[0], j.c[1], j.c[2]);
          else
            vx_dxa_prefetch_3d(j.slot, j.c[0], j.c[1], j.c[2]);
          break;
        case K_COPY:
          vx_dxa_bulk_copy(dst, lm + j.src, j.size, m);
          break;
        case K_STORE:
          vx_dxa_bulk_store(g, dst, j.size);
          break;
        default:
          break;
        }
      }
    }
    vx_bulk_commit_group();

    uint32_t tries = 0;
    while (!vx_mbar_try_wait_parity(mb, r & 1)) {
      if (++tries > 200000) {
        err |= ERR_WAIT;
        break;
      }
    }
    const uint32_t early = lw[probe];
    probed[lane] = early;
    for (uint32_t i = lane; i < region / 4; i += LANES)
      dump[i] = my[i];

    vx_bulk_wait_group<0>();
    if (st_words) {
      const uint32_t i = st_words - 1 - (lane < st_words ? lane : 0);
      if (reinterpret_cast<volatile uint32_t*>(st_dst)[i] != lw[st_src + i])
        err |= ERR_STORE;
    }
  }
  cl.sync();
  for (uint32_t i = threadIdx.x; i < words; i += nthr)
    all[i] = lw[i];
  reinterpret_cast<uint32_t*>(arg->err_addr)[b * nthr + threadIdx.x] = err;
  __syncthreads();
}
