#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include <vx_dlmem.h>
#include <vx_dxa.h>
#include <vx_mbar.h>
#include "common.h"

// The first warps load blocks from global memory and wait on their own mbarrier, the
// others store blocks to global memory and wait for their bulk groups, all at once.
// A copy that gets lost leaves its warp waiting: there is no limit here to end it.
__kernel void mix_k(mix_arg_t* __UNIFORM__ arg) {
  const uint32_t nt = (uint32_t)vx_num_threads();
  const uint32_t w = get_sub_group_id(), lane = threadIdx.x % nt;
  const uint32_t loaders = arg->loaders, rounds = arg->rounds, copies = arg->copies, bytes = arg->bytes;
  const uint32_t block = copies * bytes, words = bytes / 4;
  auto lm = reinterpret_cast<uint8_t*>(__local_mem());
  auto mb = reinterpret_cast<uint64_t*>(lm + 8 * w);
  uint8_t* data = lm + LM_DATA + w * block;
  auto dw = reinterpret_cast<volatile uint32_t*>(data);
  uint32_t errors = 0;

  if (w < loaders) {
    if (lane == 0)
      vx_mbar_init(mb, 1);
  } else {
    for (uint32_t c = 0; c < copies; ++c)
      for (uint32_t i = lane; i < words; i += nt)
        dw[c * words + i] = st_word(w, c, i);
  }
  vx_fence_proxy_async();
  __syncthreads();

  if (w < loaders) {
    for (uint32_t r = 0; r < rounds; ++r) {
      const uint32_t off = (w * rounds + r) * block;
      if (lane == 0) {
        vx_mbar_arrive_tx(mb, block);
        for (uint32_t c = 0; c < copies; ++c)
          vx_dxa_bulk_load(data + c * bytes, reinterpret_cast<const uint8_t*>(arg->gsrc_addr) + off + c * bytes, bytes, mb);
      }
      while (!vx_mbar_try_wait_parity(mb, r & 1)) {}
      for (uint32_t i = lane; i < copies * words; i += nt)
        errors += (dw[i] != src_word(off / 4 + i));
    }
  } else {
    for (uint32_t r = 0; r < rounds; ++r) {
      const uint32_t off = ((w - loaders) * rounds + r) * block;
      if (lane == 0) {
        for (uint32_t c = 0; c < copies; ++c)
          vx_dxa_bulk_store(reinterpret_cast<uint8_t*>(arg->gdst_addr) + off + c * bytes, data + c * bytes, bytes);
      }
      vx_bulk_commit_group();
      vx_bulk_wait_group<0>();
    }
  }
  reinterpret_cast<uint32_t*>(arg->err_addr)[threadIdx.x] = errors;
  __syncthreads();
}
