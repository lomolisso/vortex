#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_atomic.h>
#include <vx_dlmem.h>
#include <vx_mbar.h>
#include "common.h"

// Every thread does each kind of update once in three rounds, and the warps are
// one kind apart, so mbarrier arrivals and inc/dec of neighbouring words meet in
// the shared-memory array.
__kernel void mix_k(arg_t* __UNIFORM__ a) {
  auto lm  = (uint64_t*)__local_mem();
  auto cnt = (uint32_t*)&lm[W_COUNT];
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid / vx_num_threads();
  uint32_t* own = (uint32_t*)&lm[W_OWN] + tid;

  if (tid == 0) {
    vx_mbar_init(&lm[W_MBAR_A], a->arrives + 1);
    vx_mbar_init(&lm[W_MBAR_B], a->arrives + 1);
    lm[W_COUNT] = 0;
  }
  *own = 0;
  __syncthreads();

  // Own words: odd threads count up to their limit and wrap, even ones count down.
  const uint32_t own_limit = 1 + (tid & 3);
  uint32_t bad = 0, expect = 0;
  for (uint32_t r = 0; r < a->rounds; ++r) {
    uint32_t old;
    if (tid & 1) {
      old = vx_atom_shared_inc_relaxed_gpu_u32(own, own_limit);
      bad += (old != expect);
      expect = (expect == own_limit) ? 0 : expect + 1;
    } else {
      old = vx_atom_shared_dec_relaxed_gpu_u32(own, own_limit);
      bad += (old != expect);
      expect = (expect == 0) ? own_limit : expect - 1;
    }

    switch ((wid + r) % 3) {
    case 0:
      old = vx_atom_shared_inc_relaxed_gpu_u32(&cnt[0], a->inc_limit);
      __atomic_fetch_add((uint32_t*)a->inc_addr + (old <= a->inc_limit ? old : a->inc_limit + 1), 1u, __ATOMIC_RELAXED);
      break;
    case 1:
      old = vx_atom_shared_dec_relaxed_gpu_u32(&cnt[1], a->dec_limit);
      __atomic_fetch_add((uint32_t*)a->dec_addr + (old <= a->dec_limit ? old : a->dec_limit + 1), 1u, __ATOMIC_RELAXED);
      break;
    default:
      vx_mbar_arrive(&lm[(tid & 1) ? W_MBAR_B : W_MBAR_A], 1);
      break;
    }
  }
  __syncthreads();

  ((uint32_t*)a->own_addr)[tid] = *own;
  ((uint32_t*)a->bad_addr)[tid] = bad;
  if (tid == 0) {
    auto out = (uint64_t*)a->row_addr;
    out[0] = ((volatile uint64_t*)lm)[W_MBAR_A];
    out[1] = ((volatile uint64_t*)lm)[W_COUNT];
    out[2] = ((volatile uint64_t*)lm)[W_MBAR_B];
    out[3] = vx_mbar_test_wait_parity(&lm[W_MBAR_A], 0) | (vx_mbar_test_wait_parity(&lm[W_MBAR_B], 0) << 1);
    vx_mbar_arrive(&lm[W_MBAR_A], 1);
    vx_mbar_arrive(&lm[W_MBAR_B], 1);
    out[4] = vx_mbar_test_wait_parity(&lm[W_MBAR_A], 0) | (vx_mbar_test_wait_parity(&lm[W_MBAR_B], 0) << 1);
    out[5] = ((volatile uint64_t*)lm)[W_MBAR_A];
    out[6] = ((volatile uint64_t*)lm)[W_COUNT];
    out[7] = ((volatile uint64_t*)lm)[W_MBAR_B];
  }
}
