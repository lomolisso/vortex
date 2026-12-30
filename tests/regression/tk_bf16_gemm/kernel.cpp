// ThunderKittens' dense bf16 matrix product (kernels/gemm/bf16_h100,
// matmul_template<2, 4, 8> on the load-compute-finish template lcf.cuh), as
// the H100 ran it: a persistent grid; in each block one producer thread
// streams 64 x 64 tiles of A and B through 4 stages with tensor loads, the
// consumer warpgroups accumulate a 128 x 256 tile of C in registers with
// wgmma, then store it through shared memory with tensor stores.
//
// Departures:
// - The tensor unit's fp32 accumulator is at most 64 columns wide, so each
//   m64 n256 warpgroup becomes four of m64 n64, one per tile of B: 8 consumer
//   warpgroups (block 384 -> 1152 threads). Each stores its own tile of C,
//   where the H100's warpgroup stores four in turn.
// - K 64 is four wgmmas of k16, as on the H100.
// - The register allocation hints (setmaxnreg) have no counterpart.
// - A fence.proxy.async separates the shared stores of C from the tensor
//   stores that read them; the original relies on the barrier alone.

#include <vx_cuda.h>
#include <vx_tensor.h>
#include "common.h"

namespace h = vortex::h100;
namespace vt = vortex::tensor;
namespace ptx = ::cuda::ptx;

using Accum = h::acc<kTile, vt::fp32>;

struct Semaphores {
  uint64_t inputs_arrived[kStages], inputs_finished[kStages], finish_finished;
};

__forceinline__ void wait(uint64_t* sem, uint32_t parity) {
  while (!ptx::mbarrier_try_wait_parity(sem, parity)) {
  }
}

// Row and column of the block's tile of C, in block tiles; false past the end.
__forceinline__ bool task_coord(uint32_t task_id, uint32_t rblocks, uint32_t cblocks, uint32_t& row, uint32_t& col) {
  const uint32_t super_rows = rblocks / kSuperM * kSuperM, final_rows = rblocks - super_rows;
  const uint32_t super_repeat = kSuperM * cblocks;
  if (task_id < super_rows * cblocks) {
    row = kSuperM * (task_id / super_repeat) + task_id % kSuperM;
    col = (task_id % super_repeat) / kSuperM;
    return true;
  }
  if (task_id < rblocks * cblocks) {
    const uint32_t rest = task_id - super_rows * cblocks;
    row = super_rows + rest % final_rows;
    col = rest / final_rows;
    return true;
  }
  return false;
}

__forceinline__ void load_tile(const void* map, void* smem, uint32_t row, uint32_t col, uint64_t* sem) {
  const int32_t c[2] = {(int32_t)(col * kTile), (int32_t)(row * kTile)};
  ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global, smem, map, c, sem);
}

__forceinline__ void produce(const kernel_arg_t* arg, char* smem, Semaphores* sem, uint32_t row, uint32_t col,
                             uint32_t it, uint32_t ring, uint32_t& finished_phase) {
  wait(&sem->inputs_finished[ring], (finished_phase >> ring) & 1);
  finished_phase ^= 1u << ring;
  if (threadIdx.x == kConsumerWarps * 32) {
    uint64_t* arrived = &sem->inputs_arrived[ring];
    char* tile = smem + ring * kInputBytes;
    (void)ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, arrived, kInputBytes);
    for (uint32_t i = 0; i < kMBlock; ++i, tile += kTileBytes)
      load_tile(&arg->map_a, tile, row * kMBlock + i, it, arrived);
    for (uint32_t i = 0; i < kNBlock; ++i, tile += kTileBytes)
      load_tile(&arg->map_b, tile, it, col * kNBlock + i, arrived);
  }
}

// One tile of C for one consumer warpgroup: the k loop, then C's bf16 image in
// shared memory. One function, so that the 32 accumulators stay in registers.
__noinline__ void consume(Semaphores* sem, uint64_t a_desc0, uint64_t b_desc0, char* out, uint32_t num_iters,
                          uint32_t& arrived_phase) {
  const uint32_t lane = __laneid();
  const uint32_t warp_row = (threadIdx.x / 32) % 4 * 16;
  uint32_t phase = arrived_phase, ring = 0;
  Accum accum;
  accum.zero();
  for (uint32_t it = 0; it < num_iters; ++it) {
    wait(&sem->inputs_arrived[ring], (phase >> ring) & 1);
    phase ^= 1u << ring;
    cute::warpgroup_fence_operand(accum);
    cute::warpgroup_arrive();
    vt::detail::unroll_for<kTile / 16>([&](auto k) __attribute__((always_inline)) {
      // A: 16 columns are 32 bytes of a row. B (K x N, row-major): 16 rows of 128 bytes.
      const uint64_t a = h::desc_advance(a_desc0, ring * kInputBytes + (uint32_t)k * 32);
      const uint64_t b = h::desc_advance(b_desc0, ring * kInputBytes + (uint32_t)k * 16 * 128);
      h::wgmma<kTile, vt::fp32, vt::bf16, vt::bf16, false, true>(a, b, accum);
    });
    cute::warpgroup_commit_batch();
    cute::warpgroup_fence_operand(accum);
    cute::warpgroup_wait<0>();
    if (lane == 0)
      (void)ptx::mbarrier_arrive(&sem->inputs_finished[ring]);
    ring = ring == kStages - 1 ? 0 : ring + 1;
  }
  arrived_phase = phase;

  // The finish block lies over input stages: every consumer must be done.
  bar_sync(14, kConsumerWarps * 32);
  vt::detail::unroll_for<Accum::NRC / 2>([&](auto ii) __attribute__((always_inline)) {
    constexpr uint32_t i = decltype(ii)::value;
    const uint32_t r = warp_row + lane / 4 + 8 * (i & 1);
    const uint32_t chunk = (i / 2) ^ (r % 8);
    const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(accum.data[2 * i], accum.data[2 * i + 1]));
    *(volatile uint32_t*)(out + r * 128 + chunk * 16 + lane % 4 * 4) = __builtin_bit_cast(uint32_t, v);
  });
}

__global__ void tk_bf16_gemm(kernel_arg_t* __UNIFORM__ arg) {
  char* smem = (char*)__local_mem();
  Semaphores* sem = (Semaphores*)(smem + kDynSmem);
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t rblocks = arg->m / (kMBlock * kTile), cblocks = arg->n / (kNBlock * kTile);
  const uint32_t num_iters = arg->k / kTile;
  uint32_t row, col;

  if (warp >= kConsumerWarps) {
    if (threadIdx.x == kConsumerWarps * 32) {
      for (uint32_t i = 0; i < kStages; ++i) {
        ptx::mbarrier_init(&sem->inputs_arrived[i], 1);
        ptx::mbarrier_init(&sem->inputs_finished[i], kConsumerWarps);
      }
      ptx::mbarrier_init(&sem->finish_finished, kConsumerWarps);
    }
    bar_sync(15, kBlockThreads);

    uint32_t finished_phase = (1u << kStages) - 1;
    for (uint32_t task = 0; task_coord(task * gridDim.x + blockIdx.x, rblocks, cblocks, row, col); ++task) {
      uint32_t ring = 0, it = 0;
      for (; it < kSafeStages && it < num_iters; ++it) {
        produce(arg, smem, sem, row, col, it, ring, finished_phase);
        ring = ring == kStages - 1 ? 0 : ring + 1;
      }
      // The remaining stages lie under the previous tile's finish block.
      wait(&sem->finish_finished, (task % 2) ^ 1);
      for (; it < num_iters; ++it) {
        produce(arg, smem, sem, row, col, it, ring, finished_phase);
        ring = ring == kStages - 1 ? 0 : ring + 1;
      }
      bar_sync(13, kProducerWarps * 32);
    }
    return;
  }

  bar_sync(15, kBlockThreads);
  const uint32_t wg = warp / 4, mt = wg / kNBlock, nt = wg % kNBlock;
  const uint64_t a_desc = h::make_desc(smem + mt * kTileBytes, h::swz::b128, 0, 1024);
  const uint64_t b_desc = h::make_desc(smem + (kMBlock + nt) * kTileBytes, h::swz::b128, 0, 1024);
  char* out = smem + kFinishOffset + wg * kTileBytes;
  uint32_t arrived_phase = 0;
  for (uint32_t task = 0; task_coord(task * gridDim.x + blockIdx.x, rblocks, cblocks, row, col); ++task) {
    consume(sem, a_desc, b_desc, out, num_iters, arrived_phase);
    ptx::fence_proxy_async(ptx::space_shared);
    bar_sync(4 + wg, 128);
    if (threadIdx.x % 128 == 0) {
      const int32_t c[2] = {(int32_t)((col * kNBlock + nt) * kTile), (int32_t)((row * kMBlock + mt) * kTile)};
      ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared, &arg->map_c, c, out);
      ptx::cp_async_bulk_commit_group();
      ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
    }
    // Lane 0 of warp 0 arrives after its store has read the tile.
    if (__laneid() == 0)
      (void)ptx::mbarrier_arrive(&sem->finish_finished);
    bar_sync(14, kConsumerWarps * 32);
  }
}
