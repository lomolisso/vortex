// FlashAttention-3's forward pass on the H100 (flash_fwd_kernel_sm90.h with
// mainloop_fwd_sm90_tma_gmma_ws.hpp, epilogue_fwd.hpp and softmax.h; not
// causal, bf16, static persistent scheduler, clusters of 2 blocks along the
// query). A block holds a tile of Q and walks the key tiles from the last to
// the first: S = Q K^T, online softmax, O += P V. The producer streams K and V
// through 2 stages; each block of the cluster loads half of every K and V tile
// and multicasts it to both.
//
// Departures:
// - P goes through shared memory to a second set of warpgroups, as in the
//   original's LargeHeadDimV path (PEmpty/PFull named barriers): the tensor
//   unit has no wgmma with A in registers, which the 128-wide case uses.
// - That P tile takes 32 KB, so the tile is 128 x 128, the original's size for
//   the causal case, not 128 x 176.
// - The accumulator is at most 64 columns wide: one warpgroup of m64 n128
//   becomes two of m64 n64, which reduce each row's maximum and sum together
//   through shared memory.
// - O has its own shared memory (the original lays it over V), so the blocks of
//   a cluster do not wait for each other's stores.
// - exp2 is a polynomial; the H100 has a one-instruction ex2.approx.

#include <vx_cuda.h>
#include <vx_tensor.h>
#include "common.h"

namespace h = vortex::h100;
namespace vt = vortex::tensor;
namespace ptx = ::cuda::ptx;

using Accum = h::acc<64, vt::fp32>;

struct Control {
  uint64_t q_full;
  uint64_t k_full[kStages], k_empty[kStages];
  uint64_t v_full[kStages], v_empty[kStages];
  float exchange[2][2][kBlockM];  // [parity][half of the key tile][row]
  float scale[kBlockM];           // factor for the rows of O, handed over with P
};
static_assert(kCtl + sizeof(Control) <= kSmemSize, "the layout fits an SM's shared memory");

// Named barriers; the first three have one instance per half of the rows.
enum { kBarExchange = 1, kBarPFull = 3, kBarPEmpty = 5, kBarStore = 7, kBarQueryEmpty = 8 };
static_assert(kBarQueryEmpty < VX_CFG_NUM_BARRIERS, "named barriers");

struct Ring {
  uint32_t stage = 0, phase = 0;
  __forceinline__ void next() {
    stage = stage == kStages - 1 ? 0 : stage + 1;
    phase ^= stage == 0;
  }
};

__forceinline__ void wait(uint64_t* bar, uint32_t phase) {
  while (!ptx::mbarrier_try_wait_parity(bar, phase)) {
  }
}

// Lane l frees the stage for the producer of block l: each producer writes
// into both blocks.
__forceinline__ void release(uint64_t* bar) {
  const uint32_t lane = __laneid();
  if (lane < kClusterM)
    (void)ptx::mbarrier_arrive(cooperative_groups::this_cluster().map_shared_rank(bar, lane));
}

__forceinline__ float ld(const float* p) { return *(const volatile float*)p; }
__forceinline__ void st(float* p, float v) { *(volatile float*)p = v; }

// 2^x for x <= 0.
__forceinline__ float exp2_neg(float x) {
  const float y = x < -125.0f ? -125.0f : x;
  int32_t n;
  __asm__("fcvt.w.s %0, %1, rne" : "=r"(n) : "f"(y));
  const float f = y - (float)n;
  float p = 1.5403530e-4f;
  p = __builtin_fmaf(p, f, 1.3333558e-3f);
  p = __builtin_fmaf(p, f, 9.6181291e-3f);
  p = __builtin_fmaf(p, f, 5.5504109e-2f);
  p = __builtin_fmaf(p, f, 2.4022651e-1f);
  p = __builtin_fmaf(p, f, 6.9314718e-1f);
  p = __builtin_fmaf(p, f, 1.0f);
  const float r = __builtin_bit_cast(float, __builtin_bit_cast(int32_t, p) + (n << 23));
  return x < -125.0f ? 0.0f : r;
}

__forceinline__ float quad_max(float v) {
  v = __builtin_fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
  return __builtin_fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
}
__forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffff, v, 1);
  return v + __shfl_xor_sync(0xffffffff, v, 2);
}

__forceinline__ void put_bf16x2(char* tile, uint32_t atom, uint32_t row, uint32_t chunk, uint32_t lane, float a,
                                float b) {
  char* p = tile + atom * (kBlockM * 128) + row * 128 + (chunk ^ (row % 8)) * 16 + lane % 4 * 4;
  *(volatile uint32_t*)p = __builtin_bit_cast(uint32_t, __float22bfloat162_rn(make_float2(a, b)));
}

// S = Q K^T and the online softmax for one tile of Q: 64 rows (mh) against the
// 64 keys (nh) of every key tile. A lane holds 16 scores of each of two rows.
__noinline__ void score_tile(char* smem, uint32_t mh, uint32_t nh, uint32_t warp_row, uint32_t n_blocks, float c,
                             Ring& ring_io, uint32_t& parity_io) {
  Control* ctl = (Control*)(smem + kCtl);
  Ring ring = ring_io;
  uint32_t parity = parity_io;
  const uint32_t lane = __laneid();
  const uint32_t row[2] = {mh * 64 + warp_row + lane / 4, mh * 64 + warp_row + lane / 4 + 8};
  const uint64_t q_desc = h::make_desc(smem + kQ + mh * 64 * 128, h::swz::b128, 0, 1024);
  const uint64_t k_desc = h::make_desc(smem + kK + nh * 64 * 128, h::swz::b128, 0, 1024);
  float row_max[2] = {-__builtin_inff(), -__builtin_inff()}, row_sum[2] = {0.0f, 0.0f};
  Accum s;

  // The other half of the keys' value for this lane's rows. Two buffers in
  // turn: a value is overwritten one barrier after everybody has read it.
  auto other_half = [&](float (&mine)[2], float (&other)[2]) __attribute__((always_inline)) {
    if (lane % 4 == 0) {
      st(&ctl->exchange[parity][nh][row[0]], mine[0]);
      st(&ctl->exchange[parity][nh][row[1]], mine[1]);
    }
    bar_sync(kBarExchange + mh, 256);
    other[0] = ld(&ctl->exchange[parity][nh ^ 1][row[0]]);
    other[1] = ld(&ctl->exchange[parity][nh ^ 1][row[1]]);
    parity ^= 1;
  };

  for (uint32_t n = 0; n < n_blocks; ++n) {
    wait(&ctl->k_full[ring.stage], ring.phase);
    cute::warpgroup_fence_operand(s);
    cute::warpgroup_arrive();
    vt::detail::unroll_for<kDim / 16>([&](auto kk) __attribute__((always_inline)) {
      constexpr uint32_t k = decltype(kk)::value;
      constexpr uint32_t off = k / 4 * (128 * 128) + k % 4 * 32;
      h::wgmma<64, vt::fp32, vt::bf16, vt::bf16>(h::desc_advance(q_desc, off),
                                               h::desc_advance(k_desc, ring.stage * kTileBytes + off), s, k != 0);
    });
    cute::warpgroup_commit_batch();
    cute::warpgroup_fence_operand(s);
    cute::warpgroup_wait<0>();
    release(&ctl->k_empty[ring.stage]);
    ring.next();

    float m[2] = {row_max[0], row_max[1]}, other[2];
    vt::detail::unroll_for<Accum::NRC / 2>([&](auto ii) __attribute__((always_inline)) {
      constexpr uint32_t i = decltype(ii)::value;
      m[i & 1] = __builtin_fmaxf(m[i & 1], __builtin_fmaxf(s.data[2 * i], s.data[2 * i + 1]));
    });
    m[0] = quad_max(m[0]);
    m[1] = quad_max(m[1]);
    other_half(m, other);
    float rescale[2], mc[2];
    for (uint32_t j = 0; j < 2; ++j) {
      m[j] = __builtin_fmaxf(m[j], other[j]);
      mc[j] = m[j] * c;
      rescale[j] = n == 0 ? 1.0f : exp2_neg((row_max[j] - m[j]) * c);
      row_max[j] = m[j];
      row_sum[j] *= rescale[j];
    }
    vt::detail::unroll_for<Accum::NRC / 2>([&](auto ii) __attribute__((always_inline)) {
      constexpr uint32_t i = decltype(ii)::value;
      s.data[2 * i] = exp2_neg(__builtin_fmaf(s.data[2 * i], c, -mc[i & 1]));
      s.data[2 * i + 1] = exp2_neg(__builtin_fmaf(s.data[2 * i + 1], c, -mc[i & 1]));
      row_sum[i & 1] += s.data[2 * i] + s.data[2 * i + 1];
    });

    bar_sync(kBarPEmpty + mh, 512);
    vt::detail::unroll_for<Accum::NRC / 2>([&](auto ii) __attribute__((always_inline)) {
      constexpr uint32_t i = decltype(ii)::value;
      put_bf16x2(smem + kP, nh, row[i & 1], i / 2, lane, s.data[2 * i], s.data[2 * i + 1]);
    });
    if (nh == 0 && lane % 4 == 0) {
      st(&ctl->scale[row[0]], rescale[0]);
      st(&ctl->scale[row[1]], rescale[1]);
    }
    ptx::fence_proxy_async(ptx::space_shared);
    bar_arrive(kBarPFull + mh, 512);
  }

  float sum[2] = {quad_sum(row_sum[0]), quad_sum(row_sum[1])}, other[2];
  other_half(sum, other);
  bar_sync(kBarPEmpty + mh, 512);
  if (nh == 0 && lane % 4 == 0) {
    st(&ctl->scale[row[0]], 1.0f / (sum[0] + other[0]));
    st(&ctl->scale[row[1]], 1.0f / (sum[1] + other[1]));
  }
  bar_arrive(kBarPFull + mh, 512);
  ring_io = ring;
  parity_io = parity;
}

// O = P V for 64 rows (mh) and 64 columns (dh) of the tile, then its bf16
// image in shared memory.
__noinline__ void value_tile(char* smem, uint32_t mh, uint32_t dh, uint32_t warp_row, uint32_t n_blocks,
                             Ring& ring_io) {
  Control* ctl = (Control*)(smem + kCtl);
  Ring ring = ring_io;
  const uint32_t lane = __laneid();
  const uint32_t row[2] = {mh * 64 + warp_row + lane / 4, mh * 64 + warp_row + lane / 4 + 8};
  const uint64_t p_desc = h::make_desc(smem + kP + mh * 64 * 128, h::swz::b128, 0, 1024);
  const uint64_t v_desc = h::make_desc(smem + kV + dh * 128 * 128, h::swz::b128, 0, 1024);
  Accum o;
  o.zero();

  auto rescale = [&]() __attribute__((always_inline)) {
    const float f[2] = {ld(&ctl->scale[row[0]]), ld(&ctl->scale[row[1]])};
    vt::detail::unroll_for<Accum::NRC / 2>([&](auto ii) __attribute__((always_inline)) {
      constexpr uint32_t i = decltype(ii)::value;
      o.data[2 * i] *= f[i & 1];
      o.data[2 * i + 1] *= f[i & 1];
    });
  };

  for (uint32_t n = 0; n < n_blocks; ++n) {
    bar_sync(kBarPFull + mh, 512);
    rescale();
    wait(&ctl->v_full[ring.stage], ring.phase);
    cute::warpgroup_fence_operand(o);
    cute::warpgroup_arrive();
    vt::detail::unroll_for<kBlockN / 16>([&](auto kk) __attribute__((always_inline)) {
      constexpr uint32_t k = decltype(kk)::value;
      // P: 16 columns are 32 bytes of a row. V (keys x d, row-major): 16 rows of 128 bytes.
      h::wgmma<64, vt::fp32, vt::bf16, vt::bf16, false, true>(
          h::desc_advance(p_desc, k / 4 * (128 * 128) + k % 4 * 32),
          h::desc_advance(v_desc, ring.stage * kTileBytes + k * 16 * 128), o);
    });
    cute::warpgroup_commit_batch();
    cute::warpgroup_fence_operand(o);
    cute::warpgroup_wait<0>();
    bar_arrive(kBarPEmpty + mh, 512);
    release(&ctl->v_empty[ring.stage]);
    ring.next();
  }
  bar_sync(kBarPFull + mh, 512);
  rescale();
  bar_arrive(kBarPEmpty + mh, 512);
  ring_io = ring;

  // The previous tile's store must have read O.
  if (threadIdx.x == kScoreWarps * 32)
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
  bar_sync(kBarStore, kValueWarps * 32);
  vt::detail::unroll_for<Accum::NRC / 2>([&](auto ii) __attribute__((always_inline)) {
    constexpr uint32_t i = decltype(ii)::value;
    put_bf16x2(smem + kO, dh, row[i & 1], i / 2, lane, o.data[2 * i], o.data[2 * i + 1]);
  });
  ptx::fence_proxy_async(ptx::space_shared);
  bar_sync(kBarStore, kValueWarps * 32);
}

// One tile of K or V: this block's half of the rows, to both blocks.
__forceinline__ void load_half(const void* map, char* tile, uint32_t batch, uint32_t head, uint32_t n, uint32_t rank,
                               uint64_t* full, uint64_t* empty, uint32_t phase) {
  wait(empty, phase ^ 1);
  (void)ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, full, kTileBytes);
  for (uint32_t atom = 0; atom < kDim / kAtom; ++atom) {
    const int32_t c[4] = {(int32_t)(atom * kAtom), (int32_t)head, (int32_t)(n * kBlockN + rank * kBlockN / kClusterM),
                          (int32_t)batch};
    ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global,
                              tile + atom * kBlockN * 128 + rank * (kBlockN / kClusterM) * 128, map, c, full,
                              (uint16_t)((1u << kClusterM) - 1));
  }
}

__global__ void fa3_fwd(kernel_arg_t* __UNIFORM__ arg) {
  char* smem = (char*)__local_mem();
  Control* ctl = (Control*)(smem + kCtl);
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t n_blocks = arg->n_blocks, m_blocks = arg->m_blocks, heads = arg->heads;
  const uint32_t tiles = arg->batch * heads * m_blocks;

  if (threadIdx.x == 0) {
    ptx::mbarrier_init(&ctl->q_full, 1);
    for (uint32_t i = 0; i < kStages; ++i) {
      ptx::mbarrier_init(&ctl->k_full[i], 1);
      ptx::mbarrier_init(&ctl->v_full[i], 1);
      ptx::mbarrier_init(&ctl->k_empty[i], kClusterM * kScoreWarps);
      ptx::mbarrier_init(&ctl->v_empty[i], kClusterM * kValueWarps);
    }
    ptx::fence_mbarrier_init(ptx::sem_release, ptx::scope_cluster);
  }
  ptx::barrier_cluster_arrive(ptx::sem_relaxed);
  ptx::barrier_cluster_wait();

  if (warp >= kScoreWarps + kValueWarps) {
    const uint32_t rank = cooperative_groups::this_cluster().block_rank();
    const bool leader = threadIdx.x == (kScoreWarps + kValueWarps) * 32;
    Ring k, v;
    uint32_t q_tile = 0;
    for (uint32_t t = blockIdx.x; t < tiles; t += gridDim.x, ++q_tile) {
      const uint32_t m = t % m_blocks, head = t / m_blocks % heads, batch = t / m_blocks / heads;
      bar_sync(kBarQueryEmpty, (kScoreWarps + 1) * 32);
      if (leader) {
        (void)ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &ctl->q_full,
                                             kTileBytes);
        for (uint32_t atom = 0; atom < kDim / kAtom; ++atom) {
          const int32_t c[4] = {(int32_t)(atom * kAtom), (int32_t)head, (int32_t)(m * kBlockM), (int32_t)batch};
          ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global, smem + kQ + atom * kBlockM * 128,
                                    &arg->map_q, c, &ctl->q_full);
        }
        // V follows one tile behind K: it is needed only after K's softmax.
        for (uint32_t i = 0; i <= n_blocks; ++i) {
          if (i < n_blocks) {
            load_half(&arg->map_k, smem + kK + k.stage * kTileBytes, batch, head, n_blocks - 1 - i, rank,
                      &ctl->k_full[k.stage], &ctl->k_empty[k.stage], k.phase);
            k.next();
          }
          if (i > 0) {
            load_half(&arg->map_v, smem + kV + v.stage * kTileBytes, batch, head, n_blocks - i, rank,
                      &ctl->v_full[v.stage], &ctl->v_empty[v.stage], v.phase);
            v.next();
          }
        }
      }
    }
    bar_sync(kBarQueryEmpty, (kScoreWarps + 1) * 32);
    // The peer still arrives on this block's empty barriers.
    if (leader) {
      for (uint32_t i = 0; i < kStages; ++i, k.next(), v.next()) {
        wait(&ctl->k_empty[k.stage], k.phase ^ 1);
        wait(&ctl->v_empty[v.stage], v.phase ^ 1);
      }
    }
    return;
  }

  const uint32_t wg = warp / 4 % 4, mh = wg & 1, half = wg >> 1, warp_row = warp % 4 * 16;
  Ring ring;
  if (warp < kScoreWarps) {
    uint32_t parity = 0, q_phase = 0;
    bar_arrive(kBarQueryEmpty, (kScoreWarps + 1) * 32);
    for (uint32_t t = blockIdx.x; t < tiles; t += gridDim.x) {
      wait(&ctl->q_full, q_phase);
      q_phase ^= 1;
      score_tile(smem, mh, half, warp_row, n_blocks, arg->scale, ring, parity);
      bar_arrive(kBarQueryEmpty, (kScoreWarps + 1) * 32);
    }
    bar_sync(kBarPEmpty + mh, 512);
    return;
  }

  bar_arrive(kBarPEmpty + mh, 512);
  for (uint32_t t = blockIdx.x; t < tiles; t += gridDim.x) {
    value_tile(smem, mh, half, warp_row, n_blocks, ring);
    if (threadIdx.x == kScoreWarps * 32) {
      const uint32_t m = t % m_blocks, head = t / m_blocks % heads, batch = t / m_blocks / heads;
      for (uint32_t atom = 0; atom < kDim / kAtom; ++atom) {
        const int32_t c[4] = {(int32_t)(atom * kAtom), (int32_t)head, (int32_t)(m * kBlockM), (int32_t)batch};
        ptx::cp_async_bulk_tensor(ptx::space_global, ptx::space_shared, &arg->map_o, c, smem + kO + atom * kBlockM * 128);
      }
      ptx::cp_async_bulk_commit_group();
    }
  }
  if (threadIdx.x == kScoreWarps * 32)
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
}
