#ifndef _TK_BF16_GEMM_COMMON_H_
#define _TK_BF16_GEMM_COMMON_H_

#include <stdint.h>
#include <dxa_tmap.h>

// ThunderKittens' matmul_template<2, 4, 8>: a block computes a 128 x 256 tile
// of C from 64-deep slices of A and B that pass through 4 input stages.
constexpr uint32_t kTile = 64;                        // bf16 elements per side
constexpr uint32_t kTileBytes = kTile * kTile * 2;
constexpr uint32_t kMBlock = 2;                       // tiles of A per stage
constexpr uint32_t kNBlock = 4;                       // tiles of B per stage
constexpr uint32_t kSuperM = 8;
constexpr uint32_t kStages = 4;
constexpr uint32_t kInputBytes = (kMBlock + kNBlock) * kTileBytes;
constexpr uint32_t kFinishBytes = kMBlock * kNBlock * kTileBytes;

// The H100's 227 KB: the finish block lies over the last input stages, and
// the semaphores (static shared memory there) take the last kilobyte.
constexpr uint32_t kDynSmem = 227 * 1024 - 1024;
constexpr uint32_t kFinishOffset = (kDynSmem - kFinishBytes) / 1024 * 1024;
constexpr uint32_t kSmemSize = kDynSmem + 1024;
constexpr uint32_t kFitStages = (kFinishOffset - 1024) / kInputBytes;
constexpr uint32_t kSafeStages = kFitStages < kStages ? kFitStages : kStages;

// 2 consumer warpgroups of m64 n256 there, 8 of m64 n64 here.
constexpr uint32_t kConsumerWarps = kMBlock * kNBlock * 4;
constexpr uint32_t kProducerWarps = 4;
constexpr uint32_t kBlockThreads = (kConsumerWarps + kProducerWarps) * 32;

typedef struct {
  vx_tensor_map_t map_a, map_b, map_c;
  uint32_t m, n, k, pad;
} __attribute__((aligned(64))) kernel_arg_t;

#endif
