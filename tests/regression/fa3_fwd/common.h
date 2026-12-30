#ifndef _FA3_FWD_COMMON_H_
#define _FA3_FWD_COMMON_H_

#include <stdint.h>
#include <dxa_tmap.h>

constexpr uint32_t kDim = 128;                    // head dimension
constexpr uint32_t kBlockM = 128, kBlockN = 128;  // query rows x key rows of a tile
constexpr uint32_t kStages = 2;
constexpr uint32_t kClusterM = 2;
constexpr uint32_t kAtom = 64;                    // bf16 elements in a 128-byte swizzle row
constexpr uint32_t kTileBytes = 128 * 128 * 2;    // Q, K, V, P and O tiles are all 128 x 128

// Shared memory.
constexpr uint32_t kQ = 0;
constexpr uint32_t kK = kQ + kTileBytes;
constexpr uint32_t kV = kK + kStages * kTileBytes;
constexpr uint32_t kP = kV + kStages * kTileBytes;
constexpr uint32_t kO = kP + kTileBytes;
constexpr uint32_t kCtl = kO + kTileBytes;
constexpr uint32_t kSmemSize = 227 * 1024;

// Four warpgroups of m64 n64 for S = Q K^T, four for O = P V, one producer warp.
constexpr uint32_t kScoreWarps = 16, kValueWarps = 16;
constexpr uint32_t kBlockThreads = (kScoreWarps + kValueWarps + 1) * 32;

typedef struct {
  vx_tensor_map_t map_q, map_k, map_v, map_o;
  uint32_t batch, heads, m_blocks, n_blocks;
  float scale;       // log2(e) / sqrt(d)
  uint32_t pad[3];
} __attribute__((aligned(64))) kernel_arg_t;

#endif
