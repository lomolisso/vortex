#ifndef _FLUIDX3D_COMMON_H_
#define _FLUIDX3D_COMMON_H_

#include <stdint.h>

#if !defined(LBM_NX) || !defined(LBM_NY) || !defined(LBM_NZ)
#error "LBM_NX, LBM_NY and LBM_NZ must be set (Makefile)"
#endif

namespace fx {

constexpr uint32_t Nx = LBM_NX, Ny = LBM_NY, Nz = LBM_NZ;
constexpr uint32_t N = Nx * Ny * Nz;
constexpr uint32_t Q = 19;
constexpr uint32_t kWorkgroup = 64;     // FluidX3D's WORKGROUP_SIZE
constexpr float kOmega = 2.85714296E-1f; // 1/tau for nu = 1

static_assert(N % kWorkgroup == 0, "a whole number of work-groups");

} // namespace fx

// fi: float [Q][N], one array per direction; flags: uint8 [N].
typedef struct {
  uint64_t fi, flags;
  uint64_t t;
} kernel_arg_t;

#endif
