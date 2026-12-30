// FluidX3D's stream_collide: D3Q19, single relaxation time, in-place
// streaming (Esoteric-Pull), one value array per direction, periodic box.
// Port of FluidX3D src/kernel.cpp (b85d64e) as its preprocessor resolves it
// under BENCHMARK on one domain; helpers keep their names and bodies.
// Departures:
// - populations are stored as fp32 (FluidX3D's default). The H100 profile used
//   FP16S; this machine has no fp16 conversion instruction, so FP16S would
//   measure its software conversion instead of the lattice;
// - 1/rho is an IEEE division, not the H100's approximate reciprocal;
// - rho and u are not passed: stream_collide does not touch them.

#include <vx_cuda.h>
#include "common.h"

using namespace fx;
typedef unsigned int uint;

#define FX static __forceinline__

#define TYPE_S 0x01
#define TYPE_G 0x20
#define TYPE_BO 0x03
#define TYPE_SU 0x38

FX float sq(float x) { return x * x; }
FX uint64_t index_f(uint n, uint i) { return (uint64_t)i * N + n; }

FX void neighbors(const uint n, uint* j) {
  const uint t = n % (Nx * Ny);
  const uint x = t % Nx, y = t / Nx, z = n / (Nx * Ny);
  const uint x0 = x, xp = (x + 1u) % Nx, xm = (x + Nx - 1u) % Nx;
  const uint y0 = y * Nx, yp = ((y + 1u) % Ny) * Nx, ym = ((y + Ny - 1u) % Ny) * Nx;
  const uint z0 = z * (Ny * Nx), zp = ((z + 1u) % Nz) * (Ny * Nx), zm = ((z + Nz - 1u) % Nz) * (Ny * Nx);
  j[0] = n;
  j[1] = xp + y0 + z0; j[2] = xm + y0 + z0;    // +00 -00
  j[3] = x0 + yp + z0; j[4] = x0 + ym + z0;    // 0+0 0-0
  j[5] = x0 + y0 + zp; j[6] = x0 + y0 + zm;    // 00+ 00-
  j[7] = xp + yp + z0; j[8] = xm + ym + z0;    // ++0 --0
  j[9] = xp + y0 + zp; j[10] = xm + y0 + zm;   // +0+ -0-
  j[11] = x0 + yp + zp; j[12] = x0 + ym + zm;  // 0++ 0--
  j[13] = xp + ym + z0; j[14] = xm + yp + z0;  // +-0 -+0
  j[15] = xp + y0 + zm; j[16] = xm + y0 + zp;  // +0- -0+
  j[17] = x0 + yp + zm; j[18] = x0 + ym + zp;  // 0+- 0-+
}

FX void calculate_f_eq(const float rho, float ux, float uy, float uz, float* feq) {
  const float w0 = 1.0f / 3.0f, ws = 1.0f / 18.0f, we = 1.0f / 36.0f;
  const float rhom1 = rho - 1.0f;
  const float c3 = -3.0f * (sq(ux) + sq(uy) + sq(uz));
  uz *= 3.0f;
  ux *= 3.0f;
  uy *= 3.0f;
  feq[0] = w0 * fmaf(rho, 0.5f * c3, rhom1);
  const float u0 = ux + uy, u1 = ux + uz, u2 = uy + uz, u3 = ux - uy, u4 = ux - uz, u5 = uy - uz;
  const float rhos = ws * rho, rhoe = we * rho, rhom1s = ws * rhom1, rhom1e = we * rhom1;
#define PAIR(i, u, r, m)                                             \
  feq[i] = fmaf(r, fmaf(0.5f, fmaf(u, u, c3), u), m);                \
  feq[i + 1] = fmaf(r, fmaf(0.5f, fmaf(u, u, c3), -u), m)
  PAIR(1, ux, rhos, rhom1s);
  PAIR(3, uy, rhos, rhom1s);
  PAIR(5, uz, rhos, rhom1s);
  PAIR(7, u0, rhoe, rhom1e);
  PAIR(9, u1, rhoe, rhom1e);
  PAIR(11, u2, rhoe, rhom1e);
  PAIR(13, u3, rhoe, rhom1e);
  PAIR(15, u4, rhoe, rhom1e);
  PAIR(17, u5, rhoe, rhom1e);
#undef PAIR
}

FX void calculate_rho_u(const float* f, float* rhon, float* uxn, float* uyn, float* uzn) {
  float rho = f[0];
#pragma unroll
  for (uint i = 1; i < Q; i++)
    rho += f[i];
  rho += 1.0f; // last, to avoid digit extinction
  const float ux = f[1] - f[2] + f[7] - f[8] + f[9] - f[10] + f[13] - f[14] + f[15] - f[16];
  const float uy = f[3] - f[4] + f[7] - f[8] + f[11] - f[12] + f[14] - f[13] + f[17] - f[18];
  const float uz = f[5] - f[6] + f[9] - f[10] + f[11] - f[12] + f[16] - f[15] + f[18] - f[17];
  const float rhom1 = 1.0f / rho;
  *rhon = rho;
  *uxn = ux * rhom1;
  *uyn = uy * rhom1;
  *uzn = uz * rhom1;
}

// Esoteric-Pull: the direction arrays of a pair swap roles every step.
FX void load_f(const uint n, float* fhn, const float* fi, const uint* j, const uint64_t odd) {
  fhn[0] = fi[index_f(n, 0)];
#pragma unroll
  for (uint i = 1; i < Q; i += 2) {
    fhn[i] = fi[index_f(n, odd ? i : i + 1)];
    fhn[i + 1] = fi[index_f(j[i], odd ? i + 1 : i)];
  }
}
FX void store_f(const uint n, const float* fhn, float* fi, const uint* j, const uint64_t odd) {
  fi[index_f(n, 0)] = fhn[0];
#pragma unroll
  for (uint i = 1; i < Q; i += 2) {
    fi[index_f(j[i], odd ? i + 1 : i)] = fhn[i];
    fi[index_f(n, odd ? i : i + 1)] = fhn[i + 1];
  }
}
FX float clamp_(float x) { return fminf(fmaxf(x, -0.57735027f), 0.57735027f); }

__global__ void stream_collide(kernel_arg_t* __UNIFORM__ arg) {
  float* fi = (float*)arg->fi;
  const uint8_t* flags = (const uint8_t*)arg->flags;
  const uint64_t __UNIFORM__ odd = arg->t % 2;
  const uint n = blockIdx.x * kWorkgroup + threadIdx.x;
  const uint8_t flagsn = flags[n];
  if ((flagsn & TYPE_BO) == TYPE_S || (flagsn & TYPE_SU) == TYPE_G)
    return;

  uint j[Q];
  neighbors(n, j);
  float fhn[Q], feq[Q];
  load_f(n, fhn, fi, j, odd);

  float rhon, uxn, uyn, uzn;
  calculate_rho_u(fhn, &rhon, &uxn, &uyn, &uzn);
  uxn = clamp_(uxn);
  uyn = clamp_(uyn);
  uzn = clamp_(uzn);
  calculate_f_eq(rhon, uxn, uyn, uzn, feq);
#pragma unroll
  for (uint i = 0; i < Q; i++)
    fhn[i] = fmaf(1.0f - kOmega, fhn[i], kOmega * feq[i]);
  store_f(n, fhn, fi, j, odd);
}
