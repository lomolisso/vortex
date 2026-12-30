// A forward FFT of N = N1 * N2 points in two passes (Bailey's four-step
// method with the transposes folded into the passes, as GPU libraries do for
// lengths beyond shared memory):
//   1. fft_columns_transpose: N1-point FFTs down the columns of x[N1][N2],
//      times w_N^(j2 k1), written as the rows of mid[N2][N1];
//   2. fft_columns: N2-point FFTs down the columns of mid, written in natural
//      order as X[k2][k1].
// So every block reads one narrow column strip that all blocks of the previous
// pass wrote: an all-to-all exchange through the L2.
//
// A block transforms 8 columns in shared memory with one thread per 8 points:
// Stockham radix-8 passes (8 * 8 * 8), and a radix-2 pass for 1024.

#include <vx_cuda.h>
#include "common.h"

struct cplx { float x, y; };

__forceinline__ cplx operator+(cplx a, cplx b) { return {a.x + b.x, a.y + b.y}; }
__forceinline__ cplx operator-(cplx a, cplx b) { return {a.x - b.x, a.y - b.y}; }
__forceinline__ cplx operator*(cplx a, cplx b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
__forceinline__ cplx mul_minus_i(cplx a) { return {a.y, -a.x}; }

__forceinline__ void radix2(cplx& a, cplx& b) {
  const cplx t = a - b;
  a = a + b;
  b = t;
}

__forceinline__ void radix4(cplx& a, cplx& b, cplx& c, cplx& d) { // outputs in order a b c d
  const cplx s = a + c, t = a - c, u = b + d, v = mul_minus_i(b - d);
  a = s + u;
  b = t + v;
  c = s - u;
  d = t - v;
}

__forceinline__ void radix8(cplx (&v)[8]) {
  constexpr float h = 0.70710678118654752f;
  radix2(v[0], v[4]);
  radix2(v[1], v[5]);
  radix2(v[2], v[6]);
  radix2(v[3], v[7]);
  v[5] = {h * (v[5].x + v[5].y), h * (v[5].y - v[5].x)};
  v[6] = mul_minus_i(v[6]);
  v[7] = {h * (v[7].y - v[7].x), -h * (v[7].x + v[7].y)};
  radix4(v[0], v[1], v[2], v[3]);
  radix4(v[4], v[5], v[6], v[7]);
  const cplx x1 = v[4], x2 = v[1], x3 = v[5], x4 = v[2], x5 = v[6], x6 = v[3];
  v[1] = x1;
  v[2] = x2;
  v[3] = x3;
  v[4] = x4;
  v[5] = x5;
  v[6] = x6;
}

// Transforms 8 columns of len points; on return v[r] is point j + r * len / 8.
__forceinline__ void fft_strip(const kernel_arg_t* arg, volatile cplx* smem, uint32_t column, uint32_t j, uint32_t first,
                               cplx (&v)[8]) {
  const uint32_t len = arg->len, eighth = len / 8;
  const cplx* src = (const cplx*)arg->src;
  const cplx* w = (const cplx*)arg->w1024;
  for (uint32_t r = 0; r < 8; ++r)
    v[r] = src[(size_t)(j + r * eighth) * arg->columns + first + column];

  auto store = [&](uint32_t point, cplx a) __attribute__((always_inline)) {
    smem[point * kColumns + column].x = a.x;
    smem[point * kColumns + column].y = a.y;
  };
  auto load = [&](uint32_t point) __attribute__((always_inline)) {
    cplx a;
    a.x = smem[point * kColumns + column].x;
    a.y = smem[point * kColumns + column].y;
    return a;
  };

  uint32_t ns = 1; // length of the transforms finished so far
  for (;;) {
    const uint32_t in = j % ns, step = 1024 / (8 * ns);
    if (ns > 1) {
      for (uint32_t r = 1; r < 8; ++r)
        v[r] = v[r] * w[in * r * step];
    }
    radix8(v);
    if (ns * 8 == len)
      return;
    const uint32_t base = j / ns * ns * 8 + in;
    for (uint32_t r = 0; r < 8; ++r)
      store(base + r * ns, v[r]);
    __syncthreads();
    for (uint32_t r = 0; r < 8; ++r)
      v[r] = load(j + r * eighth);
    __syncthreads();
    ns *= 8;
    if (ns * 2 == len) {
      for (uint32_t r = 0; r < 4; ++r) {
        v[r + 4] = v[r + 4] * w[j + r * eighth];
        radix2(v[r], v[r + 4]);
      }
      return;
    }
  }
}

__global__ void fft_columns_transpose(kernel_arg_t* __UNIFORM__ arg) {
  volatile cplx* smem = (volatile cplx*)__local_mem();
  const uint32_t len = arg->len, first = blockIdx.x * kColumns, tid = threadIdx.x;
  const uint32_t column = tid % kColumns, j = tid / kColumns;
  cplx v[8];
  fft_strip(arg, smem, column, j, first, v);

  const cplx* w1024 = (const cplx*)arg->w1024;
  const cplx* w_n = (const cplx*)arg->w_n;
  for (uint32_t r = 0; r < 8; ++r) {
    const uint32_t k = j + r * (len / 8), e = (first + column) * k; // < N <= 2^20
    const cplx t = v[r] * (w1024[(e >> 10) * arg->n_step] * w_n[e & 1023]);
    smem[k * kColumns + column].x = t.x;
    smem[k * kColumns + column].y = t.y;
  }
  __syncthreads();
  // Neighbouring threads write neighbouring points of one row.
  cplx* dst = (cplx*)arg->dst + (size_t)first * len + tid;
  for (uint32_t c = 0; c < kColumns; ++c) {
    cplx t;
    t.x = smem[tid * kColumns + c].x;
    t.y = smem[tid * kColumns + c].y;
    dst[(size_t)c * len] = t;
  }
}

__global__ void fft_columns(kernel_arg_t* __UNIFORM__ arg) {
  volatile cplx* smem = (volatile cplx*)__local_mem();
  const uint32_t first = blockIdx.x * kColumns, column = threadIdx.x % kColumns, j = threadIdx.x / kColumns;
  cplx v[8];
  fft_strip(arg, smem, column, j, first, v);
  cplx* dst = (cplx*)arg->dst;
  for (uint32_t r = 0; r < 8; ++r)
    dst[(size_t)(j + r * (arg->len / 8)) * arg->columns + first + column] = v[r];
}
