#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_cuda_fp.h>
#include "common.h"

static inline __attribute__((always_inline)) uint32_t f_bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t in = reinterpret_cast<const uint64_t*>(arg->in_addr)[i];
  const __half a = __ushort_as_half((unsigned short)in), b = __ushort_as_half((unsigned short)(in >> 16)),
               c = __ushort_as_half((unsigned short)(in >> 32));
  uint32_t r = 0;
  switch (arg->op) {
#define X(n, e) case HO_##n: r = (uint32_t)(e); break;
    HO_OPS(X)
#undef X
  }
  reinterpret_cast<uint32_t*>(arg->out_addr)[i] = r;
}
