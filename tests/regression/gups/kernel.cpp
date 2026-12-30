// HPCC RandomAccess on one shared table: every thread walks its own stretch of
// the benchmark's update stream and applies T[a mod N] ^= a with a 64-bit
// atomic whose result is not used. The benchmark tolerates lost updates; the
// atomic loses none, so the host can demand the exact table.

#include <vx_cuda.h>
#include "common.h"

__global__ void gups_update(kernel_arg_t* __UNIFORM__ arg) {
  unsigned long long* table = (unsigned long long*)arg->table;
  const uint64_t mask = arg->table_mask;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t n = arg->updates_per_thread;
  uint64_t a = ((const uint64_t*)arg->starts)[tid];
  for (uint32_t i = 0; i < n; ++i) {
    a = (a << 1) ^ ((uint64_t)((int64_t)a >> 63) & GUPS_POLY);
    atomicXor(&table[a & mask], (unsigned long long)a);
  }
}
