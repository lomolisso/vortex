#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// out[i] = in[i] + seed + i for one word in `step`, a warp's lanes side by side. Then stores alone, to `fill`:
// as many new lines per set as it has ways, so they take the ways from `in` and `out`.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const kernel_arg_t a = *arg;
  const uint32_t lanes = vx_num_warps() * vx_num_threads();
  const uint32_t lane = vx_warp_id() * vx_num_threads() + vx_thread_id();
  auto in = reinterpret_cast<volatile uint32_t*>(a.in);
  auto out = reinterpret_cast<volatile uint32_t*>(a.out);
  auto fill = reinterpret_cast<volatile uint32_t*>(a.fill);
  auto stamps = reinterpret_cast<volatile uint64_t*>(a.stamps) + vx_warp_id() * 3;
  const uint64_t begin = csr_read(VX_CSR_MCYCLE);
  for (uint32_t i = lane * a.step; i < a.words; i += lanes * a.step)
    out[i] = in[i] + a.seed + i;
  vx_fence();
  for (uint32_t i = lane * a.step; i < a.words; i += lanes * a.step)
    fill[i] = a.seed ^ ~i;
  vx_fence();
  const uint64_t end = csr_read(VX_CSR_MCYCLE);
  if (vx_thread_id() == 0) {
    stamps[0] = begin;
    stamps[1] = end;
    stamps[2] = vx_core_id();
  }
}
