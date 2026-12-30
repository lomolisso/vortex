#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// Indexed by the hardware lane, so a lane that should be off leaves a mark.
__kernel void warp_lanes(kernel_arg_t* __UNIFORM__ arg) {
  auto out = reinterpret_cast<uint32_t*>(arg->out_addr);
  uint32_t lane = csr_read(VX_CSR_CTA_RANK) * vx_num_threads() + vx_thread_id();
  out[blockIdx.x * arg->stride + lane] = threadIdx.x + 1;
}
