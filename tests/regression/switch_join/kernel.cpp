#include <vx_spawn2.h>
#include "common.h"

// The threads of one warp take different cases of a switch. The code of a case must
// stay in front of the vx_join that ends it, otherwise its threads keep old values.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x;
  auto in = reinterpret_cast<const uint32_t*>(arg->in_addr) + 3 * me;
  auto out = reinterpret_cast<uint32_t*>(arg->out_addr) + arg->passes * me;
  uint32_t c = in[0], a = in[1], b = in[2];
  for (uint32_t p = 0; p < arg->passes; ++p) {
    a = sj_eval(c, a, b);
    out[p] = a;
    c = (c + 1) % SJ_CASES;
    b += 0x9e3779b9u;
  }
}
