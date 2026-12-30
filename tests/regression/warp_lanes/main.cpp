// warp_lanes: launches blocks whose last warp is partly filled, each after a
// launch of full warps, and checks that exactly the block's lanes ran and that
// each lane holds its own thread index.

#include <vortex2.h>
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n",          \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

int main() {
  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));

  uint64_t cores = 0, nw = 0, nt = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "warp_lanes", &kernel));

  const uint32_t T = (uint32_t)nt, S = (uint32_t)(nw * nt);
  // More blocks than the SMs hold at once, so warps are reused inside a launch too.
  const uint32_t grid = (uint32_t)(cores * nw + 1);
  std::vector<uint32_t> sizes;
  for (uint32_t partial : {1u, T / 2, T - 1, T + 1, 2 * T - 1, S - 1}) {
    if (partial >= 1 && partial <= S) {
      sizes.push_back(T);
      sizes.push_back(partial);
    }
  }

  vx_buffer_h buf = nullptr;
  std::vector<uint32_t> out((size_t)grid * S);
  const uint64_t bytes = out.size() * sizeof(uint32_t);
  CHECK(vx_buffer_create(dev, bytes, VX_MEM_READ_WRITE, &buf));

  uint32_t errors = 0;
  for (uint32_t size : sizes) {
    std::fill(out.begin(), out.end(), 0u);
    CHECK(vx_enqueue_write(q, buf, 0, out.data(), bytes, 0, nullptr, nullptr));
    kernel_arg_t arg = {};
    CHECK(vx_buffer_address(buf, &arg.out_addr));
    arg.stride = S;
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &arg;
    li.args_size    = sizeof(arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid;
    li.block_dim[0] = size;
    vx_event_h ev = nullptr, rd = nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
    CHECK(vx_enqueue_read(q, out.data(), buf, 0, bytes, 1, &ev, &rd));
    CHECK(vx_event_wait_value(rd, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(rd);
    vx_event_release(ev);
    uint32_t bad = 0;
    for (uint32_t b = 0; b < grid; ++b) {
      for (uint32_t l = 0; l < S; ++l) {
        const uint32_t got = out[(size_t)b * S + l], want = (l < size) ? l + 1 : 0;
        if (got != want && bad++ < 4)
          std::printf("*** block of %u threads, block %u, lane %u: %u, expected %u\n", size, b, l, got, want);
      }
    }
    std::printf("block of %u threads: %u wrong lanes\n", size, bad);
    errors += bad;
  }

  vx_buffer_release(buf);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
