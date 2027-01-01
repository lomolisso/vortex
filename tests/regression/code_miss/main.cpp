// What one line costs a warp, for instructions and for data: from the DRAM, from the
// shared cache and from the first cache. -w warps walk side by side.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
  do {                                                          \
    int _ret = _expr;                                           \
    if (0 == _ret)                                              \
      break;                                                    \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);    \
    exit(-1);                                                   \
  } while (false)

int main(int argc, char** argv) {
  uint32_t warps = 1;
  for (int c; (c = getopt(argc, argv, "w:")) != -1;) {
    if (c != 'w' || (warps = atoi(optarg)) == 0)
      return 1;
  }
  static const char* const names[STEPS] = {"code dram", "code l2", "code l1", "full dram", "full l2", "data dram", "data l2", "data l1"};
  static const uint32_t lines[STEPS] = {LINES, LINES, NEAR, LINES, LINES, LINES, LINES, LINES};
  vx_device_h device = nullptr;
  vx_queue_h queue = nullptr;
  vx_buffer_h list = nullptr, out = nullptr;
  vx_module_h module_ = nullptr;
  vx_kernel_h kernel = nullptr;
  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));
  uint64_t threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &threads));
  kernel_arg_t arg = {};
  RT_CHECK(vx_buffer_create(device, LINES * LINE, VX_MEM_READ_WRITE, &list));
  RT_CHECK(vx_buffer_create(device, warps * (STEPS + 1) * 8, VX_MEM_READ_WRITE, &out));
  RT_CHECK(vx_buffer_address(list, &arg.list_addr));
  RT_CHECK(vx_buffer_address(out, &arg.out_addr));
  std::vector<uint64_t> words(LINES * LINE / 8, 0);
  for (uint32_t i = 0; i < LINES; ++i)
    words[i * LINE / 8] = arg.list_addr + ((i + 1) % LINES) * LINE;
  RT_CHECK(vx_enqueue_write(queue, list, 0, words.data(), LINES * LINE, 0, nullptr, nullptr));
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel      = kernel;
  li.args_host   = &arg;
  li.args_size   = sizeof(arg);
  li.ndim        = 1;
  li.grid_dim[0] = warps;
  li.grid_dim[1] = li.grid_dim[2] = 1;
  li.block_dim[0] = threads;
  li.block_dim[1] = li.block_dim[2] = 1;
  vx_event_h done = nullptr;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &done));
  RT_CHECK(vx_event_wait_value(done, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(done);
  std::vector<uint64_t> t(warps * (STEPS + 1));
  vx_event_h read = nullptr;
  RT_CHECK(vx_enqueue_read(queue, t.data(), out, 0, warps * (STEPS + 1) * 8, 0, nullptr, &read));
  RT_CHECK(vx_event_wait_value(read, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read);
  for (uint32_t s = 0; s < STEPS; ++s)
    printf("PERF: %s cycles=%lu per_line=%.2f\n", names[s], (unsigned long)t[s], double(t[s]) / lines[s]);
  bool ok = true;
  for (uint32_t w = 0; w < warps; ++w)
    ok &= (t[w * (STEPS + 1) + STEPS] == arg.list_addr);
  vx_kernel_release(kernel);
  vx_module_release(module_);
  vx_buffer_release(list);
  vx_buffer_release(out);
  vx_queue_release(queue);
  vx_device_release(device);
  printf(ok ? "PASSED!\n" : "FAILED!\n");
  return ok ? 0 : 1;
}
