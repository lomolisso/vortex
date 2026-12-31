#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define CHECK(expr) \
  do { int ret_ = (expr); if (ret_) { std::printf("Error: '%s' returned %d!\n", #expr, ret_); std::exit(-1); } } while (0)

int main(int argc, char** argv) {
  const char* kernel_file = "kernel.vxbin";
  uint32_t passes = 2 * SJ_CASES, blocks = 4;
  int c;
  while ((c = getopt(argc, argv, "k:p:n:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'p': passes = std::atoi(optarg); break;
    case 'n': blocks = std::atoi(optarg); break;
    default: std::printf("Usage: [-k kernel] [-p passes] [-n blocks] [-h]\n"); return c == 'h' ? 0 : -1;
    }
  }

  vx_device_h dev = nullptr;
  vx_queue_h q = nullptr;
  vx_module_h mod = nullptr;
  vx_kernel_h kern = nullptr;
  vx_buffer_h bi = nullptr, bo = nullptr;
  CHECK(vx_device_open(0, &dev));
  uint64_t threads = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &threads));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CHECK(vx_queue_create(dev, &qi, &q));
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, "main", &kern));

  // Block 0: every thread in the same case. Block 1: two cases. Then all cases.
  const uint32_t total = blocks * uint32_t(threads);
  std::vector<uint32_t> in(3 * total), out(passes * total, 0xdeadbeef);
  uint32_t h = 12345;
  for (uint32_t i = 0; i < total; ++i) {
    const uint32_t b = i / uint32_t(threads);
    in[3 * i] = b == 0 ? 0 : b == 1 ? (i & 1) * 6 : i % SJ_CASES;
    in[3 * i + 1] = h = h * 1664525u + 1013904223u;
    in[3 * i + 2] = h = h * 1664525u + 1013904223u;
  }
  kernel_arg_t arg{};
  arg.passes = passes;
  CHECK(vx_buffer_create(dev, in.size() * 4, VX_MEM_READ, &bi));
  CHECK(vx_buffer_create(dev, out.size() * 4, VX_MEM_WRITE, &bo));
  CHECK(vx_buffer_address(bi, &arg.in_addr));
  CHECK(vx_buffer_address(bo, &arg.out_addr));
  CHECK(vx_enqueue_write(q, bi, 0, in.data(), in.size() * 4, 0, nullptr, nullptr));
  uint32_t grid[1] = {blocks}, block[1] = {uint32_t(threads)};
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kern;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = grid[0];
  li.block_dim[0] = block[0];
  vx_event_h run = nullptr, rd = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &run));
  CHECK(vx_enqueue_read(q, out.data(), bo, 0, out.size() * 4, 1, &run, &rd));
  CHECK(vx_event_wait_value(rd, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(rd);
  vx_event_release(run);

  int errors = 0;
  for (uint32_t i = 0; i < total; ++i) {
    uint32_t cs = in[3 * i], a = in[3 * i + 1], b = in[3 * i + 2];
    for (uint32_t p = 0; p < passes; ++p) {
      a = sj_eval(cs, a, b);
      const uint32_t got = out[i * passes + p];
      if (got != a) {
        if (errors++ < 16)
          std::printf("*** block %u thread %u pass %u case %u: expected 0x%x, actual 0x%x\n", i / uint32_t(threads),
                      i % uint32_t(threads), p, cs, a, got);
        break;  // later passes start from the wrong value
      }
      cs = (cs + 1) % SJ_CASES;
      b += 0x9e3779b9u;
    }
  }
  std::printf("%d of %u threads wrong\n", errors, total);
  vx_device_dump_perf(dev, stdout);
  vx_buffer_release(bi);
  vx_buffer_release(bo);
  vx_kernel_release(kern);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  if (errors) { std::printf("Found %d errors!\nFAILED!\n", errors); return 1; }
  std::printf("PASSED!\n");
  return 0;
}
