// release_wait: a release, a CTA fence and a wsync wait for the older loads and
// atomics of their warp, also for those that write no register and for all packets
// of a split one: the high threads hit and are answered first, the others miss.
//  - behind the access the instruction ends later than alone by more than half of
//    what the access takes when its result is used,
//  - every atomic was performed once.
// H100: a release is ordered behind all older accesses of its thread.

#include <vortex2.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "common.h"

#define CHECK(x)                                                         \
  do {                                                                   \
    vx_result_t r_ = (x);                                                \
    if (r_ != VX_SUCCESS) {                                              \
      std::printf("Error: '%s' returned %d\nFAILED!\n", #x, (int)r_);    \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

static const char* const kOld[NUM_OLDS] = {"none", "load", "load x0", "atomic", "atomic x0"};
static const char* const kOp[NUM_OPS] = {"use", "release", "fence.cta", "wsync"};

int main() {
  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t nt = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  if (nt != 32) {
    std::printf("needs 32 threads\nFAILED!\n");
    return 1;
  }

  const size_t steps = NUM_OLDS * NUM_OPS * ROUNDS;
  std::vector<uint32_t> cold((steps * COLD + 1) * LINE_BYTES / 4, 0), warm(2 * LINE_BYTES / 4, 0), time(steps, 0);
  vx_buffer_h cold_buf, warm_buf, time_buf;
  arg_t arg = {};
  CHECK(vx_buffer_create(dev, cold.size() * 4, VX_MEM_READ_WRITE, &cold_buf));
  CHECK(vx_buffer_create(dev, warm.size() * 4, VX_MEM_READ_WRITE, &warm_buf));
  CHECK(vx_buffer_create(dev, time.size() * 4, VX_MEM_READ_WRITE, &time_buf));
  uint64_t cold_base, warm_base;
  CHECK(vx_buffer_address(cold_buf, &cold_base));
  CHECK(vx_buffer_address(warm_buf, &warm_base));
  CHECK(vx_buffer_address(time_buf, &arg.time_addr));
  arg.cold_addr = (cold_base + LINE_BYTES - 1) / LINE_BYTES * LINE_BYTES;
  arg.warm_addr = (warm_base + LINE_BYTES - 1) / LINE_BYTES * LINE_BYTES;
  vx_event_h w[3], run, rd[3];
  CHECK(vx_enqueue_write(q, cold_buf, 0, cold.data(), cold.size() * 4, 0, nullptr, &w[0]));
  CHECK(vx_enqueue_write(q, warm_buf, 0, warm.data(), warm.size() * 4, 0, nullptr, &w[1]));
  CHECK(vx_enqueue_write(q, time_buf, 0, time.data(), time.size() * 4, 0, nullptr, &w[2]));

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "main", &kernel));
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = 1;
  li.block_dim[0] = nt;
  li.grid_dim[1]  = li.grid_dim[2] = li.block_dim[1] = li.block_dim[2] = 1;
  li.lmem_size    = 128;
  CHECK(vx_enqueue_launch(q, &li, 3, w, &run));
  CHECK(vx_enqueue_read(q, cold.data(), cold_buf, 0, cold.size() * 4, 1, &run, &rd[0]));
  CHECK(vx_enqueue_read(q, warm.data(), warm_buf, 0, warm.size() * 4, 1, &run, &rd[1]));
  CHECK(vx_enqueue_read(q, time.data(), time_buf, 0, time.size() * 4, 1, &run, &rd[2]));
  for (auto e : rd)
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));

  int errors = 0;
  // The best counted round: an instruction that waits does so in every one.
  auto best = [&](int old, int op) {
    const uint32_t* t = &time[(old * NUM_OPS + op) * ROUNDS];
    return int64_t(*std::min_element(t + 1, t + ROUNDS));
  };
  for (int old = OLD_LOAD; old < NUM_OLDS; ++old) {
    const int with_result = (old == OLD_LOAD_X0) ? OLD_LOAD : (old == OLD_AMO_X0) ? OLD_AMO : old;
    const int64_t miss = best(with_result, OP_USE) - best(OLD_NONE, OP_USE);
    if (miss < 100) {
      std::printf("*** the %s's miss of %ld cycles is too short\n", kOld[with_result], (long)miss);
      ++errors;
    }
    for (int op = OP_RELEASE; op < NUM_OPS; ++op) {
      const int64_t t0 = best(OLD_NONE, op), t1 = best(old, op);
      std::printf("%-10s past it after %4ld cycles, %4ld behind the %s, which takes %4ld\n",
                  kOp[op], (long)t0, (long)t1, kOld[old], (long)miss);
      if (t0 <= 0 || t1 - t0 < miss / 2) {
        std::printf("*** %s does not wait for the older %s\n", kOp[op], kOld[old]);
        ++errors;
      }
    }
  }

  const size_t c0 = (arg.cold_addr - cold_base) / 4, w0 = (arg.warm_addr - warm_base) / 4;
  for (size_t s = 0; s < steps; ++s) {
    const uint32_t want = s / (NUM_OPS * ROUNDS) >= OLD_AMO;
    for (size_t t = 0; t < COLD; ++t) {
      const uint32_t got = cold[c0 + (s * COLD + t) * LINE_BYTES / 4];
      if (got != want) {
        std::printf("*** step %zu thread %zu: %u, expected %u\n", s, t, got, want);
        ++errors;
      }
    }
  }
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t want = t < COLD ? 0 : 2 * NUM_OPS * ROUNDS;
    if (warm[w0 + t] != want) {
      std::printf("*** warm word of thread %zu: %u, expected %u\n", t, warm[w0 + t], want);
      ++errors;
    }
  }

  for (auto e : w) vx_event_release(e);
  for (auto e : rd) vx_event_release(e);
  vx_event_release(run);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_buffer_release(cold_buf);
  vx_buffer_release(warm_buf);
  vx_buffer_release(time_buf);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
