// wait_hol: an instruction that waits for its own warp's older instructions must not
// keep another warp out of a shared unit. Warp 0 runs a load that misses and then a
// barrier, fence, release or exit; warp 1 meanwhile takes times that need the
// special-function unit, or that and the load/store unit.
//  - warp 1's longest time between two samples exceeds what the load alone and the
//    instruction alone cost it by less than half the miss,
//  - the instruction does wait: behind the miss it takes warp 0 longer than alone,
//    by more than half the miss.
// H100: bar.sync and the fences park their own warp only.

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

static const char* const kName[NUM_OPS] = {"none", "sync", "arrive", "wsync", "fence.cta", "fence.proxy", "release", "fence"};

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

  const uint32_t rounds = NUM_NEEDS * NUM_OPS * ROUNDS;
  const size_t lines = (rounds + 1) * nt;   // per launch
  std::vector<uint32_t> src(NUM_NEEDS * lines * LINE_BYTES / 4);
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = uint32_t(i) * 0x9e3779b9u;
  std::vector<rec_t> rec(2 * rounds + 1);
  std::vector<uint32_t> sum(nt);
  vx_buffer_h src_buf, rec_buf, sum_buf;
  arg_t arg = {};
  CHECK(vx_buffer_create(dev, src.size() * 4 + LINE_BYTES, VX_MEM_READ, &src_buf));
  CHECK(vx_buffer_create(dev, rec.size() * sizeof(rec_t), VX_MEM_READ_WRITE, &rec_buf));
  CHECK(vx_buffer_create(dev, nt * 4, VX_MEM_READ_WRITE, &sum_buf));
  CHECK(vx_buffer_address(src_buf, &arg.src_addr));
  CHECK(vx_buffer_address(rec_buf, &arg.rec_addr));
  CHECK(vx_buffer_address(sum_buf, &arg.sum_addr));
  const uint64_t pad = (LINE_BYTES - arg.src_addr % LINE_BYTES) % LINE_BYTES;
  const uint64_t src_base = arg.src_addr + pad;
  CHECK(vx_enqueue_write(q, src_buf, pad, src.data(), src.size() * 4, 0, nullptr, nullptr));
  vx_event_h wr = nullptr, run = nullptr, rd = nullptr, rd2 = nullptr;
  CHECK(vx_enqueue_write(q, rec_buf, 0, rec.data(), rec.size() * sizeof(rec_t), 0, nullptr, &wr));

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  int errors = 0;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "main", &kernel));
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = 1;
  li.block_dim[0] = WARPS * nt;
  li.grid_dim[1]  = li.grid_dim[2] = li.block_dim[1] = li.block_dim[2] = 1;
  li.lmem_size    = 128;

  auto time = [](const rec_t& x) { return int64_t(x.op_end - x.op_start); };
  auto gap = [](const rec_t& x) { return int64_t(x.gap); };
  // The best counted round: a hold shows in every one.
  auto best = [&](int need, int miss, int op, auto f) {
    int64_t b = INT64_MAX;
    for (int r = 1; r < ROUNDS; ++r)
      b = std::min(b, f(rec[((need * 2 + miss) * NUM_OPS + op) * ROUNDS + r]));
    return b;
  };
  auto fail = [&](const char* op, const char* what) {
    std::printf("*** %s %s\n", op, what);
    ++errors;
  };

  // Each launch runs everything and reports one need; it has lines of its own, which
  // no launch has brought near.
  for (int need = 0; need < NUM_NEEDS; ++need) {
    arg.exit_need = need;
    arg.src_addr  = src_base + need * lines * LINE_BYTES;
    CHECK(vx_enqueue_launch(q, &li, 1, &wr, &run));
    CHECK(vx_enqueue_read(q, rec.data(), rec_buf, 0, rec.size() * sizeof(rec_t), 1, &run, &rd));
    CHECK(vx_enqueue_read(q, sum.data(), sum_buf, 0, nt * 4, 1, &run, &rd2));
    CHECK(vx_event_wait_value(rd, 1, VX_TIMEOUT_INFINITE));
    CHECK(vx_event_wait_value(rd2, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(run);
    vx_event_release(rd);
    vx_event_release(rd2);
    for (uint32_t t = 0; t < nt; ++t) {
      uint32_t want = 0;
      for (uint32_t r = 0; r < rounds; ++r)
        want += src[(need * lines + r * nt + t) * LINE_BYTES / 4];
      if (sum[t] != want) {
        std::printf("*** thread %u: loaded values sum to %08x, expected %08x\n", t, sum[t], want);
        ++errors;
      }
    }

    std::printf("the other warp needs the %s unit\n", need == NEED_SFU ? "special-function" : "load/store");
    const int64_t miss = best(need, 1, OP_NONE, time) - best(need, 0, OP_NONE, time);
    const int64_t idle = best(need, 0, OP_NONE, gap);
    const int64_t load = best(need, 1, OP_NONE, gap);  // what the load itself costs warp 1
    std::printf("a miss takes %ld cycles, a sample at most %ld, %ld beside the miss\n", (long)miss,
                (long)idle, (long)load);
    if (idle <= 0 || miss < 2 * load)
      fail("the miss", "is too short to show a hold");
    for (int op = 1; op < NUM_OPS; ++op) {
      const int64_t t0 = best(need, 0, op, time), t1 = best(need, 1, op, time);
      const int64_t g0 = best(need, 0, op, gap), g1 = best(need, 1, op, gap);
      std::printf("%-12s past it after %4ld cycles, %4ld behind the miss; the other warp held %4ld, %4ld\n",
                  kName[op], (long)t0, (long)t1, (long)g0, (long)g1);
      if (t0 <= 0 || g0 <= 0 || g1 <= 0)
        fail(kName[op], "left no record");
      if (g1 - std::max(g0, load) >= miss / 2)
        fail(kName[op], "holds the other warp while it waits");
      // The miss of another line may be longer than this one's (the state of the DRAM
      // row): what tells is whether the older load cost the instruction anything.
      if (t1 - t0 < miss / 2)
        fail(kName[op], "does not wait for the older load");
    }
    const int64_t ex = gap(rec.back());
    std::printf("%-12s the other warp held %4ld\n", "exit", (long)ex);
    if (ex <= 0 || ex - load >= miss / 2)
      fail("exit", "holds the other warp while it waits");
  }

  vx_event_release(wr);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_buffer_release(src_buf);
  vx_buffer_release(rec_buf);
  vx_buffer_release(sum_buf);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
