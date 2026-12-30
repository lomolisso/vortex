// gups: HPCC RandomAccess (giga-updates per second) with 64-bit atomics.
//
//   -t <log2>   table size, log2 of 64-bit words (default 23: 64 MB)
//   -b <blocks> blocks of 1024 threads (default 64)
//   -u <n>      updates per thread (default 64)
//   -h          this help
//
// The table starts as T[i] = i. The host applies the same update stream to its
// own table, computed as one sequence, and every word must match. A guard tail
// after the table must stay unchanged, and the host refuses a run in which the
// updates would leave the table as it was.

#include <vortex2.h>
#include <vx_cuda_runtime.h>
#include <VX_types.h>
#include "common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

namespace vc = vx::cuda;

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "Error %s:%d: '%s' returned %s\n",         \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

static vx_device_h dev = nullptr;
static vx_queue_h q = nullptr;

struct Buf {
  vx_buffer_h h = nullptr;
  uint64_t addr = 0;
  explicit Buf(const std::vector<uint64_t>& v) {
    CHECK(vx_buffer_create(dev, v.size() * 8, VX_MEM_READ_WRITE, &h));
    CHECK(vx_buffer_address(h, &addr));
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_write(q, h, 0, v.data(), v.size() * 8, 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  void read(std::vector<uint64_t>& v) const {
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_read(q, v.data(), h, 0, v.size() * 8, 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  ~Buf() { vx_buffer_release(h); }
};

static uint64_t step(uint64_t a) { return (a << 1) ^ ((int64_t)a < 0 ? GUPS_POLY : 0); }

int main(int argc, char** argv) {
  int log_table = 23, blocks = 64, updates = 64, c;
  while ((c = getopt(argc, argv, "t:b:u:h")) != -1) {
    switch (c) {
    case 't': log_table = std::atoi(optarg); break;
    case 'b': blocks = std::atoi(optarg); break;
    case 'u': updates = std::atoi(optarg); break;
    default:
      std::printf("Usage: [-t log2 table words] [-b blocks] [-u updates per thread] [-h]\n");
      return c == 'h' ? 0 : 1;
    }
  }
  if (log_table < 4 || log_table > 30 || blocks < 1 || updates < 1) {
    std::printf("Error: bad option\nFAILED!\n");
    return 1;
  }
  const size_t words = (size_t)1 << log_table, threads = (size_t)blocks * kBlockThreads;

  CHECK(vx_device_open(0, &dev));
  uint64_t cores = 0, nw = 0, nt = 0, isa = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa));
  std::printf("gups: table 2^%d words (%zu MB), %d blocks x %u threads x %d updates = %zu; "
              "%llu cores, %llu warps x %llu threads\n",
              log_table, words >> 17, blocks, kBlockThreads, updates, threads * updates,
              (unsigned long long)cores, (unsigned long long)nw, (unsigned long long)nt);
  if (!(isa & VX_ISA_STD_A) || nw * nt < kBlockThreads) {
    std::printf("Error: the device needs the A extension and %u threads per core\nFAILED!\n", kBlockThreads);
    return 1;
  }

  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  vx_kernel_h k = nullptr;
  CHECK(vx_module_get_kernel(mod, "gups_update", &k));

  constexpr size_t kGuard = 32;
  constexpr uint64_t kGuardWord = 0x9e3779b97f4a7c15ull;
  std::vector<uint64_t> table(words + kGuard, kGuardWord), starts(threads);
  for (size_t i = 0; i < words; ++i)
    table[i] = i;
  std::vector<uint64_t> ref = table;
  Buf d_table(table);
  uint64_t a = 1;
  for (size_t t = 0; t < threads; ++t) {
    starts[t] = a;
    for (int i = 0; i < updates; ++i) {
      a = step(a);
      ref[a & (words - 1)] ^= a;
    }
  }
  Buf d_starts(starts);
  size_t changed = 0;
  for (size_t i = 0; i < words; ++i)
    changed += ref[i] != i;

  kernel_arg_t arg = {d_table.addr, d_starts.addr, words - 1, (uint32_t)updates};
  vc::launch_config_t cfg;
  cfg.grid = vc::dim3((uint32_t)blocks, 1, 1);
  cfg.block = vc::dim3(kBlockThreads, 1, 1);
  vx_event_h ev = nullptr;
  CHECK(vc::launch_kernel_ex(q, k, cfg, arg, &ev));
  CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);

  d_table.read(table);
  size_t bad = 0;
  for (size_t i = 0; i < table.size(); ++i) {
    if (table[i] != ref[i] && bad++ < 5)
      std::printf("Error: word %zu is 0x%llx, expected 0x%llx\n", i, (unsigned long long)table[i],
                  (unsigned long long)ref[i]);
  }
  std::printf("%zu words differ from the reference; the updates change %zu words\n", bad, changed);

  vx_kernel_release(k);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  if (bad || changed == 0) {
    std::printf("FAILED!\n");
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
