// Launches in one process, each leaving the write-back last-level cache dirty in every way.
//
// `fill` is as large as that cache and starts at a multiple of it, and a launch ends with stores to all
// of its lines: as many to every set as the set has ways. The host then reads memory behind the cache.
// Between launches the host changes `in`: a launch that finds an old copy in a cache computes old values.
// The launches of one kind do the same work, but caches, arbiters and DRAM banks keep their history from one
// to the next, so cycles differ. A launch that finds half of a resource still taken by an earlier one runs
// at half the rate where that resource limits it: no launch may take twice as long as another.
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>
#include <vortex2.h>
#include <VX_config.h>
#include "common.h"

#define RT_CHECK(_expr)                                       \
  do {                                                        \
    int _ret = _expr;                                         \
    if (0 == _ret)                                            \
      break;                                                  \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);  \
    exit(-1);                                                 \
  } while (false)

#if VX_CFG_L3_ENABLED
static const uint32_t LLC_SIZE = VX_CFG_L3_SIZE;
#else
static const uint32_t LLC_SIZE = VX_CFG_L2_SIZE;
#endif
static const uint32_t WORDS = LLC_SIZE / 4;
static const uint32_t REPEATS = 5;

static vx_device_h device = nullptr;
static vx_queue_h queue = nullptr;
static vx_kernel_h kernel = nullptr;
static uint64_t warps, threads;

struct Buffer {
  vx_buffer_h handle = nullptr;
  uint64_t offset = 0, addr = 0;

  explicit Buffer(uint64_t bytes) {
    RT_CHECK(vx_buffer_create(device, bytes + LLC_SIZE, VX_MEM_READ_WRITE, &handle));
    uint64_t base;
    RT_CHECK(vx_buffer_address(handle, &base));
    addr = (base + LLC_SIZE - 1) / LLC_SIZE * LLC_SIZE;
    offset = addr - base;
  }

  void write(const std::vector<uint32_t>& v) {
    vx_event_h ev = nullptr;
    RT_CHECK(vx_enqueue_write(queue, handle, offset, v.data(), v.size() * 4, 0, nullptr, &ev));
    RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
  }

  template <typename T> std::vector<T> read(uint64_t count) {
    std::vector<T> v(count);
    vx_event_h ev = nullptr;
    RT_CHECK(vx_enqueue_read(queue, v.data(), handle, offset, count * sizeof(T), 0, nullptr, &ev));
    RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
    return v;
  }
};

static vx_event_h launch(const kernel_arg_t& arg) {
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = li.grid_dim[1] = li.grid_dim[2] = 1;
  li.block_dim[0] = warps * threads;
  li.block_dim[1] = li.block_dim[2] = 1;
  vx_event_h ev = nullptr;
  RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &ev));
  return ev;
}

static void wait(vx_event_h ev) {
  RT_CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);
}

int main() {
  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  RT_CHECK(vx_queue_create(device, &qi, &queue));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &threads));
  vx_module_h module_ = nullptr;
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  uint32_t errors = 0;
  {
    Buffer in(LLC_SIZE), mid(LLC_SIZE), out(LLC_SIZE), fill(LLC_SIZE), stamps(4096);
    kernel_arg_t arg = {};
    arg.fill = fill.addr;
    arg.stamps = stamps.addr;
    arg.words = WORDS;
    printf("last-level cache %u bytes, last stores from 0x%llx\n", LLC_SIZE, (unsigned long long)fill.addr);

    // One word per 32-byte sector: the other bytes stay the host's.
    for (uint32_t step : {1u, 8u}) {
      uint64_t least = ~0ull, most = 0;
      for (uint32_t k = 0; k < REPEATS; ++k) {
        std::vector<uint32_t> a(WORDS), before(WORDS);
        for (uint32_t i = 0; i < WORDS; ++i) {
          a[i] = i * 2654435761u + k * 40503u + step;
          before[i] = ~(i * 7919u + k * 104729u + step);
        }
        in.write(a);
        out.write(before);
        fill.write(before);
        arg.in = in.addr;
        arg.out = out.addr;
        arg.step = step;
        arg.seed = 1000 * step + k;
        wait(launch(arg));

        auto got = out.read<uint32_t>(WORDS), last = fill.read<uint32_t>(WORDS);
        uint32_t bad = 0;
        for (uint32_t i = 0; i < WORDS; ++i) {
          bad += got[i] != ((i % step) ? before[i] : a[i] + arg.seed + i);
          bad += last[i] != ((i % step) ? before[i] : arg.seed ^ ~i);
        }
        auto t = stamps.read<uint64_t>(warps * 3);
        uint64_t begin = ~0ull, end = 0;
        for (uint32_t w = 0; w < warps; ++w) {
          begin = std::min(begin, t[3 * w]);
          end = std::max(end, t[3 * w + 1]);
        }
        uint64_t cycles = end - begin;
        printf("one word in %u, launch %u: %llu cycles (from %llu, SM %u), %u of %u words wrong\n", step, k,
               (unsigned long long)cycles, (unsigned long long)begin, (uint32_t)t[2], bad, 2 * WORDS);
        errors += bad;
        least = std::min(least, cycles);
        most = std::max(most, cycles);
      }
      if (most >= 2 * least) {
        printf("error: the same launch takes %llu to %llu cycles\n", (unsigned long long)least, (unsigned long long)most);
        ++errors;
      }
    }

    // Two launches queued together: the second reads what the first wrote, through the caches.
    std::vector<uint32_t> a(WORDS);
    for (uint32_t i = 0; i < WORDS; ++i)
      a[i] = i ^ 0x5a5a0000u;
    in.write(a);
    arg.step = 1;
    arg.seed = 7;
    arg.in = in.addr;
    arg.out = mid.addr;
    vx_event_h first = launch(arg);
    arg.in = mid.addr;
    arg.out = out.addr;
    vx_event_h second = launch(arg);
    wait(first);
    wait(second);
    auto m = mid.read<uint32_t>(WORDS), o = out.read<uint32_t>(WORDS);
    uint32_t bad = 0;
    for (uint32_t i = 0; i < WORDS; ++i)
      bad += (m[i] != a[i] + 7 + i) + (o[i] != a[i] + 2 * (7 + i));
    printf("two launches in a row: %u words wrong\n", bad);
    errors += bad;
    for (auto* b : {&in, &mid, &out, &fill, &stamps})
      vx_buffer_release(b->handle);
  }

  vx_kernel_release(kernel);
  vx_module_release(module_);
  vx_queue_release(queue);
  vx_device_release(device);
  std::cout << (errors ? "FAILED!" : "PASSED!") << std::endl;
  return errors != 0;
}
