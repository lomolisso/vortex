// sm_incdec: PTX atom.inc / atom.dec on shared memory beside mbarrier arrivals
// in the same row of the SM array. Expected values come from the PTX definition
// alone, not from a model:
//   inc: old >= limit ? 0 : old + 1             -> after n incs from 0, n mod (limit + 1)
//   dec: old == 0 || old > limit ? limit : old - 1
//                                               -> after n decs from 0, -n mod (limit + 1)
// and n updates return every value of the cycle n / (limit + 1) times, the first
// n mod (limit + 1) values of it once more. An mbarrier one arrival short of its
// count keeps its phase; the last arrival flips it and reloads the count.

#include <vortex2.h>
#include <VX_types.h>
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

static vx_buffer_h make_buffer(vx_device_h dev, vx_queue_h q, const void* data, uint64_t bytes, uint64_t* addr) {
  vx_buffer_h b = nullptr;
  CHECK(vx_buffer_create(dev, bytes, VX_MEM_READ_WRITE, &b));
  CHECK(vx_buffer_address(b, addr));
  CHECK(vx_enqueue_write(q, b, 0, data, bytes, 0, nullptr, nullptr));
  return b;
}

static int errors = 0;

static void expect(const char* what, uint64_t got, uint64_t want) {
  if (got != want) {
    if (++errors <= 20)
      std::printf("*** %s: got 0x%llx, expected 0x%llx\n", what, (unsigned long long)got, (unsigned long long)want);
  }
}

int main() {
  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));

  uint64_t nt = 0, nw = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  const uint32_t warps = 3 * (uint32_t)(nw / 3);
  if (warps == 0) {
    std::printf("Error: needs 3 warps\nFAILED!\n");
    return 1;
  }
  const uint32_t threads = warps * (uint32_t)nt;

  arg_t arg = {};
  arg.rounds    = 6;
  arg.inc_limit = 4;
  arg.dec_limit = 6;
  // each thread updates each counter, and arrives, rounds / 3 times
  const uint32_t n = threads * (arg.rounds / 3);
  arg.arrives = n / 2;

  std::vector<uint32_t> inc(arg.inc_limit + 2, 0), dec(arg.dec_limit + 2, 0);
  std::vector<uint32_t> own(threads, ~0u), bad(threads, ~0u);
  std::vector<uint64_t> row(8, ~uint64_t(0));
  vx_buffer_h buf[5] = {
    make_buffer(dev, q, inc.data(), inc.size() * 4, &arg.inc_addr),
    make_buffer(dev, q, dec.data(), dec.size() * 4, &arg.dec_addr),
    make_buffer(dev, q, own.data(), own.size() * 4, &arg.own_addr),
    make_buffer(dev, q, bad.data(), bad.size() * 4, &arg.bad_addr),
    make_buffer(dev, q, row.data(), row.size() * 8, &arg.row_addr)};

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "mix_k", &kernel));

  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = li.grid_dim[1] = li.grid_dim[2] = 1;
  li.block_dim[0] = threads;
  li.block_dim[1] = li.block_dim[2] = 1;
  li.lmem_size    = W_OWN * 8 + threads * 4;

  vx_event_h launch_ev = nullptr;
  std::vector<vx_event_h> evs(5, nullptr);
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
  CHECK(vx_enqueue_read(q, inc.data(), buf[0], 0, inc.size() * 4, 1, &launch_ev, &evs[0]));
  CHECK(vx_enqueue_read(q, dec.data(), buf[1], 0, dec.size() * 4, 1, &launch_ev, &evs[1]));
  CHECK(vx_enqueue_read(q, own.data(), buf[2], 0, own.size() * 4, 1, &launch_ev, &evs[2]));
  CHECK(vx_enqueue_read(q, bad.data(), buf[3], 0, bad.size() * 4, 1, &launch_ev, &evs[3]));
  CHECK(vx_enqueue_read(q, row.data(), buf[4], 0, row.size() * 8, 1, &launch_ev, &evs[4]));
  for (auto e : evs) {
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  vx_event_release(launch_ev);

  // The shared counters: how often each old value was returned.
  const uint32_t ci = arg.inc_limit + 1, cd = arg.dec_limit + 1;
  char what[64];
  for (uint32_t v = 0; v <= ci; ++v) {
    std::snprintf(what, sizeof(what), "inc returned %u", v);
    expect(what, inc[v], v == ci ? 0 : n / ci + (v < n % ci));
  }
  for (uint32_t v = 0; v <= cd; ++v) {
    // the dec cycle from 0 is 0, limit, limit - 1, ..., 1
    std::snprintf(what, sizeof(what), "dec returned %u", v);
    expect(what, dec[v], v == cd ? 0 : n / cd + ((cd - v) % cd < n % cd));
  }
  const uint64_t counters = (uint64_t)((cd - n % cd) % cd) << 32 | (n % ci);
  const uint64_t e = arg.arrives + 1;
  expect("mbarrier A one arrival short", row[0], 1 | e << 20);
  expect("inc/dec doubleword", row[1], counters);
  expect("mbarrier B one arrival short", row[2], 1 | e << 20);
  expect("phases before the last arrivals", row[3], 0);
  expect("phases after the last arrivals", row[4], 3);
  expect("mbarrier A complete", row[5], e | e << 20 | uint64_t(1) << 63);
  expect("inc/dec doubleword at the end", row[6], counters);
  expect("mbarrier B complete", row[7], e | e << 20 | uint64_t(1) << 63);

  // Each thread's own word: 6 updates of a cycle of 2 to 5 values.
  for (uint32_t t = 0; t < threads; ++t) {
    const uint32_t c = 2 + (t & 3), m = arg.rounds % c;
    std::snprintf(what, sizeof(what), "own word of thread %u", t);
    expect(what, own[t], (t & 1) ? m : (c - m) % c);
    expect("own word's returned values wrong", bad[t], 0);
  }
  std::printf("sm_incdec: %u warps, %u updates of each counter, %u arrivals per mbarrier, %d errors\n",
              warps, n, arg.arrives + 1, errors);

  vx_kernel_release(kernel);
  vx_module_release(mod);
  for (auto b : buf)
    vx_buffer_release(b);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
