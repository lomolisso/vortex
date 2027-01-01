// issue_rate: instructions per cycle that an issue slice sends to one unit.
//
// Every warp of a slice repeats independent instructions of one unit, so a warp is always ready
// and only the hardware between the instruction buffers and the unit sets the rate. The design
// issues one instruction per cycle and slice. Shared memory moves one row per cycle for the whole
// SM, which the slices that load or store share.
//
// Every warp notes the SM's cycle and instruction counters at the end of its first loop pass after
// the window's first and last cycle. The earliest note at either end is taken: until the later one
// every warp is still running. The count must agree with the passes that the warps did. It includes
// the four instructions in 260 that close a pass, which go to other units. With one slice running,
// the front end that all slices share is no limit.

#include <vortex2.h>
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n",          \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

// Part of the design's rate that a slice must reach.
#define REACH 0.95

namespace {

const char* const unit_names[UNIT_COUNT] = {"alu", "fpu", "load", "store"};

vx_device_h dev = nullptr;
vx_queue_h q = nullptr;
vx_kernel_h kernel = nullptr;
uint32_t T = 0, W = 0;
bool verbose = false;

int32_t expected(uint32_t unit, uint32_t tid, uint32_t k) {
  switch (unit) {
  case UNIT_ALU:  return tid + 5;
  case UNIT_FPU:  return tid * 3 + 5;
  case UNIT_LOAD: return operand(tid, k);
  default:        return tid + 9;
  }
}

// Returns false when a slice misses the design's rate or a result is wrong.
bool run(uint32_t unit, uint32_t slices, uint32_t window) {
  std::vector<int32_t> out((size_t)W * T * BODY_OPS);
  std::vector<rec_t> rec(W);
  uint64_t start = 0;
  vx_buffer_h ob = nullptr, rb = nullptr, sb = nullptr;
  CHECK(vx_buffer_create(dev, out.size() * sizeof(out[0]), VX_MEM_READ_WRITE, &ob));
  CHECK(vx_buffer_create(dev, W * sizeof(rec_t), VX_MEM_READ_WRITE, &rb));
  CHECK(vx_buffer_create(dev, sizeof(start), VX_MEM_READ_WRITE, &sb));

  kernel_arg_t arg = {};
  CHECK(vx_buffer_address(ob, &arg.out_addr));
  CHECK(vx_buffer_address(rb, &arg.rec_addr));
  CHECK(vx_buffer_address(sb, &arg.start_addr));
  arg.unit   = unit;
  arg.slices = slices;
  arg.window = window;

  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = 1;
  li.block_dim[0] = W * T;
  li.lmem_size    = W * BODY_OPS * T * WORD_BYTES;
  vx_event_h ev = nullptr, rd[3] = {};
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
  CHECK(vx_enqueue_read(q, out.data(), ob, 0, out.size() * sizeof(out[0]), 1, &ev, &rd[0]));
  CHECK(vx_enqueue_read(q, rec.data(), rb, 0, W * sizeof(rec_t), 1, &ev, &rd[1]));
  CHECK(vx_enqueue_read(q, &start, sb, 0, sizeof(start), 1, &ev, &rd[2]));
  for (vx_event_h e : rd) {
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  vx_event_release(ev);
  vx_buffer_release(ob);
  vx_buffer_release(rb);
  vx_buffer_release(sb);

  const uint32_t width = rec[0].issue_width;
  if (slices == 0 || slices > width) {
    std::printf("*** the SM has %u issue slices\n", width);
    return false;
  }
  double allowed = 1.0;
  if (unit == UNIT_LOAD || unit == UNIT_STORE)
    allowed = std::min(1.0, double(rec[0].datapath_bytes) / (T * WORD_BYTES) / slices);

  uint32_t bad = 0;
  uint64_t fewest = 0, most = 0;
  mark_t from = {UINT64_MAX, 0, 0}, to = from;
  for (uint32_t w = 0; w < W; ++w) {
    if (rec[w].wid % width >= slices)
      continue;
    for (uint32_t i = w * T * BODY_OPS; i < (w + 1) * T * BODY_OPS; ++i) {
      const int32_t want = expected(unit, i / BODY_OPS, i % BODY_OPS);
      if (out[i] != want && bad++ < 4)
        std::printf("*** %s thread %u op %u: %d, expected %d\n", unit_names[unit], i / BODY_OPS, i % BODY_OPS, out[i], want);
    }
    const mark_t* m = rec[w].mark;
    if (m[0].cycle < from.cycle)
      from = m[0];
    if (m[1].cycle < to.cycle)
      to = m[1];
    // The first and the last pass between the two notes may lie partly outside.
    const uint64_t passes = m[1].passes - m[0].passes;
    fewest += (passes - 1) * PASS_INSTRS;
    most   += (passes + 1) * PASS_INSTRS;
    if (verbose)
      std::printf("  warp %2u slice %u: %lu passes, notes at %ld and %ld\n", (uint32_t)rec[w].wid, (uint32_t)rec[w].wid % width,
                  (unsigned long)passes, (long)(m[0].cycle - start), (long)(m[1].cycle - start));
  }
  const uint64_t instrs = to.instrs - from.instrs;
  if (instrs < fewest || instrs > most) {
    std::printf("*** %s: the SM counted %lu instructions, its warps did between %lu and %lu\n", unit_names[unit],
                (unsigned long)instrs, (unsigned long)fewest, (unsigned long)most);
    ++bad;
  }
  const double rate = double(instrs) / double(to.cycle - from.cycle) / slices;
  const bool ok = !bad && rate >= REACH * allowed;
  std::printf("RATE: %-5s slices=%u warps=%u per_slice=%.3f allowed=%.3f reach=%.0f %% %s\n", unit_names[unit],
              slices, W / width, rate, allowed, 100 * rate / allowed, ok ? "ok" : "FAIL");
  return ok;
}

} // namespace

int main(int argc, char** argv) {
  uint32_t only = UNIT_COUNT, slices = 1, window = 16384;
  int c;
  while ((c = getopt(argc, argv, "u:s:n:vh")) != -1) {
    switch (c) {
    case 'u': only = (uint32_t)std::atoi(optarg); break;
    case 's': slices = (uint32_t)std::atoi(optarg); break;
    case 'n': window = (uint32_t)std::atoi(optarg); break;
    case 'v': verbose = true; break;
    default:
      std::printf("usage: %s [-u unit 0..%d] [-s issue slices that run] [-n cycles of the window] [-v]\n", argv[0], UNIT_COUNT - 1);
      return (c == 'h') ? 0 : 1;
    }
  }

  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t v = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &v));
  T = (uint32_t)v;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &v));
  W = (uint32_t)v;
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "issue_rate", &kernel));

  uint32_t errors = 0;
  for (uint32_t unit = 0; unit < UNIT_COUNT; ++unit)
    if (only == UNIT_COUNT || unit == only)
      errors += !run(unit, slices, window);

  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
