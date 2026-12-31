// warp_fair: no warp of an SM is kept from running by the others.
//
//   spin: every warp but the last loops over adds and a shared-memory flag that the
//         last warp sets after a fixed amount of the same work. The warps wait for
//         an instruction that only the last one can bring, so if the front end
//         prefers them the SM hangs. Each gives up after a number of passes that
//         a fair share of the front end never needs, and that fails the run.
//   rate: all warps run one loop for a fixed time; their speeds agree within 5 %.
//   sfu:  the warps of issue slice 0 loop over counter reads (special-function unit)
//         and the flag; a warp of the last slice makes counter reads of its own and
//         sets it. Needs at least two issue slices, and fewer unit lanes than threads
//         to keep the unit busy.
//   store, csr: every warp but the last loops over loads of the flag, all lanes the
//         same word; the last one makes stores each followed by a fence, or counter
//         reads, and sets the flag. The loads' answers and those of the other
//         instructions leave through one port.
//
// One block fills each SM, and all SMs run at once: they may share an instruction cache.

#include <vortex2.h>
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

namespace {

const char* const mode_names[MODE_COUNT] = {"spin", "rate", "sfu", "store", "csr"};

// Passes the setter makes, and passes a waiting warp may make meanwhile. With equal
// shares both make about the same number; four times that is still no starvation.
constexpr uint32_t kWork  = 16;
constexpr uint32_t kSlack = 4;
constexpr double   kRateSpread = 0.05;

} // namespace

int main(int argc, char** argv) {
  uint32_t mode = MODE_SPIN, limit = kWork * kSlack, window = 32768;
  bool verbose = false;
  int c;
  while ((c = getopt(argc, argv, "m:b:n:vh")) != -1) {
    switch (c) {
    case 'm':
      for (mode = 0; mode < MODE_COUNT && std::strcmp(optarg, mode_names[mode]); ++mode) {}
      if (mode < MODE_COUNT)
        break;
      // fall through
    default:
      std::printf("usage: %s [-m spin|rate|sfu|store|csr] [-b passes before a waiting warp gives up] [-n cycles of the rate loop] [-v]\n", argv[0]);
      return (c == 'h') ? 0 : 1;
    case 'b': limit = (uint32_t)std::atoi(optarg); break;
    case 'n': window = (uint32_t)std::atoi(optarg); break;
    case 'v': verbose = true; break;
    }
  }

  vx_device_h dev = nullptr;
  vx_queue_h q = nullptr;
  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t nc = 0, nw = 0, nt = 0, iw = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &nc));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_ISSUE_WIDTH, &iw));
  if (nw < 2 || (mode == MODE_SFU && iw < 2)) {
    std::printf("*** needs two warps, and two issue slices for sfu\nFAILED!\n");
    return 1;
  }

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "warp_fair", &kernel));

  std::vector<uint64_t> rec(nc * nw * REC_WORDS, ~0ull);
  vx_buffer_h rb = nullptr;
  CHECK(vx_buffer_create(dev, rec.size() * 8, VX_MEM_READ_WRITE, &rb));
  CHECK(vx_enqueue_write(q, rb, 0, rec.data(), rec.size() * 8, 0, nullptr, nullptr));

  const uint32_t setter = (uint32_t)nw - 1;
  kernel_arg_t arg = {};
  CHECK(vx_buffer_address(rb, &arg.rec_addr));
  arg.mode   = mode;
  arg.setter = setter;
  arg.work   = kWork;
  arg.length = (mode == MODE_RATE) ? window : limit;

  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = (uint32_t)nc;
  li.block_dim[0] = (uint32_t)(nw * nt);
  li.lmem_size    = 8;
  vx_event_h ev = nullptr, rd = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
  CHECK(vx_enqueue_read(q, rec.data(), rb, 0, rec.size() * 8, 1, &ev, &rd));
  CHECK(vx_event_wait_value(rd, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(rd);
  vx_event_release(ev);

  uint32_t errors = 0;
  for (uint32_t s = 0; s < nc; ++s) {
    const uint64_t* sm = &rec[s * nw * REC_WORDS];
    uint64_t start = ~0ull, most = 0;
    uint32_t gave_up = 0, waiting = 0;
    double lo = 1e30, hi = 0, sum = 0;
    for (uint32_t w = 0; w < nw; ++w) {
      const uint64_t* r = &sm[w * REC_WORDS];
      if (r[4] != iw || r[5] != w) {
        std::printf("*** SM %u warp %u left no record\n", s, w);
        ++errors;
        continue;
      }
      start = std::min(start, r[0]);
      const double rate = r[1] > r[0] ? double(r[2]) * (RATE_OPS + 3) / double(r[1] - r[0]) : 0.0;
      lo = std::min(lo, rate);
      hi = std::max(hi, rate);
      sum += rate;
      if (w != setter && (mode != MODE_SFU || w % iw == 0)) {
        ++waiting;
        gave_up += (r[3] == 0);
        most = std::max(most, r[2]);
      }
      if (verbose)
        std::printf("  SM %u warp %2u: %llu .. %llu, %llu passes%s\n", s, w, (unsigned long long)r[0],
                    (unsigned long long)r[1], (unsigned long long)r[2], r[3] ? "" : ", gave up");
    }
    if (mode == MODE_RATE) {
      const double spread = hi > 0 ? (hi - lo) / hi : 1.0;
      std::printf("RATE: SM %u, instructions per cycle: slowest warp %.4f, fastest %.4f, spread %.1f %%, all warps %.3f\n",
                  s, lo, hi, 100 * spread, sum);
      if (spread > kRateSpread) {
        std::printf("*** SM %u: the warps' speeds differ by %.1f %%, limit %.0f %%\n", s, 100 * spread, 100 * kRateSpread);
        ++errors;
      }
    } else {
      std::printf("WAIT: SM %u, warp %u set the flag %llu cycles after the start, after %u passes; the %u waiting warps made up to %llu\n",
                  s, setter, (unsigned long long)(sm[setter * REC_WORDS + 1] - start), kWork, waiting, (unsigned long long)most);
      if (gave_up) {
        std::printf("*** SM %u: %u warps gave up waiting after %u passes\n", s, gave_up, limit);
        ++errors;
      }
      if (most < 2) {
        std::printf("*** SM %u: the flag was set before the waiting warps met the setter\n", s);
        ++errors;
      }
    }
  }

  vx_buffer_release(rb);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
