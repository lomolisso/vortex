// fpu_rate: cycles between the starts of two warp-wide floating-point operations of
// one issue slice, and the cycles from one operation to the next that depends on it.
//
// For the first, every warp issues independent operations for a fixed number of
// cycles and writes down when each loop pass ended. One window counts for all warps,
// from the last start to the first end: a slice's rate is the operations of all its
// warps in that window over its cycles ("overlap": the window over the longest warp).
// A window per warp, from its start to its own last operation, reads too fast,
// because it closes on an operation of that warp. The second is the difference of two
// launches whose loops differ only in their length. An untimed pass before the
// timed loop warms the caches. Every thread's last results are compared bit for bit
// with the host's arithmetic.

#include <vortex2.h>
#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

const char* const op_names[OP_COUNT] = {"fdiv.s", "fsqrt.s", "fdiv.d", "fsqrt.d", "fmadd.s"};

vx_device_h dev = nullptr;
vx_queue_h q = nullptr;
vx_kernel_h kernel = nullptr;
uint32_t T = 0;
uint32_t errors = 0;
uint32_t issue_width = 1;
bool verbose = false;

bool is_double(uint32_t op) { return op == OP_FDIV_D || op == OP_FSQRT_D; }

uint64_t box(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return 0xffffffff00000000ull | b;
}

uint64_t reference(uint32_t op, uint64_t a, uint64_t b) {
  if (is_double(op)) {
    double x, y;
    std::memcpy(&x, &a, 8);
    std::memcpy(&y, &b, 8);
    const double r = (op == OP_FDIV_D) ? x / y : std::sqrt(x);
    uint64_t u;
    std::memcpy(&u, &r, 8);
    return u;
  }
  float x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  return box(op == OP_FDIV_S ? x / y : op == OP_FSQRT_S ? std::sqrt(x) : std::fmaf(x, y, y));
}

struct times_t {
  double span;    // cycles from the first warp's start to the last warp's end
  double period;  // cycles between two operations of the slowest slice
  double overlap; // the common window over the longest warp
  double own;     // the period from a window per warp, printed for comparison
};

// Operations of a warp up to cycle t; inside a pass they are spread evenly.
double operations(uint64_t start, const uint64_t* pass, uint64_t passes, uint64_t t) {
  uint64_t before = start;
  for (uint64_t k = 0; k < passes; ++k) {
    if (t < pass[k])
      return LOOP_REPS * RATE_OPS * (k + double(t - before) / double(pass[k] - before));
    before = pass[k];
  }
  return LOOP_REPS * RATE_OPS * double(passes);
}

times_t run(uint32_t op, uint32_t warps, uint32_t length, bool chain) {
  const uint32_t threads = warps * T;
  std::vector<uint64_t> in((size_t)threads * 2 * RATE_OPS), out((size_t)threads * RATE_OPS), rec((size_t)warps * REC_WORDS);
  // A pass takes at least one cycle per operation.
  const uint32_t max_passes = length / (LOOP_REPS * RATE_OPS) + 2;
  const size_t word = VX_CFG_XLEN / 8;
  std::vector<uint8_t> raw((size_t)warps * max_passes * word);
  std::mt19937_64 rng(op * 31 + warps);
  std::uniform_real_distribution<double> num(1.0 / 1024, 1024.0), den(0.75, 1.5);
  for (size_t i = 0; i < in.size(); ++i) {
    const double v = ((i / RATE_OPS) & 1) ? den(rng) : num(rng);
    if (is_double(op))
      std::memcpy(&in[i], &v, 8);
    else
      in[i] = box((float)v);
  }

  vx_buffer_h ib = nullptr, ob = nullptr, rb = nullptr, pb = nullptr;
  CHECK(vx_buffer_create(dev, in.size() * 8, VX_MEM_READ, &ib));
  CHECK(vx_buffer_create(dev, out.size() * 8, VX_MEM_READ_WRITE, &ob));
  CHECK(vx_buffer_create(dev, rec.size() * 8, VX_MEM_READ_WRITE, &rb));
  CHECK(vx_buffer_create(dev, raw.size(), VX_MEM_READ_WRITE, &pb));
  CHECK(vx_enqueue_write(q, ib, 0, in.data(), in.size() * 8, 0, nullptr, nullptr));

  kernel_arg_t arg = {};
  CHECK(vx_buffer_address(ib, &arg.in_addr));
  CHECK(vx_buffer_address(ob, &arg.out_addr));
  CHECK(vx_buffer_address(rb, &arg.rec_addr));
  CHECK(vx_buffer_address(pb, &arg.pass_addr));
  arg.max_passes = max_passes;
  arg.op     = op;
  arg.length = length;
  arg.chain  = chain;

  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = 1;
  li.block_dim[0] = threads;
  vx_event_h ev = nullptr, rd[3] = {};
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
  CHECK(vx_enqueue_read(q, out.data(), ob, 0, out.size() * 8, 1, &ev, &rd[0]));
  CHECK(vx_enqueue_read(q, rec.data(), rb, 0, rec.size() * 8, 1, &ev, &rd[1]));
  CHECK(vx_enqueue_read(q, raw.data(), pb, 0, raw.size(), 1, &ev, &rd[2]));
  for (vx_event_h e : rd) {
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  vx_event_release(ev);
  vx_buffer_release(ib);
  vx_buffer_release(ob);
  vx_buffer_release(rb);
  vx_buffer_release(pb);

  uint32_t bad = 0;
  for (uint32_t t = 0; t < threads; ++t) {
    const uint64_t* a = &in[(size_t)t * 2 * RATE_OPS];
    for (uint32_t k = 0; k < RATE_OPS; ++k) {
      uint64_t want = a[k];
      if (!chain) {
        want = reference(op, a[k], a[RATE_OPS + k]);
      } else if (k == 0) {
        for (uint32_t i = 0; i < (WARM_PASSES + length) * CHAIN_OPS; ++i)
          want = reference(op, want, a[RATE_OPS]);
      }
      const uint64_t got = out[(size_t)t * RATE_OPS + k];
      if (got != want && bad++ < 4)
        std::printf("*** %s thread %u op %u: 0x%016llx, expected 0x%016llx\n", op_names[op], t, k,
                    (unsigned long long)got, (unsigned long long)want);
    }
  }
  errors += bad;

  std::vector<uint64_t> pass((size_t)warps * max_passes, 0), end(warps);
  uint64_t lo = ~0ull, hi = 0, last_start = 0, first_end = ~0ull, longest = 1;
  for (uint32_t w = 0; w < warps; ++w) {
    uint64_t* r = &rec[w * REC_WORDS];
    end[w] = r[1];
    if (!chain) {
      for (uint32_t k = 0; k < r[2]; ++k)
        std::memcpy(&pass[(size_t)w * max_passes + k], &raw[((size_t)w * max_passes + k) * word], word);
      // Without the pass that crosses the window's end: warps that left the loop
      // before it miss in the instruction cache and hold this one's fetch up.
      r[2] -= 1;
      end[w] = r[2] ? pass[(size_t)w * max_passes + r[2] - 1] : r[0];
    }
    lo = std::min(lo, r[0]);
    hi = std::max(hi, end[w]);
    last_start = std::max(last_start, r[0]);
    first_end  = std::min(first_end, end[w]);
    longest    = std::max(longest, end[w] - r[0]);
  }
  issue_width = (uint32_t)rec[3];
  const double cycles = (first_end > last_start) ? double(first_end - last_start) : 0.0;
  std::vector<double> rate(issue_width, 0.0), own(issue_width, 0.0);
  for (uint32_t w = 0; w < warps && !chain; ++w) {
    const uint64_t* r = &rec[w * REC_WORDS];
    const uint64_t* p = &pass[(size_t)w * max_passes];
    if (cycles != 0)
      rate[r[4] % issue_width] += (operations(r[0], p, r[2], first_end) - operations(r[0], p, r[2], last_start)) / cycles;
    if (end[w] > r[0])
      own[r[4] % issue_width] += double(r[2] * LOOP_REPS * RATE_OPS) / double(end[w] - r[0]);
  }
  const auto slowest = [&](const std::vector<double>& v) { return *std::min_element(v.begin(), v.begin() + std::min(issue_width, warps)); };
  if (verbose) {
    std::printf("%s length=%u chain=%d span=%llu\n", op_names[op], length, chain, (unsigned long long)(hi - lo));
    for (uint32_t w = 0; w < warps; ++w)
      std::printf("  warp %2u: %llu .. %llu, %llu passes\n", w, (unsigned long long)(rec[w * REC_WORDS] - lo),
                  (unsigned long long)(end[w] - lo), (unsigned long long)rec[w * REC_WORDS + 2]);
  }
  return {double(hi - lo), 1.0 / slowest(rate), cycles / double(longest), 1.0 / slowest(own)};
}

} // namespace

int main(int argc, char** argv) {
  uint32_t op_only = OP_COUNT, warps = 0, window = 16384;
  double expect = 0;
  int c;
  while ((c = getopt(argc, argv, "o:w:n:p:vh")) != -1) {
    switch (c) {
    case 'o': op_only = (uint32_t)std::atoi(optarg); break;
    case 'w': warps = (uint32_t)std::atoi(optarg); break;
    case 'n': window = (uint32_t)std::atoi(optarg); break;
    case 'p': expect = std::atof(optarg); break;
    case 'v': verbose = true; break;
    default:
      std::printf("usage: %s [-o op 0..%d] [-w warps] [-n cycles of the rate loop] [-p cycles between two starts, checked] [-v]\n",
                  argv[0], OP_COUNT - 1);
      return (c == 'h') ? 0 : 1;
    }
  }

  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t nt = 0, nw = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  T = (uint32_t)nt;
  if (warps == 0 || warps > nw)
    warps = (uint32_t)nw;
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "fpu_rate", &kernel));

  for (uint32_t op = 0; op < OP_COUNT; ++op) {
    if (op_only < OP_COUNT ? op != op_only : (is_double(op) && VX_CFG_XLEN != 64))
      continue;
    const times_t rate  = run(op, warps, window, false);
    const double period = rate.period;
    const double step   = (run(op, 1, 4, true).span - run(op, 1, 2, true).span) / (2 * CHAIN_OPS);
    if (rate.overlap == 0)
      std::printf("%s: the first warp ended before the last one started, no common window\n", op_names[op]);
    std::printf("RATE: %-8s warps=%u per_slice=%u start_to_start=%.3f overlap=%.2f own_windows=%.3f dependent_step=%.3f results_per_sm_cycle=%.2f\n",
                op_names[op], warps, warps / issue_width, period, rate.overlap, rate.own, step, T * issue_width / period);
    if (expect != 0 && op != OP_FMADD_S && (std::fabs(period - expect) > 0.02 * expect || rate.overlap < 0.75)) {
      std::printf("*** %s starts every %.3f cycles (overlap %.2f), expected %.3f\n", op_names[op], period, rate.overlap, expect);
      ++errors;
    }
  }

  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
