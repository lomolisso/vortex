// fft_transpose: one complex-to-complex forward FFT of N = N1 * N2 points, too
// long for shared memory, as two passes over a global N1 x N2 matrix.
//
//   -r <N1>  rows: 64, 512 or 1024 (default 1024)
//   -c <N2>  columns: 64, 512 or 1024 (default 1024)
//   -s <S>   seed (default 1)
//   -h       this help
//
// Input: uniform in [-1, 1]. The reference is an fp64 radix-2 FFT of the same
// input. Checks, with u = 2^-24 and L = log2(N):
//   ||X - ref||_2 <= 6 u L ||ref||_2 (the textbook bound for radix 2, Higham,
//   Accuracy and Stability, th. 24.2, with twiddles rounded to fp32), and
//   |X[k] - ref[k]| <= 6 u L rms(ref) sqrt(2 ln N) for every k, the largest of N
//   normal errors of that norm.
// The output starts as NaN and a guard tail must survive.

#include <vortex2.h>
#include <vx_cuda_runtime.h>
#include <VX_types.h>
#include "common.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unistd.h>
#include <vector>

namespace vc = vx::cuda;
using cf = std::complex<float>;
using cd = std::complex<double>;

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
  explicit Buf(const std::vector<cf>& v) {
    CHECK(vx_buffer_create(dev, v.size() * 8, VX_MEM_READ_WRITE, &h));
    CHECK(vx_buffer_address(h, &addr));
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_write(q, h, 0, v.data(), v.size() * 8, 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  void read(std::vector<cf>& v) const {
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_read(q, v.data(), h, 0, v.size() * 8, 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  ~Buf() { vx_buffer_release(h); }
};

static void fft(std::vector<cd>& x) { // in place, forward
  const size_t n = x.size();
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1)
      j ^= bit;
    j ^= bit;
    if (i < j)
      std::swap(x[i], x[j]);
  }
  for (size_t len = 2; len <= n; len <<= 1) {
    std::vector<cd> w(len / 2);
    for (size_t i = 0; i < len / 2; ++i)
      w[i] = std::polar(1.0, -2.0 * M_PI * (double)i / (double)len);
    for (size_t i = 0; i < n; i += len) {
      for (size_t j = 0; j < len / 2; ++j) {
        const cd a = x[i + j], b = x[i + j + len / 2] * w[j];
        x[i + j] = a + b;
        x[i + j + len / 2] = a - b;
      }
    }
  }
}

int main(int argc, char** argv) {
  int n1 = 1024, n2 = 1024, seed = 1, c;
  while ((c = getopt(argc, argv, "r:c:s:h")) != -1) {
    switch (c) {
    case 'r': n1 = std::atoi(optarg); break;
    case 'c': n2 = std::atoi(optarg); break;
    case 's': seed = std::atoi(optarg); break;
    default:
      std::printf("Usage: [-r rows] [-c columns] [-s seed] [-h]\n");
      return c == 'h' ? 0 : 1;
    }
  }
  auto length_ok = [](int n) { return n == 64 || n == 512 || n == 1024; };
  if (!length_ok(n1) || !length_ok(n2)) {
    std::printf("Error: rows and columns are 64, 512 or 1024\nFAILED!\n");
    return 1;
  }
  const size_t n = (size_t)n1 * n2;

  CHECK(vx_device_open(0, &dev));
  uint64_t cores = 0, nw = 0, nt = 0, lmem = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem));
  const uint32_t longest = std::max(n1, n2), smem = longest * kColumns * sizeof(cf);
  std::printf("fft_transpose: %d x %d points, 3 arrays of %.1f MB; %llu cores, %llu warps x %llu threads\n", n1, n2,
              n * 8.0 / (1 << 20), (unsigned long long)cores, (unsigned long long)nw, (unsigned long long)nt);
  if (nw * nt < longest || lmem < smem) {
    std::printf("Error: the device needs %u threads and %u bytes of local memory per core\nFAILED!\n", longest, smem);
    return 1;
  }

  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));

  std::mt19937 rng((uint32_t)seed);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
  constexpr size_t kGuard = 32;
  const cf guard_word(1234.5f, -4321.25f);
  std::vector<cf> in(n), out(n + kGuard, cf(NAN, NAN)), w1024(1024), w_n(1024);
  for (auto& x : in) {
    const float re = uni(rng);
    x = cf(re, uni(rng));
  }
  std::fill(out.begin() + n, out.end(), guard_word);
  for (int i = 0; i < 1024; ++i) {
    w1024[i] = cf(std::polar(1.0, -2.0 * M_PI * i / 1024));
    w_n[i] = cf(std::polar(1.0, -2.0 * M_PI * i / (double)n));
  }
  Buf d_in(in), d_mid(out), d_out(out), d_w1024(w1024), d_wn(w_n);

  const char* names[2] = {"fft_columns_transpose", "fft_columns"};
  for (int pass = 0; pass < 2; ++pass) {
    vx_kernel_h k = nullptr;
    CHECK(vx_module_get_kernel(mod, names[pass], &k));
    const uint32_t len = pass == 0 ? n1 : n2, columns = pass == 0 ? n2 : n1;
    kernel_arg_t arg = {pass == 0 ? d_in.addr : d_mid.addr, pass == 0 ? d_mid.addr : d_out.addr, d_w1024.addr,
                        d_wn.addr, len, columns, (uint32_t)((1u << 20) / n), 0};
    vc::launch_config_t cfg;
    cfg.grid = vc::dim3(columns / kColumns, 1, 1);
    cfg.block = vc::dim3(len, 1, 1);
    cfg.dyn_smem = len * kColumns * sizeof(cf);
    CHECK(vc::func_set_attribute(dev, k, vc::func_attribute::max_dynamic_shared_memory_size, (int)cfg.dyn_smem));
    vx_event_h ev = nullptr;
    CHECK(vc::launch_kernel_ex(q, k, cfg, arg, &ev));
    CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
    vx_kernel_release(k);
  }
  d_out.read(out);

  std::vector<cd> ref(in.begin(), in.end());
  fft(ref);
  double err2 = 0, ref2 = 0, worst = 0;
  for (size_t i = 0; i < n; ++i) {
    const double e = std::norm(cd(out[i]) - ref[i]);
    err2 += e;
    ref2 += std::norm(ref[i]);
    worst = std::max(worst, std::isfinite(e) ? std::sqrt(e) : INFINITY);
  }
  size_t guard = 0;
  for (size_t i = n; i < out.size(); ++i)
    guard += out[i] != guard_word;
  const double tol = 6.0 * std::ldexp(1.0, -24) * std::log2((double)n), rel = std::sqrt(err2 / ref2);
  const double rel_max = worst / std::sqrt(ref2 / n), tol_max = tol * std::sqrt(2.0 * std::log((double)n));
  const bool ok = rel <= tol && rel_max <= tol_max && guard == 0;
  std::printf("relative error %.3g (allowed %.3g), largest %.3g of the rms (allowed %.3g), %zu guard words changed\n", rel,
              tol, rel_max, tol_max, guard);

  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  std::printf(ok ? "PASSED!\n" : "FAILED!\n");
  return ok ? 0 : 1;
}
