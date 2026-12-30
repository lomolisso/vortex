// tk_bf16_gemm: ThunderKittens' dense product C[M][N] = A[M][K] . B[K][N],
// all bf16 and row-major, on the shape of its H100 kernel (block tile
// 128 x 256, k step 64, 4 input stages, persistent grid).
//
//   -m <M>  multiple of 128 (default 2048)
//   -n <N>  multiple of 256 (default 2048)
//   -k <K>  multiple of 64 (default 2048)
//   -g <B>  blocks of the persistent grid (default one per core)
//   -s <S>  seed (default 1)
//   -h      this help
//
// Inputs are uniform in [-1, 1], as in the original. Every element of C is
// compared with the fp64 product of the same bf16 inputs:
//   |C - ref| <= ulp_bf16(ref) + K * 2^-25 * sum_k |a b|,
// one bf16 rounding, plus K/8 fp32 accumulations each allowed 4 roundings of
// 2^-24 of a partial sum (which never exceeds the sum of magnitudes). The
// output starts as NaN and a guard tail must survive. The host also requires
// that the same check rejects a reference that lacks the last k step.

#include <vortex2.h>
#include <vx_cuda_runtime.h>
#include <VX_types.h>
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
  explicit Buf(const std::vector<uint16_t>& v) {
    CHECK(vx_buffer_create(dev, v.size() * 2, VX_MEM_READ_WRITE, &h));
    CHECK(vx_buffer_address(h, &addr));
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_write(q, h, 0, v.data(), v.size() * 2, 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  void read(std::vector<uint16_t>& v) const {
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_read(q, v.data(), h, 0, v.size() * 2, 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  ~Buf() { vx_buffer_release(h); }
};

static uint16_t to_bf16(float f) { // finite values only, round to nearest even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
static float from_bf16(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static double ulp_bf16(double x) {
  int e = 0;
  std::frexp(std::max(std::fabs(x), std::ldexp(1.0, -126)), &e);
  return std::ldexp(1.0, e - 8);
}

static void encode(vx_tensor_map_t* map, uint64_t addr, uint32_t rows, uint32_t cols) {
  const uint64_t dim[2] = {cols, rows}, stride[1] = {(uint64_t)cols * 2};
  const uint32_t box[2] = {kTile, kTile}, es[2] = {1, 1};
  CHECK(vc::tensor_map_encode_tiled(map, vc::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, addr, dim, stride, box, es,
                                    vc::CU_TENSOR_MAP_INTERLEAVE_NONE, vc::CU_TENSOR_MAP_SWIZZLE_128B,
                                    vc::CU_TENSOR_MAP_L2_PROMOTION_NONE, vc::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  int M = 2048, N = 2048, K = 2048, blocks = 0, seed = 1, c;
  while ((c = getopt(argc, argv, "m:n:k:g:s:h")) != -1) {
    switch (c) {
    case 'm': M = std::atoi(optarg); break;
    case 'n': N = std::atoi(optarg); break;
    case 'k': K = std::atoi(optarg); break;
    case 'g': blocks = std::atoi(optarg); break;
    case 's': seed = std::atoi(optarg); break;
    default:
      std::printf("Usage: [-m M] [-n N] [-k K] [-g blocks] [-s seed] [-h]\n");
      return c == 'h' ? 0 : 1;
    }
  }
  if (M < 128 || M % 128 || N < 256 || N % 256 || K < 128 || K % 64 || blocks < 0) {
    std::printf("Error: M is a multiple of 128, N of 256, K of 64 (at least 128)\nFAILED!\n");
    return 1;
  }

  CHECK(vx_device_open(0, &dev));
  uint64_t cores = 0, nw = 0, nt = 0, isa = 0, lmem = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem));
  CHECK(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa));
  if (blocks == 0)
    blocks = (int)cores;
  std::printf("tk_bf16_gemm: M %d, N %d, K %d (%.1f MB), %d blocks x %u threads, %u bytes of shared memory, "
              "%u safe stages; %llu cores, %llu warps x %llu threads\n",
              M, N, K, 2.0 * ((double)M * K + (double)K * N + (double)M * N) / (1 << 20), blocks, kBlockThreads,
              kSmemSize, kSafeStages, (unsigned long long)cores, (unsigned long long)nw, (unsigned long long)nt);
  if (!(isa & VX_ISA_EXT_DXA) || nt != 32 || nw * nt < kBlockThreads || lmem < kSmemSize) {
    std::printf("Error: a block needs the DXA, %u threads in warps of 32 and %u bytes of local memory\nFAILED!\n",
                kBlockThreads, kSmemSize);
    return 1;
  }

  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  vx_kernel_h k = nullptr;
  CHECK(vx_module_get_kernel(mod, "tk_bf16_gemm", &k));

  std::mt19937 rng((uint32_t)seed);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
  std::vector<uint16_t> a((size_t)M * K), b((size_t)K * N);
  for (auto& x : a)
    x = to_bf16(uni(rng));
  for (auto& x : b)
    x = to_bf16(uni(rng));

  constexpr size_t kGuard = 128;
  constexpr uint16_t kGuardWord = 0x79b9, kNaN = 0x7fc0;
  const size_t elems = (size_t)M * N;
  std::vector<uint16_t> out(elems + kGuard, kNaN);
  std::fill(out.begin() + elems, out.end(), kGuardWord);
  Buf d_a(a), d_b(b), d_c(out);

  kernel_arg_t arg;
  std::memset(&arg, 0, sizeof(arg));
  encode(&arg.map_a, d_a.addr, M, K);
  encode(&arg.map_b, d_b.addr, K, N);
  encode(&arg.map_c, d_c.addr, M, N);
  arg.m = M;
  arg.n = N;
  arg.k = K;

  vc::launch_config_t cfg;
  cfg.grid = vc::dim3((uint32_t)blocks, 1, 1);
  cfg.block = vc::dim3(kBlockThreads, 1, 1);
  cfg.dyn_smem = kSmemSize;
  CHECK(vc::func_set_attribute(dev, k, vc::func_attribute::max_dynamic_shared_memory_size, (int)kSmemSize));
  vx_event_h ev = nullptr;
  CHECK(vc::launch_kernel_ex(q, k, cfg, arg, &ev));
  CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);
  d_c.read(out);

  size_t bad = 0, caught = 0, guard = 0;
  double worst = 0, sum_err = 0, sum_ref = 0;
  std::vector<float> bf(b.size());
  for (size_t i = 0; i < b.size(); ++i)
    bf[i] = from_bf16(b[i]);
  std::vector<double> ref(N), mag(N), part(N);
  for (int m = 0; m < M; ++m) {
    std::fill(ref.begin(), ref.end(), 0.0);
    std::fill(mag.begin(), mag.end(), 0.0);
    for (int kk = 0; kk < K; ++kk) {
      if (kk == K - (int)kTile)
        part = ref;
      const double av = from_bf16(a[(size_t)m * K + kk]);
      const float* br = &bf[(size_t)kk * N];
      for (int n = 0; n < N; ++n) {
        const double t = av * br[n];
        ref[n] += t;
        mag[n] += std::fabs(t);
      }
    }
    for (int n = 0; n < N; ++n) {
      const double got = from_bf16(out[(size_t)m * N + n]), slack = std::ldexp((double)K, -25) * mag[n];
      const double bound = ulp_bf16(ref[n]) + slack, err = std::fabs(got - ref[n]);
      if (!(err <= bound) && bad++ < 5)
        std::printf("Error: C[%d][%d] = %.6g, expected %.9g, allowed %.3g\n", m, n, got, ref[n], bound);
      caught += !(std::fabs(got - part[n]) <= ulp_bf16(part[n]) + slack);
      worst = std::max(worst, err / bound);
      sum_err += err;
      sum_ref += std::fabs(ref[n]);
    }
  }
  for (size_t i = elems; i < out.size(); ++i)
    guard += out[i] != kGuardWord;
  std::printf("%zu of %zu elements outside the bound (largest error %.2f of it, mean relative error %.2e); "
              "a missing k step would fail %.0f %%; %zu guard words changed\n",
              bad, elems, worst, sum_err / sum_ref, 100.0 * caught / elems, guard);

  vx_kernel_release(k);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  if (bad || guard || caught < elems / 2) {
    std::printf("FAILED!\n");
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
