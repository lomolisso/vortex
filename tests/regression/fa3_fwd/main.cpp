// fa3_fwd: scaled dot-product attention of FlashAttention-3,
//   O[b][s][h][:] = softmax(Q K^T / sqrt(d)) V,  d = 128, bf16, not causal,
// with the original's memory layout (batch, sequence, heads, d).
//
//   -b <batch>  (default 1)
//   -a <heads>  (default 4)
//   -l <length> of the sequence, multiple of 256 (default 4096)
//   -g <B>      blocks of the persistent grid, even (default one per core)
//   -s <S>      seed (default 1)
//   -h          this help
//
// Inputs are normal, as in the original's test. Every element is compared with
// the fp64 result of the same bf16 inputs:
//   |O - ref| <= ulp_bf16(ref) + (2^-8 + 2^-11) * sum_j p_j |v_j|,
// one bf16 rounding of O, one of each p_j (unit roundoff 2^-8), and 2^-11 for
// the fp32 scores, exponentials and sums. The output starts as NaN and a guard
// tail must survive. The same check must reject, over part of the output, a
// reference that lacks the first key tile.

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
#include <thread>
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

static void encode(vx_tensor_map_t* map, uint64_t addr, uint32_t batch, uint32_t len, uint32_t heads, uint32_t rows) {
  const uint64_t row = kDim * 2;
  const uint64_t dim[4] = {kDim, heads, len, batch}, stride[3] = {row, row * heads, row * heads * len};
  const uint32_t box[4] = {kAtom, 1, rows, 1}, es[4] = {1, 1, 1, 1};
  CHECK(vc::tensor_map_encode_tiled(map, vc::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, addr, dim, stride, box, es,
                                    vc::CU_TENSOR_MAP_INTERLEAVE_NONE, vc::CU_TENSOR_MAP_SWIZZLE_128B,
                                    vc::CU_TENSOR_MAP_L2_PROMOTION_NONE, vc::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  int B = 1, H = 4, L = 4096, blocks = 0, seed = 1, c;
  while ((c = getopt(argc, argv, "b:a:l:g:s:h")) != -1) {
    switch (c) {
    case 'b': B = std::atoi(optarg); break;
    case 'a': H = std::atoi(optarg); break;
    case 'l': L = std::atoi(optarg); break;
    case 'g': blocks = std::atoi(optarg); break;
    case 's': seed = std::atoi(optarg); break;
    default:
      std::printf("Usage: [-b batch] [-a heads] [-l length] [-g blocks] [-s seed] [-h]\n");
      return c == 'h' ? 0 : 1;
    }
  }
  if (B < 1 || H < 1 || L < 256 || L % 256 || blocks < 0 || blocks % 2) {
    std::printf("Error: the length is a multiple of 256, the number of blocks even\nFAILED!\n");
    return 1;
  }

  CHECK(vx_device_open(0, &dev));
  uint64_t cores = 0, nw = 0, nt = 0, isa = 0, lmem = 0, max_cluster = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem));
  CHECK(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa));
  CHECK(vx_device_query(dev, VX_CAPS_DLMEM_MAX_CLUSTER, &max_cluster));
  if (blocks == 0)
    blocks = (int)(cores & ~1ull);
  blocks = std::min(blocks, B * H * L / (int)kBlockM);
  const size_t elems = (size_t)B * L * H * kDim;
  std::printf("fa3_fwd: batch %d, heads %d, length %d, d %u (%.1f MB), %d blocks x %u threads, %u bytes of shared "
              "memory; %llu cores, %llu warps x %llu threads\n",
              B, H, L, kDim, 8.0 * elems / (1 << 20), blocks, kBlockThreads, kSmemSize, (unsigned long long)cores,
              (unsigned long long)nw, (unsigned long long)nt);
  if (!(isa & VX_ISA_EXT_DXA) || nt != 32 || nw * nt < kBlockThreads || lmem < kSmemSize || max_cluster < kClusterM
      || blocks < 2) {
    std::printf("Error: needs the DXA, clusters of 2, %u threads in warps of 32 and %u bytes of local memory\nFAILED!\n",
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
  CHECK(vx_module_get_kernel(mod, "fa3_fwd", &k));

  std::mt19937 rng((uint32_t)seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> in[3];
  for (auto& v : in) {
    v.resize(elems);
    for (auto& x : v)
      x = to_bf16(normal(rng));
  }

  constexpr size_t kGuard = 128;
  constexpr uint16_t kGuardWord = 0x79b9, kNaN = 0x7fc0;
  std::vector<uint16_t> out(elems + kGuard, kNaN);
  std::fill(out.begin() + elems, out.end(), kGuardWord);
  Buf d_q(in[0]), d_k(in[1]), d_v(in[2]), d_o(out);

  kernel_arg_t arg;
  std::memset(&arg, 0, sizeof(arg));
  encode(&arg.map_q, d_q.addr, B, L, H, kBlockM);
  encode(&arg.map_k, d_k.addr, B, L, H, kBlockN / kClusterM);
  encode(&arg.map_v, d_v.addr, B, L, H, kBlockN / kClusterM);
  encode(&arg.map_o, d_o.addr, B, L, H, kBlockM);
  arg.batch = B;
  arg.heads = H;
  arg.m_blocks = L / kBlockM;
  arg.n_blocks = L / kBlockN;
  arg.scale = (float)(M_LOG2E / std::sqrt((double)kDim));

  vc::launch_config_t cfg;
  cfg.grid = vc::dim3((uint32_t)blocks, 1, 1);
  cfg.block = vc::dim3(kBlockThreads, 1, 1);
  cfg.cluster = vc::dim3(kClusterM, 1, 1);
  cfg.dyn_smem = kSmemSize;
  CHECK(vc::func_set_attribute(dev, k, vc::func_attribute::max_dynamic_shared_memory_size, (int)kSmemSize));
  vx_event_h ev = nullptr;
  CHECK(vc::launch_kernel_ex(q, k, cfg, arg, &ev));
  CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);
  d_o.read(out);

  std::vector<float> f[3];
  for (int i = 0; i < 3; ++i) {
    f[i].resize(elems);
    for (size_t j = 0; j < elems; ++j)
      f[i][j] = from_bf16(in[i][j]);
  }
  struct Tally { size_t bad = 0, caught = 0; double worst = 0, err = 0, ref = 0; };
  auto check = [&](int b, int hd, int q0, int q1, Tally& t) {
    auto at = [&](int s, int d) { return (((size_t)b * L + s) * H + hd) * kDim + d; };
    std::vector<double> p(L);
    for (int i = q0; i < q1; ++i) {
      double top = -INFINITY;
      for (int j = 0; j < L; ++j) {
        double s = 0;
        for (uint32_t d = 0; d < kDim; ++d)
          s += (double)f[0][at(i, d)] * f[1][at(j, d)];
        p[j] = s / std::sqrt((double)kDim);
        top = std::max(top, p[j]);
      }
      double sum = 0, sum_part = 0;
      for (int j = 0; j < L; ++j) {
        p[j] = std::exp(p[j] - top);
        sum += p[j];
        sum_part += j < (int)kBlockN ? 0.0 : p[j];
      }
      double ref[kDim] = {}, mag[kDim] = {}, part[kDim] = {};
      for (int j = 0; j < L; ++j) {
        for (uint32_t d = 0; d < kDim; ++d) {
          const double x = p[j] * f[2][at(j, d)];
          ref[d] += x;
          mag[d] += std::fabs(x);
          part[d] += j < (int)kBlockN ? 0.0 : x;
        }
      }
      for (uint32_t d = 0; d < kDim; ++d) {
        const double r = ref[d] / sum, pr = part[d] / sum_part, got = from_bf16(out[at(i, d)]);
        const double slack = (std::ldexp(1.0, -8) + std::ldexp(1.0, -11)) * mag[d] / sum;
        const double bound = ulp_bf16(r) + slack, err = std::fabs(got - r);
        if (!(err <= bound) && t.bad++ < 2)
          std::printf("Error: O[%d][%d][%d][%u] = %.6g, expected %.9g, allowed %.3g\n", b, i, hd, d, got, r, bound);
        t.caught += !(std::fabs(got - pr) <= ulp_bf16(pr) + slack);
        t.worst = std::max(t.worst, err / bound);
        t.err += err;
        t.ref += std::fabs(r);
      }
    }
  };
  // One host thread per head.
  std::vector<Tally> tally((size_t)B * H);
  std::vector<std::thread> pool;
  for (int b = 0; b < B; ++b)
    for (int hd = 0; hd < H; ++hd)
      pool.emplace_back([&, b, hd] { check(b, hd, 0, L, tally[(size_t)b * H + hd]); });
  for (auto& t : pool)
    t.join();
  Tally sum;
  for (const auto& t : tally) {
    sum.bad += t.bad;
    sum.caught += t.caught;
    sum.worst = std::max(sum.worst, t.worst);
    sum.err += t.err;
    sum.ref += t.ref;
  }
  size_t guard = 0;
  for (size_t i = elems; i < out.size(); ++i)
    guard += out[i] != kGuardWord;
  std::printf("%zu of %zu elements outside the bound (largest error %.2f of it, mean relative error %.2e); "
              "a missing key tile would fail %.0f %%; %zu guard words changed\n",
              sum.bad, elems, sum.worst, sum.err / sum.ref, 100.0 * sum.caught / elems, guard);

  vx_kernel_release(k);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  if (sum.bad || guard || sum.caught < elems / 10) {
    std::printf("FAILED!\n");
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
