// fluidx3d: FluidX3D's D3Q19 lattice Boltzmann step on a periodic box.
//
//   -s <steps>  time steps, one launch each (default 2: both streaming parities)
//   -h          this help
//
// The grid is a build-time constant (LBM_NX, LBM_NY, LBM_NZ), as in FluidX3D.
//
// Density and velocity start from cell-scale noise, so that a wrong neighbour
// or direction shows after one step. The reference is written from the method,
// not from the kernel: two lattices in double precision, pulled along the 19
// velocity vectors. After the last step the host undoes the in-place layout and
// compares all 19 populations of every cell. The step must also have moved the
// populations by far more than the tolerance.

#include <vortex2.h>
#include <vx_cuda_runtime.h>
#include <VX_types.h>
#include "common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

namespace vc = vx::cuda;
using namespace fx;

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
  uint64_t addr = 0, size = 0;
  Buf(const void* p, uint64_t n) : size(n) {
    CHECK(vx_buffer_create(dev, size, VX_MEM_READ_WRITE, &h));
    CHECK(vx_buffer_address(h, &addr));
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_write(q, h, 0, p, size, 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  void read(void* p) const {
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_read(q, p, h, 0, size, 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  ~Buf() { vx_buffer_release(h); }
};

// The velocity set in FluidX3D's order: opposite directions are neighbours.
static const int C[Q][3] = {{0, 0, 0},  {1, 0, 0},  {-1, 0, 0},  {0, 1, 0},  {0, -1, 0},  {0, 0, 1},  {0, 0, -1},
                            {1, 1, 0},  {-1, -1, 0}, {1, 0, 1},  {-1, 0, -1}, {0, 1, 1},  {0, -1, -1},
                            {1, -1, 0}, {-1, 1, 0},  {1, 0, -1}, {-1, 0, 1},  {0, 1, -1}, {0, -1, 1}};
static double weight(uint32_t i) { return i == 0 ? 1.0 / 3.0 : i < 7 ? 1.0 / 18.0 : 1.0 / 36.0; }

static size_t cell(uint32_t x, uint32_t y, uint32_t z, const int* c, int sign) {
  const uint32_t a = (x + Nx + sign * c[0]) % Nx, b = (y + Ny + sign * c[1]) % Ny, d = (z + Nz + sign * c[2]) % Nz;
  return a + ((size_t)b + (size_t)d * Ny) * Nx;
}

// Equilibrium minus its rest value w_i, the quantity FluidX3D stores.
static double feq(uint32_t i, double rho, const double* u) {
  const double cu = C[i][0] * u[0] + C[i][1] * u[1] + C[i][2] * u[2];
  const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  return weight(i) * (rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu) - 1.0);
}

template <typename F>
static void for_cells(F f) {
  size_t n = 0;
  for (uint32_t z = 0; z < Nz; ++z)
    for (uint32_t y = 0; y < Ny; ++y)
      for (uint32_t x = 0; x < Nx; ++x)
        f(n++, x, y, z);
}

int main(int argc, char** argv) {
  int steps = 2, c;
  while ((c = getopt(argc, argv, "s:h")) != -1) {
    if (c != 's') {
      std::printf("Usage: [-s steps] [-h]\n");
      return c == 'h' ? 0 : 1;
    }
    steps = std::atoi(optarg);
  }
  if (steps < 1) {
    std::printf("Error: bad option\nFAILED!\n");
    return 1;
  }

  CHECK(vx_device_open(0, &dev));
  uint64_t cores = 0, nw = 0, nt = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  std::printf("fluidx3d: %ux%ux%u cells, %.1f MB of populations, %d steps; %llu cores, %llu warps x %llu threads\n",
              Nx, Ny, Nz, (double)N * Q * 4 / 1048576.0, steps, (unsigned long long)cores, (unsigned long long)nw,
              (unsigned long long)nt);
  if (nw * nt < kWorkgroup) {
    std::printf("Error: the device needs %u threads per core\nFAILED!\n", kWorkgroup);
    return 1;
  }

  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  vx_kernel_h k = nullptr;
  CHECK(vx_module_get_kernel(mod, "stream_collide", &k));

  // Post-collision populations of the reference; the start is equilibrium.
  std::vector<double> post((size_t)N * Q), pulled((size_t)N * Q);
  for_cells([&](size_t n, uint32_t, uint32_t, uint32_t) {
    uint64_t h = n;
    double v[4];
    for (double& r : v) {
      h += 0x9E3779B97F4A7C15ull;
      uint64_t s = h;
      s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull;
      s = (s ^ (s >> 27)) * 0x94D049BB133111EBull;
      s ^= s >> 31;
      r = (double)(int32_t)(uint32_t)(s >> 32) / 2147483648.0;
    }
    const double u[3] = {0.02 * v[1], 0.02 * v[2], 0.02 * v[3]};
    for (uint32_t i = 0; i < Q; ++i)
      post[(size_t)i * N + n] = feq(i, 1.0 + 0.01 * v[0], u);
  });
  auto pull = [&] {
    for_cells([&](size_t n, uint32_t x, uint32_t y, uint32_t z) {
      for (uint32_t i = 0; i < Q; ++i)
        pulled[(size_t)i * N + n] = post[(size_t)i * N + cell(x, y, z, C[i], -1)];
    });
  };
  // Where the in-place layout keeps the population that arrives in cell n
  // along direction i when step t begins.
  auto slot = [&](size_t n, uint32_t x, uint32_t y, uint32_t z, uint32_t i, int t) -> size_t {
    if (i == 0)
      return n;
    const bool odd = t % 2 != 0;
    if (i % 2 == 1)
      return (size_t)(odd ? i : i + 1) * N + n;
    return (size_t)(odd ? i : i - 1) * N + cell(x, y, z, C[i - 1], 1);
  };

  std::vector<float> fi((size_t)N * Q);
  pull();
  const std::vector<double> first = pulled;
  for_cells([&](size_t n, uint32_t x, uint32_t y, uint32_t z) {
    for (uint32_t i = 0; i < Q; ++i)
      fi[slot(n, x, y, z, i, 0)] = (float)pulled[(size_t)i * N + n];
  });
  const std::vector<uint8_t> flags(N, 0);
  Buf d_fi(fi.data(), fi.size() * 4), d_flags(flags.data(), flags.size());

  vc::launch_config_t cfg;
  cfg.grid = vc::dim3(N / kWorkgroup, 1, 1);
  cfg.block = vc::dim3(kWorkgroup, 1, 1);
  for (int t = 0; t < steps; ++t) {
    kernel_arg_t arg = {d_fi.addr, d_flags.addr, (uint64_t)t};
    vx_event_h ev = nullptr;
    CHECK(vc::launch_kernel_ex(q, k, cfg, arg, &ev));
    CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);

    for (size_t n = 0; n < N; ++n) {
      double rho = 1.0, u[3] = {0, 0, 0};
      for (uint32_t i = 0; i < Q; ++i) {
        const double f = pulled[(size_t)i * N + n];
        rho += f;
        for (int d = 0; d < 3; ++d)
          u[d] += C[i][d] * f;
      }
      for (double& v : u)
        v /= rho;
      for (uint32_t i = 0; i < Q; ++i)
        post[(size_t)i * N + n] = (1.0 - (double)kOmega) * pulled[(size_t)i * N + n] + (double)kOmega * feq(i, rho, u);
    }
    pull();
  }

  d_fi.read(fi.data());
  // fp32 rounding: at most a few ulp of rho (about 1) per step reach a population.
  const double tol = steps * 4 * 1.1920929e-7;
  double max_err = 0, max_move = 0;
  size_t bad = 0;
  for_cells([&](size_t n, uint32_t x, uint32_t y, uint32_t z) {
    for (uint32_t i = 0; i < Q; ++i) {
      const double ref = pulled[(size_t)i * N + n];
      const double err = std::fabs(fi[slot(n, x, y, z, i, steps)] - ref);
      if (!(err <= tol) && bad++ < 5)
        std::printf("Error: cell %zu direction %u is off by %g\n", n, i, err);
      if (!(err <= max_err))
        max_err = err;
      max_move = std::max(max_move, std::fabs(ref - first[(size_t)i * N + n]));
    }
  });
  const bool pass = bad == 0 && max_move > 1000 * tol;
  std::printf("bad=%zu max_err=%.3g (allowed %.3g), largest change of a population %.3g\n", bad, max_err, tol, max_move);

  vx_kernel_release(k);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  std::printf(pass ? "PASSED!\n" : "FAILED!\n");
  return pass ? 0 : 1;
}
