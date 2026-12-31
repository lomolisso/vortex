// An interpreter: every warp walks its own list of operations (common.h).

#include <vx_cuda.h>
#include "common.h"

namespace h = vortex::h100;
namespace vt = vortex::tensor;
namespace ptx = cuda::ptx;

namespace {

#define INL inline __attribute__((always_inline))

INL uint64_t now() { return csr_read(VX_CSR_MCYCLE); }

INL void use(uint32_t v) { __asm__ volatile ("add x0, %0, x0" :: "r"(v)); }

INL void spin(uint32_t n) {
  const uint64_t t0 = now();
  while (now() - t0 < n)
    ;
}

template <int N, typename Dt, typename At, bool TA, bool TB>
__attribute__((noinline)) void run(const kernel_arg_t* arg, char* lm) {
  using Acc = h::acc<N, Dt>;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t me = blockIdx.x * arg->warps + threadIdx.x / 32;
  const op_t* p = (const op_t*)arg->ops + ((const uint32_t*)arg->prog)[me];
  uint64_t* stamp = (uint64_t*)arg->stamp + me * kStamps;
  const char* img = (const char*)arg->img;
  char* scratch = (char*)arg->scratch + me * 65536;
  Acc d;
  vt::detail::unroll_for<Acc::NRC>([&](auto r) __attribute__((always_inline)) { d.data[r] = Acc::fmv_w_x(0); });

  // Times one access per turn.
  auto timed = [&](auto access) __attribute__((always_inline)) {
    const uint32_t n = p->n;
    uint64_t worst = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const uint64_t t0 = now();
      access(i);
      const uint64_t dt = now() - t0;
      if (dt > worst)
        worst = dt;
    }
    if (lane == 0) {
      stamp[p->p2] = worst;
      stamp[p->p2 + 1] = n;
    }
  };

  for (;; ++p) {
    const uint32_t code = p->code;
    if (code == OP_END)
      break;
    switch (code) {
    case OP_INIT: {
      const uint32_t* c = (const uint32_t*)arg->c + p->p0 + lane;
      vt::detail::unroll_for<Acc::NRC>([&](auto r) __attribute__((always_inline)) {
        d.data[r] = Acc::fmv_w_x(c[(size_t)r * 32]);
      });
      wgmma_fence();
      break;
    }
    case OP_OUT: {
      uint32_t* o = (uint32_t*)arg->out + p->p0 + lane;
      vt::detail::unroll_for<Acc::NRC>([&](auto r) __attribute__((always_inline)) { o[(size_t)r * 32] = d.bits(r); });
      break;
    }
    case OP_MMA: {
      const uint64_t da = p->da, db = p->db;
      h::wgmma<N, Dt, At, At, TA, TB>(da, db, d);
      wgmma_commit_group();
      break;
    }
    case OP_BURST: {
      const uint64_t da = p->da, db = p->db, da2 = p->da2, db2 = p->db2;
      for (uint32_t i = p->n; i != 0; --i) {
        vt::detail::unroll_for<4>([&](auto) __attribute__((always_inline)) {
          h::wgmma<N, Dt, At, At, TA, TB>(da, db, d);
          wgmma_commit_group();
          h::wgmma<N, Dt, At, At, TA, TB>(da2, db2, d);
          wgmma_commit_group();
        });
      }
      break;
    }
    case OP_WAIT0: wgmma_wait_group<0>(); break;
    case OP_WAIT1: wgmma_wait_group<1>(); break;
    case OP_SPIN: spin(p->n); break;
    case OP_BAR: bar_sync(p->p0, p->n * 32); break;
    case OP_FBLK: __threadfence_block(); break;
    case OP_FGLB: __threadfence(); break;
    case OP_PROXY: cuda::device::experimental::fence_proxy_async_shared_cta(); break;
    case OP_COPY: {
      volatile uint32_t* dst = (volatile uint32_t*)(lm + p->p0);
      const uint32_t* src = (const uint32_t*)(img + p->p1);
      const uint32_t words = p->n / 4, step = p->p3 * 32;
      for (uint32_t i = p->p2 * 32 + lane; i < words; i += step)
        dst[i] = src[i];
      break;
    }
    case OP_MBINIT:
      if (lane == 0)
        ptx::mbarrier_init((uint64_t*)(lm + p->p0), 1);
      __threadfence_block();
      break;
    case OP_TMA:
      if (lane == 0) {
        uint64_t* mb = (uint64_t*)(lm + p->p2);
        (void)ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, mb, p->n);
        for (uint32_t i = 0; i < p->n; i += 2048)
          ptx::cp_async_bulk(ptx::space_shared, ptx::space_global, lm + p->p0 + i, img + p->p1 + i, 2048, mb);
      }
      break;
    case OP_MBWAIT: {
      uint64_t* mb = (uint64_t*)(lm + p->p0);
      const uint32_t parity = p->p1;
      while (!ptx::mbarrier_try_wait_parity(mb, parity))
        ;
      break;
    }
    case OP_STAMP:
      if (lane == 0)
        stamp[p->p0] = now();
      break;
    case OP_LSH: {
      const char* a = lm + p->p0 + lane * 4;
      timed([&](uint32_t i) __attribute__((always_inline)) { use(*(const volatile uint32_t*)(a + (i & 3) * 128)); });
      break;
    }
    case OP_LGL:
      timed([&](uint32_t i) __attribute__((always_inline)) {
        use(*(const volatile uint32_t*)(scratch + ((i + p->p3) & 511) * 128 + lane * 4));
      });
      break;
    case OP_SSH: {
      char* a = lm + p->p0 + lane * 4;
      timed([&](uint32_t i) __attribute__((always_inline)) {
        *(volatile uint32_t*)(a + (i & 3) * 128) = i;
        __threadfence_block();
      });
      break;
    }
    case OP_ASH: {
      uint32_t* a = (uint32_t*)(lm + p->p0 + lane * 4);
      timed([&](uint32_t) __attribute__((always_inline)) { use(atomicAdd(a, 1u)); });
      break;
    }
    case OP_TMALOOP: {
      uint64_t* mb = (uint64_t*)(lm + p->p1);
      char* dst = lm + p->p0;
      timed([&](uint32_t i) __attribute__((always_inline)) {
        if (lane == 0) {
          (void)ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, mb, 8192);
          for (uint32_t j = 0; j < 4; ++j)
            ptx::cp_async_bulk(ptx::space_shared, ptx::space_global, dst, scratch + j * 2048, 2048, mb);
        }
        while (!ptx::mbarrier_try_wait_parity(mb, i & 1))
          ;
      });
      break;
    }
    case OP_BSTORE: {
      const char* src = lm + p->p0;
      timed([&](uint32_t) __attribute__((always_inline)) {
        if (lane == 0)
          ptx::cp_async_bulk(ptx::space_global, ptx::space_shared, scratch + 32768, src, 2048);
        ptx::cp_async_bulk_commit_group();
        ptx::cp_async_bulk_wait_group(ptx::n32_t<0>());
      });
      break;
    }
    case OP_SFLOOD: {
      volatile uint32_t* a = (volatile uint32_t*)(lm + p->p0 + lane * 4);
      timed([&](uint32_t i) __attribute__((always_inline)) {
        vt::detail::unroll_for<8>([&](auto k) __attribute__((always_inline)) { a[((size_t)k & 3) * 32] = i; });
      });
      break;
    }
    case OP_LFLOOD: {
      const volatile uint32_t* a = (const volatile uint32_t*)(lm + p->p0 + lane * 4);
      timed([&](uint32_t) __attribute__((always_inline)) {
        const uint32_t v0 = a[0], v1 = a[32], v2 = a[64], v3 = a[96], v4 = a[0], v5 = a[32], v6 = a[64], v7 = a[96];
        use(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7);
      });
      break;
    }
    case OP_CALC: {
      const uint32_t* words = (const uint32_t*)arg->img;
      uint32_t x[kChains];
      float f[kChains];
      for (uint32_t i = 0; i < kChains; ++i) {
        x[i] = p->p1 + i * 77777u + lane * 131u;
        f[i] = 0.0f;
      }
      for (uint32_t t = p->n; t != 0; --t) {
        vt::detail::unroll_for<kChains>([&](auto k) __attribute__((always_inline)) {
          const size_t i = (size_t)k;
          x[i] = calc_int(x[i], words[(x[i] >> 7) % kCalcWords], (uint32_t)csr_read(VX_CSR_THREAD_ID));
          // With 32 accumulators a float would only move them to the stack.
          if constexpr (Acc::NRC <= 16) f[i] = calc_float(f[i], x[i]);
        });
      }
      uint32_t* o = (uint32_t*)arg->out + p->p0 + lane;
      for (uint32_t i = 0; i < kChains; ++i) {
        o[i * 32] = x[i];
        ((float*)o)[(kChains + i) * 32] = f[i];
      }
      break;
    }
    case OP_BEHIND: {
      const uint64_t da = p->da, db = p->db;
      uint64_t dt = 0;
      uint32_t v = 0;
      auto time = [&](auto behind) __attribute__((always_inline)) {
        h::wgmma<N, Dt, At, At, TA, TB>(da, db, d);
        const uint64_t t0 = now();
        behind();
        dt = now() - t0;
      };
      auto rd = [&](uint32_t r) __attribute__((always_inline)) { __asm__ volatile ("fmv.x.w %0, %1" : "=r"(v) : "f"(d.data[r])); };
      auto wr = [&](uint32_t r) __attribute__((always_inline)) { __asm__ volatile ("fmv.w.x %0, %1" : "=f"(d.data[r]) : "r"(v)); };
      switch (p->p1) {
      case 0: time([&]() __attribute__((always_inline)) { __asm__ volatile ("addi %0, %0, 1" : "+r"(v)); }); break;
      case 1: time([&]() __attribute__((always_inline)) { rd(7); }); break;
      case 2: if constexpr (Acc::NRC > 8) time([&]() __attribute__((always_inline)) { rd(15); }); break;
      case 3: if constexpr (Acc::NRC > 16) time([&]() __attribute__((always_inline)) { rd(31); }); break;
      case 4: time([&]() __attribute__((always_inline)) { wr(0); }); break;
      case 5: if constexpr (Acc::NRC > 8) time([&]() __attribute__((always_inline)) { wr(8); }); break;
      case 6: if constexpr (Acc::NRC > 16) time([&]() __attribute__((always_inline)) { wr(16); }); break;
      default: break;
      }
      use(v);
      wgmma_commit_group();
      if (lane == 0)
        stamp[p->p0] = dt;
      break;
    }
    default: break;
    }
  }
}

template <typename Dt, typename At, bool TA, bool TB>
__attribute__((noinline)) void by_n(const kernel_arg_t* arg, char* lm) {
  constexpr int u = std::is_same_v<Dt, vt::fp16> ? 2 : 1;
  if (arg->n == 16 * u)
    run<16 * u, Dt, At, TA, TB>(arg, lm);
  else if (arg->n == 32 * u)
    run<32 * u, Dt, At, TA, TB>(arg, lm);
  else
    run<64 * u, Dt, At, TA, TB>(arg, lm);
}

template <typename Dt, typename At>
void by_major(const kernel_arg_t* arg, char* lm) {
  if constexpr (At::bits == 16) {
    switch (arg->tnsp_a * 2 + arg->tnsp_b) {
    case 0: by_n<Dt, At, false, false>(arg, lm); break;
    case 1: by_n<Dt, At, false, true>(arg, lm); break;
    case 2: by_n<Dt, At, true, false>(arg, lm); break;
    default: by_n<Dt, At, true, true>(arg, lm); break;
    }
  } else {
    by_n<Dt, At, false, false>(arg, lm);
  }
}

} // namespace

__global__ void wgmma_chk(kernel_arg_t* arg) {
  char* lm = (char*)__local_mem();
  switch (arg->pair) {
  case PAIR_F16F32: by_major<vt::fp32, vt::fp16>(arg, lm); break;
  case PAIR_F16F16: by_major<vt::fp16, vt::fp16>(arg, lm); break;
  case PAIR_BF16F32: by_major<vt::fp32, vt::bf16>(arg, lm); break;
  case PAIR_E4M3F32: by_major<vt::fp32, vt::fp8>(arg, lm); break;
  default: by_major<vt::fp32, vt::bf8>(arg, lm); break;
  }
}
