#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_dlmem.h>
#include "common.h"

#define INL static inline __attribute__((always_inline))

struct env_t {
  uint32_t* word;      // one per thread, in local memory
  char* cold;
  uint32_t* warm;
  uint32_t* time;
};

INL uint32_t now() {
  size_t t;
  __asm__ volatile ("csrr %0, mcycle" : "=r"(t) :: "memory");
  return (uint32_t)t;
}

// The time at which v has arrived.
INL uint32_t now_behind(uint32_t v) {
  size_t t = v;
  __asm__ volatile ("and %0, %0, zero\n\tcsrr %0, mcycle" : "+r"(t) :: "memory");
  return (uint32_t)t;
}

template <uint32_t OLD, uint32_t OP>
INL void rounds(env_t& e) {
  uint32_t left = ROUNDS;
  const bool cold = vx_thread_id() < COLD;
  do {
    // The high threads, the last packet of a split access, are answered first.
    uint32_t* p = cold ? reinterpret_cast<uint32_t*>(e.cold) : e.warm;
    uint32_t v = 0;
    // The warm line is in the caches and the address is ready ahead of the start.
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(v) : "r"(e.warm) : "memory");
    __asm__ volatile ("add %0, %0, %1" : "+r"(v) : "r"(p) : "memory");
    // The time stored last round is drained, so that behind a load the warp has no
    // global write: its fence then sends nothing and cannot wait in the L1 instead.
    vx_fence_cta();
    vx_wsync();
    const uint32_t t0 = now();
    if constexpr (OLD == OLD_LOAD)    __asm__ volatile ("lw %0, 0(%1)" : "=r"(v) : "r"(p) : "memory");
    if constexpr (OLD == OLD_LOAD_X0) __asm__ volatile ("lw zero, 0(%0)" :: "r"(p) : "memory");
    if constexpr (OLD == OLD_AMO)     __asm__ volatile ("amoadd.w %0, %2, (%1)" : "=r"(v) : "r"(p), "r"(1) : "memory");
    if constexpr (OLD == OLD_AMO_X0)  __asm__ volatile ("amoadd.w zero, %1, (%0)" :: "r"(p), "r"(1) : "memory");
    uint32_t t1;
    if constexpr (OP == OP_USE) {
      t1 = now_behind(v);
    } else if constexpr (OP == OP_RELEASE) {
      uint32_t r;
      __asm__ volatile ("amoswap.w.rl %0, zero, (%1)" : "=r"(r) : "r"(e.word) : "memory");
      t1 = now_behind(r);
    } else if constexpr (OP == OP_FENCE_CTA) {
      uint32_t r;
      vx_fence_cta();
      __asm__ volatile ("lw %0, 0(%1)" : "=r"(r) : "r"(e.word) : "memory");
      t1 = now_behind(r);
    } else {
      vx_wsync();
      t1 = now();
    }
    __asm__ volatile ("" :: "r"(v));
    if (vx_thread_id() == 0)
      *e.time = t1 - t0;
    ++e.time;
    e.cold += COLD * LINE_BYTES;
    __asm__ volatile ("" : "+r"(left));  // not unrolled: the later rounds run warm code
  } while (--left != 0);
}

template <uint32_t OLD, uint32_t OP>
INL void all(env_t& e) {
  rounds<OLD, OP>(e);
  if constexpr (OP + 1 < NUM_OPS)
    all<OLD, OP + 1>(e);
  else if constexpr (OLD + 1 < NUM_OLDS)
    all<OLD + 1, 0>(e);
}

__kernel void kernel_main(arg_t* __UNIFORM__ arg) {
  const uint32_t tid = vx_thread_id();
  env_t e;
  e.word = reinterpret_cast<uint32_t*>(__local_mem()) + tid;
  e.cold = reinterpret_cast<char*>(arg->cold_addr) + (tid % COLD) * LINE_BYTES;
  e.warm = reinterpret_cast<uint32_t*>(arg->warm_addr) + tid;
  e.time = reinterpret_cast<uint32_t*>(arg->time_addr);
  all<0, 0>(e);
}
