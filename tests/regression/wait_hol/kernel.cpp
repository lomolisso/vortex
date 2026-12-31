#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include <vx_dlmem.h>
#include <vx_dxa.h>
#include "common.h"

#define INL static inline __attribute__((always_inline))
#define STR_(x) #x
#define STR(x) STR_(x)

// Warp 1's samples: each one uses the special-function unit (the CSR read), for
// NEED_LSU also the load/store unit (a load of local memory that must return first).
// The longest gap is worked out in registers, as a store would need the load/store
// unit. Straight code, so that a sample is short against a miss, and one copy for all
// rounds: an instruction miss would look like a hold.
template <uint32_t NEED>
__attribute__((noinline)) void look_on(rec_t* rec, uint32_t* word) {
  size_t last, t, d, c, gap = 0;
  __asm__ volatile (
    "csrr %[l], mcycle\n"
    ".rept " STR(SAMPLES) "\n"
    ".if %[lsu]\n"
    "  lw   %[t], 0(%[p])\n"
    ".endif\n"
    "  csrr %[t], mcycle\n"
    "  sub  %[d], %[t], %[l]\n"
    "  mv   %[l], %[t]\n"
    "  sltu %[c], %[g], %[d]\n"
    "  neg  %[c], %[c]\n"
    "  xor  %[d], %[d], %[g]\n"
    "  and  %[d], %[d], %[c]\n"
    "  xor  %[g], %[g], %[d]\n"
    ".endr\n"
    : [l] "=&r"(last), [t] "=&r"(t), [d] "=&r"(d), [c] "=&r"(c), [g] "+&r"(gap)
    : [p] "r"(word), [lsu] "i"(NEED == NEED_LSU) : "memory");
  if (vx_thread_id() == 0)
    rec->gap = (uint32_t)gap;
}

struct env_t {
  uint32_t* word;      // one per thread, in local memory
  const char* src;
  rec_t* rec;
  uint32_t sum;
};

// One load that misses, every thread its own line. Its value is first read behind the
// op (add_up): a use ahead of it would wait for the load in the op's place.
INL uint32_t load(env_t& e) {
  uint32_t v;
  __asm__ volatile ("lw %0, 0(%1)" : "=r"(v) : "r"(e.src) : "memory");
  e.src += vx_num_threads() * LINE_BYTES;
  return v;
}

INL void add_up(env_t& e, uint32_t v) {
  __asm__ volatile ("add %0, %0, %1" : "+r"(e.sum) : "r"(v) : "memory");
}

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

// Returns the time at which warp 0 is past the op: for the fences, which order memory
// accesses, when a later access has been made; for the release, when it has.
template <uint32_t OP>
INL uint32_t run_op(env_t& e) {
  vortex::barrier both(2, 2);
  uint32_t v;
  if constexpr (OP == OP_RELEASE) {
    __asm__ volatile ("amoswap.w.rl %0, zero, (%1)" : "=r"(v) : "r"(e.word) : "memory");
    return now_behind(v);
  }
  if constexpr (OP == OP_SYNC)        both.arrive_and_wait();
  if constexpr (OP == OP_ARRIVE)      both.wait(both.arrive());
  if constexpr (OP == OP_WSYNC)       vx_wsync();
  if constexpr (OP == OP_FENCE_CTA)   vx_fence_cta();
  if constexpr (OP == OP_FENCE_PROXY) vx_fence_proxy_async();
  if constexpr (OP == OP_FENCE)       vx_fence();
  if constexpr (OP == OP_FENCE_CTA || OP == OP_FENCE_PROXY || OP == OP_FENCE) {
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(v) : "r"(e.word) : "memory");
    return now_behind(v);
  }
  return now();
}

template <uint32_t NEED, uint32_t OP, bool MISS, uint32_t WARP>
INL void rounds(env_t& e) {
  vortex::barrier start(1);
  uint32_t left = ROUNDS;
  do {
    start.arrive_and_wait();
    if constexpr (WARP == 0) {
      const uint32_t t0 = now();
      const uint32_t v = MISS ? load(e) : 0;
      if constexpr (OP == OP_NONE)
        add_up(e, v);      // the reference: the load's own time
      const uint32_t t1 = OP == OP_NONE ? now_behind(e.sum) : run_op<OP>(e);
      if constexpr (OP != OP_NONE)
        add_up(e, v);
      if (vx_thread_id() == 0) {
        e.rec->op_start = t0;
        e.rec->op_end   = t1;
      }
    } else if constexpr (WARP == 1) {
      look_on<NEED>(e.rec, e.word);
    } else if constexpr (OP == OP_SYNC || OP == OP_ARRIVE) {
      run_op<OP>(e);
    }
    ++e.rec;
    __asm__ volatile ("" : "+r"(left));  // not unrolled: the later rounds run warm code
  } while (--left != 0);
}

template <uint32_t NEED, uint32_t OP, bool MISS, uint32_t WARP>
INL void all_ops(env_t& e) {
  rounds<NEED, OP, MISS, WARP>(e);
  if constexpr (OP + 1 < NUM_OPS) all_ops<NEED, OP + 1, MISS, WARP>(e);
}

template <uint32_t NEED, uint32_t WARP>
INL void exits(env_t& e) {
  if constexpr (WARP == 0) {
    // In one instruction line with the load.
    __asm__ volatile (".balign 64");
    load(e);
    vx_tmc_zero();
  } else if constexpr (WARP == 1) {
    look_on<NEED>(e.rec, e.word);
  }
}

template <uint32_t WARP>
__attribute__((noinline)) void run(env_t e, arg_t* arg) {
  vortex::barrier start(1);
  all_ops<NEED_SFU, 0, false, WARP>(e);
  all_ops<NEED_SFU, 0, true, WARP>(e);
  all_ops<NEED_LSU, 0, false, WARP>(e);
  all_ops<NEED_LSU, 0, true, WARP>(e);
  if constexpr (WARP == 0)
    reinterpret_cast<uint32_t*>(arg->sum_addr)[vx_thread_id()] = e.sum;
  const uint32_t need = arg->exit_need;
  start.arrive_and_wait();
  if (need == NEED_SFU)
    exits<NEED_SFU, WARP>(e);
  else
    exits<NEED_LSU, WARP>(e);
}

__kernel void kernel_main(arg_t* __UNIFORM__ arg) {
  env_t e;
  e.word = reinterpret_cast<uint32_t*>(__local_mem()) + vx_thread_id();
  e.src  = reinterpret_cast<const char*>(arg->src_addr) + vx_thread_id() * LINE_BYTES;
  e.rec  = reinterpret_cast<rec_t*>(arg->rec_addr);
  e.sum  = 0;
  const uint32_t warp = threadIdx.x / vx_num_threads();
  if (warp == 0)
    run<0>(e, arg);
  else if (warp == 1)
    run<1>(e, arg);
  else
    run<2>(e, arg);
}
