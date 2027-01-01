#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

#define STR_(x) #x
#define STR(x) STR_(x)

// One jump per line, to the next line: nothing but the fetch path takes time.
#define WALK(name, lines)                                          \
  static __attribute__((noinline)) void name() {                   \
    __asm__ volatile (".option push\n.option norvc\n"              \
                      ".balign " STR(LINE) "\n"                    \
                      ".rept " STR(lines) "\n"                     \
                      "j 1f\n.balign " STR(LINE) "\n1:\n"          \
                      ".endr\n.option pop\n" ::: "memory");        \
  }

// The same lines full of instructions that need nothing.
#define FULL(name, lines)                                          \
  static __attribute__((noinline)) void name() {                   \
    __asm__ volatile (".option push\n.option norvc\n"              \
                      ".balign " STR(LINE) "\n"                    \
                      ".rept " STR(lines) " * " STR(LINE) " / 4\n" \
                      "nop\n.endr\n.option pop\n" ::: "memory");  \
  }

FULL(run_full, LINES)
WALK(walk_far, LINES)
WALK(walk_near, NEAR)

static __attribute__((noinline)) uint64_t chase(uint64_t p, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i)
    p = *reinterpret_cast<volatile uint64_t*>(p);
  return p;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint64_t t[STEPS + 1];
  auto now = [] { return (uint64_t)csr_read(VX_CSR_MCYCLE); };
  auto out = reinterpret_cast<volatile uint64_t*>(arg->out_addr) + blockIdx.x * (STEPS + 1);
  const uint64_t list = arg->list_addr;
  if (vx_thread_id() != 0)
    return;
  uint64_t t0 = now();
  walk_far();
  t[CODE_COLD] = now() - t0; t0 = now();
  walk_far();
  t[CODE_L2] = now() - t0;
  walk_near(); t0 = now();
  walk_near();
  t[CODE_L1] = now() - t0; t0 = now();
  run_full();
  t[FULL_COLD] = now() - t0; t0 = now();
  run_full();
  t[FULL_L2] = now() - t0; t0 = now();
  uint64_t p = chase(list, LINES);
  t[DATA_COLD] = now() - t0;
  vx_l1_inval(); t0 = now();
  p = chase(p, LINES);
  t[DATA_L2] = now() - t0; t0 = now();
  p = chase(p, LINES);
  t[DATA_L1] = now() - t0;
  t[STEPS] = p;
  for (uint32_t i = 0; i <= STEPS; ++i)
    out[i] = t[i];
}
