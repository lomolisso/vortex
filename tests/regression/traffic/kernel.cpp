#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_dlmem.h>
#include <vx_mbar.h>
#include <vx_dxa.h>

#include "common.h"

#define INL static inline __attribute__((always_inline))

#define COPY_PHASE 8192 // bytes that one barrier phase waits for
#define COPY_DEPTH 4    // phases under way, each with its barrier and its place
#define COPY_OFF 4096   // the barriers lie below
#define ROWS_OFF 32768  // sixteen rows per warp

// Eight results at a time: a warp waits for a register, not for each load.
INL void loads(uint64_t p, uint32_t n, uint32_t row) {
  uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
  for (uint32_t i = 0; i < n; i += 8) {
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(r0) : "r"(p) : "memory"); p += row;
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(r1) : "r"(p) : "memory"); p += row;
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(r2) : "r"(p) : "memory"); p += row;
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(r3) : "r"(p) : "memory"); p += row;
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(r4) : "r"(p) : "memory"); p += row;
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(r5) : "r"(p) : "memory"); p += row;
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(r6) : "r"(p) : "memory"); p += row;
    __asm__ volatile ("lw %0, 0(%1)" : "=r"(r7) : "r"(p) : "memory"); p += row;
  }
  r0 += r1 + r2 + r3 + r4 + r5 + r6 + r7;
  __asm__ volatile ("" :: "r"(r0));
}

INL void loads_one(uint64_t p) {
  uint32_t r;
  __asm__ volatile ("lw %0, 0(%1)" : "=r"(r) : "r"(p) : "memory");
  __asm__ volatile ("add %0, %0, zero" : "+r"(r));
}

INL void stores(uint64_t p, uint32_t n, uint32_t row) {
  for (uint32_t i = 0; i < n; ++i, p += row)
    __asm__ volatile ("sw %0, 0(%1)" :: "r"(i), "r"(p) : "memory");
}

// Sixteen neighbouring rows (as far as the offset of an instruction reaches) for one address
// step, then the next sixteen a `step` further, 64 rows for one branch: the memory levels should
// set the rate, not the fetch. `n` is a multiple of 16. Each of the sixteen has its register by name:
// the compiler gives one register to all results that nobody reads, and then every load waits for the
// one before it. They are float registers that a kernel may use without saving them to the stack: that
// is global memory, 32 lanes at a time.
#define ROW (4 * VX_CFG_NUM_THREADS)
#define EIGHT(op) op(0) op(1) op(2) op(3) op(4) op(5) op(6) op(7)
#define SIXTEEN(op) EIGHT(op) op(8) op(9) op(10) op(11) op(12) op(13) op(14) op(15)
#define FREG_0 "ft0"
#define FREG_1 "ft1"
#define FREG_2 "ft2"
#define FREG_3 "ft3"
#define FREG_4 "ft4"
#define FREG_5 "ft5"
#define FREG_6 "ft6"
#define FREG_7 "ft7"
#define FREG_8 "fa0"
#define FREG_9 "fa1"
#define FREG_10 "fa2"
#define FREG_11 "fa3"
#define FREG_12 "fa4"
#define FREG_13 "fa5"
#define FREG_14 "fa6"
#define FREG_15 "fa7"
#define WALK(op, p, n, step) \
  for (; n >= 64; n -= 64) { \
    SIXTEEN(op) p += step; \
    SIXTEEN(op) p += step; \
    SIXTEEN(op) p += step; \
    SIXTEEN(op) p += step; \
  } \
  for (; n != 0; n -= 16) { \
    SIXTEEN(op) p += step; \
  }

INL void load_rows(uint64_t p, uint32_t n, uint32_t step) {
#define LOAD_ROW(k) __asm__ volatile ("flw " FREG_##k ", %0(%1)" :: "i"(k * ROW), "r"(p) : FREG_##k, "memory");
  WALK(LOAD_ROW, p, n, step)
  // the last load of each register
#define USE_ROW(k) __asm__ volatile ("fmv.s " FREG_##k ", " FREG_##k ::: FREG_##k);
  SIXTEEN(USE_ROW)
}

// The fence goes out while the eight loads miss.
INL void miss_and_fence(uint64_t p) {
  EIGHT(LOAD_ROW)
  __asm__ volatile ("fence iorw, iorw" ::: "memory");
  EIGHT(USE_ROW)
}

INL void store_rows(uint64_t p, uint32_t n, uint32_t step) {
  const uint32_t value = n;
#define STORE_ROW(k) __asm__ volatile ("sw %0, %1(%2)" :: "r"(value), "i"(k * ROW), "r"(p) : "memory");
  WALK(STORE_ROW, p, n, step)
}

// An atomic has no offset: half of the instructions compute addresses.
INL void atomic_rows(uint64_t p, uint32_t n, uint32_t step) {
  uint32_t r[8];
  for (uint32_t i = 0; i < n; i += 8, p += step) {
    const uint64_t q = p;
#define ATOM_ROW(k) __asm__ volatile ("amoadd.w %0, %1, (%2)" : "=r"(r[k]) : "r"(1), "r"(q + k * ROW) : "memory");
    EIGHT(ATOM_ROW)
  }
#define USE_OLD(k) __asm__ volatile ("add %0, %0, zero" : "+r"(r[k]));
  EIGHT(USE_OLD)
}

INL void atomics(uint64_t p, uint32_t n, uint32_t row) {
  uint32_t v;
  for (uint32_t i = 0; i < n; ++i, p += row)
    __asm__ volatile ("amoadd.w %0, %1, (%2)" : "=r"(v) : "r"(1), "r"(p) : "memory");
  __asm__ volatile ("add %0, %0, zero" : "+r"(v));
}

// Copies `bytes` from `src` to the SM, `passes` times, or to all SMs of the cluster (`ranks` > 1):
// then rank 0 issues, and every rank waits at its own barriers and tells rank 0 when a place is free.
INL void copies(char* own, const char* src, uint32_t bytes, uint32_t copy, uint32_t passes, uint32_t ranks, uint32_t rank) {
  auto mbar = reinterpret_cast<uint64_t*>(own);
  auto freed = mbar + COPY_DEPTH;
  auto root_freed = (ranks > 1) ? reinterpret_cast<uint64_t*>(vx_cluster_map_shared_rank(freed, 0)) : freed;
  const bool first = (vx_thread_id() == 0);
  const uint32_t phases = bytes / COPY_PHASE, total = phases * passes;
  if (vx_warp_id() == 0 && first) {
    for (uint32_t d = 0; d < COPY_DEPTH; ++d) {
      vx_mbar_init(mbar + d, 1);
      vx_mbar_init(freed + d, ranks);
    }
  }
  if (ranks > 1)
    vx_cluster_sync();
  if (vx_warp_id() != 0)
    return;
  for (uint32_t p = 0; p < total + COPY_DEPTH; ++p) {
    const uint32_t d = p % COPY_DEPTH, turn = p / COPY_DEPTH;
    if (p >= COPY_DEPTH && p - COPY_DEPTH < total) {
      while (!vx_mbar_try_wait_parity(mbar + d, (turn - 1) & 1)) {
      }
      if (ranks > 1) {
        if (first)
          vx_mbar_arrive(root_freed + d, 1);
        while (rank == 0 && !vx_mbar_try_wait_parity(freed + d, (turn - 1) & 1)) {
        }
      }
    }
    if (p >= total)
      continue;
    if (first)
      vx_mbar_arrive_tx(mbar + d, COPY_PHASE);
    if (rank != 0)
      continue;
    vx_fence_proxy_async();
    for (uint32_t off = 0; off < COPY_PHASE; off += copy) {
      char* dst = own + COPY_OFF + d * COPY_PHASE + off;
      const char* from = src + (p % phases) * COPY_PHASE + off;
      if (ranks > 1)
        vx_dxa_bulk_load_multicast(dst, from, copy, mbar + d, (1u << ranks) - 1);
      else
        vx_dxa_bulk_load(dst, from, copy, mbar + d);
    }
  }
}

// Copies the SM's `bytes` to its shared memory, `passes` times, in whole copies from several warps, each
// with a barrier and a place of its own: a warp takes several hundred cycles from one copy to its next,
// so a single one leaves the copy engine idle.
INL void copies_by_warps(char* own, const char* src, uint32_t bytes, uint32_t copy, uint32_t passes) {
  const uint32_t wid = vx_warp_id(), share = bytes / COPY_WARPS / copy;
  if (wid >= COPY_WARPS)
    return;
  const bool first = (vx_thread_id() == 0);
  auto mbar = reinterpret_cast<uint64_t*>(own) + wid;
  char* dst = own + COPY_OFF + wid * copy;
  if (first)
    vx_mbar_init(mbar, 1);
  vx_fence_proxy_async();
  for (uint32_t p = 0; p < share * passes; ++p) {
    if (first) {
      vx_mbar_arrive_tx(mbar, copy);
      vx_dxa_bulk_load(dst, src + (wid * share + p % share) * copy, copy, mbar);
    }
    while (!vx_mbar_try_wait_parity(mbar, p & 1)) {
    }
  }
}

// One turn of a phase whose rate counts. With `in_shared` all their accesses go to the SM's own shared memory:
// a first turn like that brings the code to the SMs, which otherwise fetch it from the DRAM while
// they should load the memory levels.
INL void rate_turn(uint32_t kind, kernel_arg_t* __UNIFORM__ arg, char* own, uint32_t n, uint32_t in_shared) {
  const uint32_t lane = vx_thread_id(), wid = vx_warp_id(), passes = arg->passes;
  const uint32_t row = vx_num_threads() * 4, all = vx_num_warps() * row;
  const uint64_t shared_rows = reinterpret_cast<uint64_t>(own) + ROWS_OFF + wid * 16 * row + lane * 4;
  const uint64_t base = arg->gmem_addr, slab = base + (uint64_t)blockIdx.x * n * all;
  const uint64_t mine = wid * 16 * row + lane * 4;  // for the accesses by sixteen rows
  const uint64_t mine8 = wid * 8 * row + lane * 4;  // and by eight
  const uint64_t rows = in_shared ? shared_rows : slab + mine;
  const uint32_t step = in_shared ? 0 : 16 * all;

  switch (kind) {
  case T_LDS:   load_rows(shared_rows, n, 0); break;
  case T_STS:   store_rows(shared_rows, n, 0); break;
  case T_LOAD:  load_rows(rows, n, step); break;
  case T_STORE: store_rows(rows, n, step); break;
  case T_SM2SM: {
    const uint32_t next = (vx_cluster_block_rank() + 1) % vx_cluster_num_blocks();
    const uint64_t there = reinterpret_cast<uint64_t>(vx_cluster_map_shared_rank(reinterpret_cast<void*>(shared_rows), next));
    store_rows(in_shared ? shared_rows : there, n, 0);
    break;
  }
  case T_LDS_FENCE: {
    // The fences go on until the last warp has its loads: otherwise the steady part of the
    // launch would be the loads that a fence held back, alone.
    auto finished = reinterpret_cast<volatile uint32_t*>(own);
    const uint32_t loaders = vx_num_warps() - VX_CFG_ISSUE_WIDTH;
    if (wid == 0 && lane == 0)
      *finished = 0;
    __syncthreads();
    if (wid >= VX_CFG_ISSUE_WIDTH) {
      load_rows(shared_rows, n, 0);
      if (lane == 0)
        __atomic_fetch_add(finished, 1u, __ATOMIC_RELAXED);
    } else {
      const uint64_t lines = in_shared ? shared_rows : slab + mine8;
      const uint32_t next = in_shared ? 0 : all;
      for (uint32_t i = 0; *finished < loaders; i = (i + 8) % n)
        miss_and_fence(lines + (uint64_t)i * next);
    }
    break;
  }
  case T_L2_LOAD:
  case T_L2_STORE:
  case T_L2_ATOM: {
    // The SMs bring a share each, then each walks all shares, from the next SM's to its own.
    const uint32_t low = (in_shared ? 1 : blockIdx.x + 1) * n, high = in_shared ? n : gridDim.x * n - low;
    const uint64_t second = in_shared ? shared_rows : base + (kind == T_L2_ATOM ? mine8 : mine);
    const uint64_t first = in_shared ? shared_rows : second + (uint64_t)low * all;
    load_rows(rows, n, step);
    // Warps still loading would share the walk's first cycles.
    __syncthreads();
    for (uint32_t s = 0; s < passes; ++s) {
      if (kind == T_L2_LOAD) {
        // Loads empty the L1 before each walk: a share, or all of them, may fit it.
        __syncthreads();
        vx_l1_inval();
        __syncthreads();
        load_rows(first, high, step);
        load_rows(second, low, step);
      } else if (kind == T_L2_ATOM) {
        atomic_rows(first, high, step / 2);
        atomic_rows(second, low, step / 2);
      } else {
        store_rows(first, high, step);
        store_rows(second, low, step);
      }
    }
    break;
  }
  }
}

// A kernel for each phase: in one for all, the values that each needs would fill the stack.
#define RATE_KERNEL(name, kind) \
  __kernel void name(kernel_arg_t* __UNIFORM__ arg) { \
    char* own = reinterpret_cast<char*>(__local_mem()); \
    for (uint32_t turn = 0; turn < 2; ++turn) { \
      /* Together: a fetch that prefers some warps lets the others arrive here, and begin, when \
         those are done. T_WARPS shows such a preference. */ \
      __syncthreads(); \
      rate_turn(kind, arg, own, arg->turn[turn].lines, arg->turn[turn].in_shared); \
    } \
  }

RATE_KERNEL(rate_lds, T_LDS)
RATE_KERNEL(rate_sts, T_STS)
RATE_KERNEL(rate_load, T_LOAD)
RATE_KERNEL(rate_store, T_STORE)
RATE_KERNEL(rate_sm2sm, T_SM2SM)
RATE_KERNEL(rate_l2_load, T_L2_LOAD)
RATE_KERNEL(rate_l2_store, T_L2_STORE)
RATE_KERNEL(rate_l2_atomic, T_L2_ATOM)
RATE_KERNEL(rate_lds_fence, T_LDS_FENCE)

// No barrier here: it would hide a warp that gets fewer instructions than the others.
__kernel void warps(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t lane = vx_thread_id(), wid = vx_warp_id(), until = arg->until;
  const uint64_t p = reinterpret_cast<uint64_t>(__local_mem()) + ROWS_OFF + (wid * 16 * vx_num_threads() + lane) * 4;
  uint32_t rounds = 0;
  do {
    EIGHT(LOAD_ROW)
    ++rounds;
  } while ((uint32_t)csr_read(VX_CSR_MCYCLE) < until);
  if (lane == 0)
    reinterpret_cast<volatile uint32_t*>(arg->gmem_addr)[blockIdx.x * vx_num_warps() + wid] = rounds;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  const uint32_t lane = vx_thread_id(), wid = vx_warp_id(), n = arg->lines;
  const uint32_t row = vx_num_threads() * 4;
  char* own = reinterpret_cast<char*>(__local_mem());
  const uint64_t shared = reinterpret_cast<uint64_t>(own) + ROWS_OFF + wid * row + lane * 4;
  // The SM's rows, dealt to its warps in turn: warps in step touch neighbours, not one slice.
  const uint32_t all = vx_num_warps() * row;
  const uint64_t slab = arg->gmem_addr + (uint64_t)blockIdx.x * n * all;
  const uint64_t global = slab + wid * row + lane * 4;

  switch (arg->kind) {
  case T_LDS_ATOM: atomics(shared, n, 0); break;
  case T_LOAD_SECTOR:
    if (lane < 8)
      loads(global, n, all);
    break;
  case T_STORE_BYTE: {
    uint64_t p = global;
    for (uint32_t i = 0; i < n; ++i, p += all)
      __asm__ volatile ("sb %0, 0(%1)" :: "r"(i), "r"(p) : "memory");
    break;
  }
  case T_ATOM:     atomics(global, n, all); break;
  case T_COPY:    copies(own, reinterpret_cast<const char*>(slab), n * all, arg->copy_bytes, 1, 1, 0); break;
  case T_L2_COPY: copies_by_warps(own, reinterpret_cast<const char*>(slab), n * all, arg->copy_bytes, arg->passes); break;
  case T_MCAST:
    copies(own, reinterpret_cast<const char*>(slab), n * all, arg->copy_bytes, 1, vx_cluster_num_blocks(), vx_cluster_block_rank());
    break;
  case T_REREAD:
    loads(global, n, all);
    __syncthreads();
    vx_l1_inval();
    __syncthreads();
    loads(global, n, all);
    __syncthreads();
    stores(global, n / 2, 2 * all);
    break;
  case T_ONE_SLICE: {
    const uint32_t warps = vx_num_warps(), count = n / VX_CFG_DRAM_CHANNELS;
    auto list = reinterpret_cast<const uint64_t*>(arg->list_addr) + blockIdx.x * count * warps + wid;
    const uint32_t word = lane % (VX_CFG_DRAM_LINE_BYTES / 4) * 4;
    for (uint32_t i = 0; i < count; ++i)
      loads_one(list[i * warps] + word);
    for (uint32_t i = 0; i < count; ++i)
      stores(list[i * warps] + word, 1, 0);
    break;
  }
  }
}
