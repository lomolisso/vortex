#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_dlmem.h>
#include <vx_dxa.h>
#include <vx_mbar.h>
#include "common.h"

// A cluster of two blocks on two SMs. Warp 0 of rank 0 is the producer. In
// round r it fences, so nothing of it is in flight and no global write is left
// to drain, does one access to DATA and releases round r some instructions
// later. The consumer, warp 1 of rank 0 or warp 0 of rank 1, waits for the
// release and then checks DATA (after a store) or overwrites it (after a load,
// which must have read the round before). It acknowledges the round in the
// producer's own memory. All other warps keep DATA's banks and the L1 bank of
// DATA busy, so that the access is still on its way when the release issues.
//
// Lane i uses DATA[(5 i + 3) % NT] and FLAG[i]: a lane's release must order the
// lane's own access, which goes to another bank.

#define INL static inline __attribute__((always_inline))
#define SPIN_LIMIT 200000u

// The access, GAP other instructions and the release, in one asm block.
#define OP_THEN(OPS, REL)                                                     \
  asm volatile (OPS "\n\t.rept %c[g]\n\tnop\n\t.endr\n\t" REL                  \
    : [o]"+&r"(o)                                                             \
    : [p]"r"(p), [v]"r"(v), [f]"r"(f), [one]"r"(1ull), [g]"i"(GAP),           \
      [c2]"i"(RISCV_CUSTOM2) : "memory")
#define RL_TXT  "amoswap.d.rl zero, %[v], (%[f])"
#define ARR_TXT ".insn r %[c2], 0, 0, zero, %[f], %[one]"

template <int GAP>
INL uint64_t access_release(uint32_t op, uint32_t rel, uint64_t* p, uint64_t* f, uint64_t v) {
  uint64_t o = 0;
  if (rel == REL_RL) {
    if (op == OP_ST)       OP_THEN("sd %[v], 0(%[p])", RL_TXT);
    else if (op == OP_AMO) OP_THEN("amoswap.d zero, %[v], (%[p])", RL_TXT);
    else if (op == OP_LD)  OP_THEN("ld %[o], 0(%[p])", RL_TXT);
    else                   OP_THEN("", RL_TXT);
  } else {
    if (op == OP_ST)       OP_THEN("sd %[v], 0(%[p])", ARR_TXT);
    else if (op == OP_AMO) OP_THEN("amoswap.d zero, %[v], (%[p])", ARR_TXT);
    else if (op == OP_LD)  OP_THEN("ld %[o], 0(%[p])", ARR_TXT);
    else                   OP_THEN("", ARR_TXT);
  }
  return o;
}

__kernel void kernel_main(rel_arg_t* __UNIFORM__ arg) {
  vortex::cluster_group cl;
  const uint32_t rank = vx_cluster_block_rank();
  const uint32_t tid  = threadIdx.x;
  const uint32_t lane = tid % NT;
  const uint32_t warp = tid / NT;
  const uint32_t op = arg->op, at = arg->at, rel = arg->rel, to = arg->to;
  uint64_t* own  = reinterpret_cast<uint64_t*>(__local_mem());
  uint64_t* mem0 = cl.map_shared_rank(own, 0);
  uint64_t* mem1 = cl.map_shared_rank(own, 1);
  uint64_t* glob = reinterpret_cast<uint64_t*>(arg->data_addr);

  for (uint32_t i = tid; i < LM_WORDS; i += blockDim.x)
    own[i] = 0;
  __syncthreads();
  if (tid == 0)
    vx_mbar_init(own + LM_OBJ, NT);
  cl.sync();

  const bool producer = (rank == 0 && warp == 0);
  const bool consumer = (to == TO_WARP) ? (rank == 0 && warp == 1) : (rank == 1 && warp == 0);
  // Each block names its own memory by its plain address, the other's by the window.
  uint64_t* lm0 = (rank == 0) ? own : mem0;
  uint64_t* lm1 = (rank == 1) ? own : mem1;
  uint64_t* sync = (to == TO_WARP) ? lm0 : lm1;
  uint64_t* data = ((at == AT_OWN) ? lm0 + LM_DATA : (at == AT_PEER) ? lm1 + LM_DATA : glob) + (5 * lane + 3) % NT;
  uint64_t* obj  = sync + LM_OBJ;
  volatile uint64_t* flag = sync + LM_FLAG + lane;
  volatile uint64_t* ack  = lm0 + LM_ACK + lane;
  uint64_t* out_flag = (rel == REL_RL) ? const_cast<uint64_t*>(flag) : obj;
  const bool atomic_read = (at == AT_GLOB) && (op == OP_BULK);  // a bulk store leaves an L1 copy stale

  uint32_t errs = 0, first = 0, got = 0, late = 0, noise = 0;
  const uint32_t t0 = (uint32_t)csr_read(VX_CSR_MCYCLE);
  if (producer) {
    for (uint32_t r = 1; r <= arg->rounds; ++r) {
      if (op == OP_BULK)
        own[LM_SRC + (5 * lane + 3) % NT] = r;
      vx_fence();
      vx_fence_proxy_async();
      for (uint32_t d = 0; d < r % LEADS; ++d)
        asm volatile ("nop\n\tnop\n\tnop");
      if (op == OP_BULK) {
        if (lane == 0)
          vx_dxa_bulk_store(glob, own + LM_SRC, NT * sizeof(uint64_t));
        vx_bulk_wait_all();
      }
      uint64_t seen = 0;
      switch ((r / LEADS) % GAPS) {
      case 0: seen = access_release<0>(op, rel, data, out_flag, r); break;
      case 1: seen = access_release<1>(op, rel, data, out_flag, r); break;
      case 2: seen = access_release<2>(op, rel, data, out_flag, r); break;
      case 3: seen = access_release<3>(op, rel, data, out_flag, r); break;
      case 4: seen = access_release<4>(op, rel, data, out_flag, r); break;
      case 5: seen = access_release<5>(op, rel, data, out_flag, r); break;
      case 6: seen = access_release<6>(op, rel, data, out_flag, r); break;
      case 7: seen = access_release<7>(op, rel, data, out_flag, r); break;
      default: seen = access_release<8>(op, rel, data, out_flag, r); break;
      }
      if (op == OP_LD && seen != r - 1 && errs++ == 0) {
        first = r;
        got = (uint32_t)seen;
      }
      uint32_t spins = 0;
      while (*ack < r && ++spins < SPIN_LIMIT) {}
      late += (*ack < r);
    }
    own[LM_DONE] = 1;
    vx_fence();
    mem1[LM_DONE] = 1;
  } else if (consumer) {
    for (uint32_t r = 1; r <= arg->rounds; ++r) {
      uint32_t spins = 0;
      bool ok;
      if (rel == REL_RL) {
        while (!(ok = (*flag >= r)) && ++spins < SPIN_LIMIT) {}
      } else {
        while (!(ok = vx_mbar_test_wait_parity(obj, r - 1)) && ++spins < SPIN_LIMIT) {}
      }
      late += !ok;
      if (op == OP_LD) {
        *(volatile uint64_t*)data = r;
      } else {
        uint64_t d;
        if (atomic_read)
          asm volatile ("amoor.d %0, zero, (%1)" : "=r"(d) : "r"(data) : "memory");
        else
          d = *(volatile uint64_t*)data;
        if (ok && d != r && errs++ == 0) {
          first = r;
          got = (uint32_t)d;
        }
      }
      vx_fence();
      *ack = r;
    }
  } else if (arg->noise) {
    volatile uint64_t* done = own + LM_DONE;
    // The banks DATA lies on, in the own and the other SM's memory.
    volatile uint64_t* near = own + LM_NOISE + (5 * lane + 3) % NT + NT * (warp % 8);
    volatile uint64_t* far  = ((rank == 0) ? mem1 : mem0) + LM_NOISE + (5 * lane + 3) % NT + NT * (warp % 8);
    // One new line per warp and access, with room between them: the bank stays
    // busy but no backlog builds up.
    uint32_t x = warp * 7 + rank * 131;
    do {
      for (uint32_t j = 0; j < 8; ++j) {
        volatile uint64_t* g = glob + (NOISE_STEP / 8) * (1 + (x % (NOISE_LINES / 2)) * 2 + rank) + lane % 8;
        if (at == AT_GLOB) {
          *g = x;
          // Keeps DATA's own line in the L1 and fetches it again and again.
          if (j & 1)
            (void)*(volatile uint64_t*)data;
          else
            (void)*g;
          asm volatile (".rept 32\n\tnop\n\t.endr");
        } else if (at == AT_PEER && rank == 0) {
          *far = x;
          asm volatile (".rept 16\n\tnop\n\t.endr");
        } else {
          asm volatile ("amoadd.d zero, %1, (%0)" :: "r"(near), "r"(1ull) : "memory");
          *near = x;
        }
        x = x * 5 + 1;
      }
      noise += 8;
    } while (*done == 0);
  }
  const uint32_t cycles = (uint32_t)csr_read(VX_CSR_MCYCLE) - t0;
  cl.sync();
  if (producer || consumer) {
    uint32_t* out = reinterpret_cast<uint32_t*>(arg->out_addr) + (lane + (consumer ? NT : 0)) * OUT_WORDS;
    out[OUT_CORE]   = vx_core_id();
    out[OUT_ERRS]   = errs;
    out[OUT_ROUND]  = first;
    out[OUT_GOT]    = got;
    out[OUT_LATE]   = late;
    out[OUT_CYCLES] = cycles;
    out[OUT_RAN]    = 1;
  } else if (noise) {
    uint32_t* out = reinterpret_cast<uint32_t*>(arg->out_addr) + rank * NT * OUT_WORDS;
    __atomic_fetch_add(out + OUT_NOISE, noise, __ATOMIC_RELAXED);
  }
}

INL uint32_t now() {
  uint64_t t;
  asm volatile ("csrr %0, mcycle" : "=r"(t) :: "memory");
  return (uint32_t)t;
}

// Two loads in a row, then the wait; the time until both values are there.
#define LOAD_LOAD(WAIT) do {                                                  \
    const uint32_t s = now();                                                 \
    asm volatile ("ld %0, 0(%2)\n\tld %1, 0(%3)"                              \
      : "=&r"(v0), "=&r"(v1) : "r"(p0), "r"(p1) : "memory");                  \
    WAIT;                                                                     \
    const uint32_t w = now();                                                 \
    uint64_t t;                                                               \
    asm volatile ("add %0, %1, %2\n\tand %0, %0, zero\n\tcsrr %0, mcycle"    \
      : "=&r"(t) : "r"(v0), "r"(v1) : "memory");                              \
    use = (uint32_t)t - w;                                                    \
    all = (uint32_t)t - s;                                                    \
  } while (0)

// All warps of a block at once: each has two loads open, answered in packets
// that come back far apart when the LSU has fewer lanes than the warp. A warp
// sync and a barrier must leave both values ready. Each block ends with two
// such loads and exits at once; the next block on the SM sets the same two
// registers first thing and must find them unchanged later.
__kernel void split_k(rel_arg_t* __UNIFORM__ arg) {
  const uint32_t block = blockIdx.x;
  const uint32_t tid  = threadIdx.x;
  const uint32_t lane = tid % NT;
  const uint32_t warp = tid / NT;
  const uint64_t mark = 0x5AFE0000ull + (block << 12) + tid;
  uint64_t r0, r1;
  asm volatile ("fmv.d.x f30, %2\n\tfmv.d.x f31, %3\n\t.rept 1000\n\tnop\n\t.endr\n\t"
                "fmv.x.d %0, f30\n\tfmv.x.d %1, f31"
    : "=&r"(r0), "=&r"(r1) : "r"(mark), "r"(~mark) : "f30", "f31", "memory");
  const uint32_t reg = (r0 != mark) + (r1 != ~mark);

  uint64_t* own  = reinterpret_cast<uint64_t*>(__local_mem());
  uint64_t* glob = reinterpret_cast<uint64_t*>(arg->data_addr);
  own[tid] = mark;
  // Read ahead: nothing stands between the loads and the barrier.
  uint64_t bar_id = get_local_group_id(), warps = get_num_sub_groups();
  asm volatile ("" : "+r"(bar_id), "+r"(warps));
  __syncthreads();
  uint32_t val = 0, none = ~0u, wsync = 0, bar = 0;
  uint32_t line = (block * SPLIT_WARPS + warp) * (SPLIT_ROUNDS + 1) * 2;
  for (uint32_t r = 0; r < SPLIT_ROUNDS; ++r, line += 2) {
    // Before a barrier only two warps load cold lines: the last of eight would
    // arrive late enough to hide that another one left its load open.
    const bool slow = (r % 3 != 2) || ((warp ^ r) & 3) == 0;
    const bool cold = slow && (lane / (NT / 2)) == (r & 1);
    const uint64_t i0 = line * 16 + lane % 16, i1 = i0 + 16;
    uint64_t* p0 = cold ? glob + i0 : own + tid;
    uint64_t* p1 = cold ? glob + i1 : own + tid;
    uint64_t v0, v1;
    uint32_t use, all;
    vx_fence();
    __syncthreads();
    switch (r % 3) {
    case 0:  LOAD_LOAD();                break;
    case 1:  LOAD_LOAD(vx_wsync());      break;
    default: LOAD_LOAD(vx_barrier(bar_id, warps)); break;
    }
    val += (v0 != (cold ? SPLIT_WORD(i0) : mark)) + (v1 != (cold ? SPLIT_WORD(i1) : mark));
    if (r >= SPLIT_WARM) {
      if (r % 3 == 0)      none  = (all < none) ? all : none;
      else if (r % 3 == 1) wsync = (use > wsync) ? use : wsync;
      else                 bar   = (use > bar) ? use : bar;
    }
  }
  uint32_t* out = reinterpret_cast<uint32_t*>(arg->out_addr) + (block * SPLIT_WARPS + warp) * OUT_WORDS;
  __atomic_fetch_add(out + SP_VAL, val, __ATOMIC_RELAXED);
  __atomic_fetch_add(out + SP_REG, reg, __ATOMIC_RELAXED);
  __atomic_fetch_add(out + SP_RAN, 1, __ATOMIC_RELAXED);
  if (lane == 0) {
    out[SP_NONE]  = none;
    out[SP_WSYNC] = wsync;
    out[SP_BAR]   = bar;
  }
  const bool cold = lane < NT / 2;
  uint64_t* p0 = cold ? glob + line * 16 + lane : own + tid;
  uint64_t* p1 = cold ? p0 + 16 : own + tid;
  vx_fence();
  __syncthreads();
  asm volatile ("fld f30, 0(%0)\n\tfld f31, 0(%1)" :: "r"(p0), "r"(p1) : "f30", "f31", "memory");
}
