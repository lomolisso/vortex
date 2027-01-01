#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_dlmem.h>
#include <vx_mbar.h>
#include <vx_dxa.h>
#include "common.h"

// Publishing global memory to another SM. In each round the writer writes a
// block of global memory and signals the reader over the SM-to-SM network; the
// reader then reads the block. The two leave the SM by different ports, so the
// signal may arrive long before the block is in the L2: only the release in front
// of it, which waits for the L2's answers, makes the block visible. The second
// half of the rounds leaves that release out; the old words read there show that
// the signal really came first. For that the build slows one L2 slice, and a third
// SM fills the queues between the writer's CPC and the L2 with stores; the reader
// sits in another CPC, so its reads do not go through them.
static void flood(publish_arg_t* arg, volatile uint32_t* stop) {
  auto f = reinterpret_cast<volatile uint32_t*>(arg->flood_addr) + threadIdx.x;
  uint32_t n = 0;
  while (!vx_vote_any(*stop != 0)) {
    #pragma GCC unroll 16
    for (uint32_t i = 0; i < 16; ++i, ++n)
      f[(n % FLOOD_LINES) * 32] = n;
  }
}

// Each pair of kinds is a kernel of its own, so that the writer has few values
// alive and the compiler spills none: the stack is global memory, and a reload
// between the block and the signal would queue behind the block and hold the
// signal back in the release's place.
template <uint32_t WRITE, uint32_t SIGNAL>
__attribute__((always_inline)) static inline
void write_rounds(publish_arg_t* arg, uint64_t* lm, uint64_t* full, uint64_t* note) {
  const uint32_t nt     = blockDim.x;
  const uint32_t lane   = threadIdx.x;
  const uint32_t words  = arg->bytes / 4;
  const uint32_t rounds = arg->rounds;
  auto g   = reinterpret_cast<volatile uint32_t*>(arg->data_addr);
  auto src = reinterpret_cast<volatile uint32_t*>(lm + LM_DATA);
  for (uint32_t r = 0; r < rounds; ++r, g += words) {
    const bool release = r < rounds / 2;
    if constexpr (WRITE == WRITE_BULK) {
      for (uint32_t i = lane; i < words; i += nt)
        src[i] = publish_word(r, i);
      vx_fence_proxy_async();
      vx_dxa_bulk_store(const_cast<uint32_t*>(g), const_cast<uint32_t*>(src), words * 4);
      vx_bulk_commit_group();
      vx_bulk_wait_group<0>();
    } else {
      for (uint32_t i = lane; i < words; i += nt)
        g[i] = publish_word(r, i);
    }
    if constexpr (SIGNAL == SIGNAL_COPY) {
      if (release)
        vx_fence_cluster();
      vx_dxa_bulk_copy(note, lm + LM_NOTE, 16, full);
    } else if (release) {
      (void)vx_mbar_arrive_release_cluster(full, 1);
    } else {
      (void)vx_mbar_arrive(full, 1);
    }
    vortex::mbarrier(lm + LM_EMPTY).wait_parity(r & 1);
  }
}

template <uint32_t SIGNAL>
__attribute__((always_inline)) static inline
void read_rounds(publish_arg_t* arg, uint64_t* lm, uint64_t* empty) {
  const uint32_t nt     = blockDim.x;
  const uint32_t lane   = threadIdx.x;
  const uint32_t words  = arg->bytes / 4;
  const uint32_t rounds = arg->rounds;
  auto counts = reinterpret_cast<uint32_t*>(lm + LM_COUNTS);
  auto g      = reinterpret_cast<volatile uint32_t*>(arg->data_addr);
  for (uint32_t r = 0; r < rounds; ++r, g += words) {
    const bool release = r < rounds / 2;
    if (SIGNAL == SIGNAL_COPY && lane == 0)
      (void)vx_mbar_arrive_tx(lm + LM_FULL, 16);
    vortex::mbarrier(lm + LM_FULL).wait_parity(r & 1);
    // No acquire fence: this SM has never read the round's block, so its L1
    // holds no old copy, and the fence's own time would hide a missing release.
    uint32_t bad = 0;
    for (uint32_t i = words - nt + lane; i < words; i -= nt)  // the last written first
      bad += (g[i] != publish_word(r, i));
    if (bad != 0)
      __atomic_fetch_add(&counts[release ? CNT_STALE : CNT_CONTROL], bad, __ATOMIC_RELAXED);
    if (!release && vx_vote_any(bad != 0) && lane == 0)
      __atomic_fetch_add(&counts[CNT_ROUNDS], 1u, __ATOMIC_RELAXED);
    (void)vx_mbar_arrive(empty, 1);
  }
}

template <uint32_t WRITE, uint32_t SIGNAL>
__attribute__((always_inline)) static inline
void publish(publish_arg_t* arg) {
  vortex::cluster_group cl;
  const uint32_t rank = vx_cluster_block_rank();
  auto out = reinterpret_cast<uint32_t*>(arg->out_addr) + blockIdx.x * OUT_WORDS;
  auto lm  = reinterpret_cast<uint64_t*>(__local_mem());
  if (threadIdx.x == 0) {
    out[OUT_RAN]  = 1;
    out[OUT_RANK] = rank;
    out[OUT_CORE] = vx_core_id();
    vx_mbar_init(lm + LM_FULL, (SIGNAL == SIGNAL_COPY) ? 1 : blockDim.x);
    vx_mbar_init(lm + LM_EMPTY, blockDim.x);
    for (uint32_t i = LM_NOTE; i < LM_DATA; ++i)
      const_cast<volatile uint64_t*>(lm)[i] = 0;
  }
  cl.sync();

  if (rank == WRITER) {
    write_rounds<WRITE, SIGNAL>(arg, lm, cl.map_shared_rank(lm + LM_FULL, READER),
                                cl.map_shared_rank(lm + LM_NOTE_D, READER));
  } else if (rank == FLOODER) {
    flood(arg, reinterpret_cast<volatile uint32_t*>(lm + LM_STOP));
  } else if (rank == READER) {
    read_rounds<SIGNAL>(arg, lm, cl.map_shared_rank(lm + LM_EMPTY, WRITER));
    if (threadIdx.x == 0) {
      auto counts = reinterpret_cast<uint32_t*>(lm + LM_COUNTS);
      *reinterpret_cast<volatile uint32_t*>(cl.map_shared_rank(lm + LM_STOP, FLOODER)) = 1;
      vx_fence_cta();
      out[OUT_STALE]   = counts[CNT_STALE];
      out[OUT_CONTROL] = counts[CNT_CONTROL];
      out[OUT_ROUNDS]  = counts[CNT_ROUNDS];
    }
  }
  cl.sync();
}

__kernel void stores_mbar(publish_arg_t* __UNIFORM__ arg) { publish<WRITE_STORES, SIGNAL_MBAR>(arg); }
__kernel void stores_copy(publish_arg_t* __UNIFORM__ arg) { publish<WRITE_STORES, SIGNAL_COPY>(arg); }
__kernel void bulk_mbar(publish_arg_t* __UNIFORM__ arg) { publish<WRITE_BULK, SIGNAL_MBAR>(arg); }
__kernel void bulk_copy(publish_arg_t* __UNIFORM__ arg) { publish<WRITE_BULK, SIGNAL_COPY>(arg); }

// A cluster fence with a trap right behind it, then one that is the warp's last
// instruction: neither may leave the warp locked, for the handler or for the
// next block.
__kernel void fence_exit(publish_arg_t* __UNIFORM__ arg) {
  auto g = reinterpret_cast<volatile uint32_t*>(arg->data_addr) + blockIdx.x * blockDim.x;
  g[threadIdx.x] = 0xFFFFFFFFu;
  __asm__ volatile (
    "la   t0, 1f\n"
    "csrw mtvec, t0\n"
    ".insn r %0, 7, 2, x0, x0, x0\n"  // vx_fence_cluster
    ".option push\n"
    ".option norvc\n"
    "ecall\n"
    "j    2f\n"
    ".balign 4\n"
    "1:\n"
    "csrr t0, mepc\n"
    "addi t0, t0, 4\n"
    "csrw mepc, t0\n"
    "mret\n"
    ".option pop\n"
    "2:\n"
    :: "i"(RISCV_CUSTOM2) : "t0", "memory");
  g[threadIdx.x] = publish_word(blockIdx.x, threadIdx.x);
  vx_fence_cluster();
}

// The time of a fence, alone and behind one store, on an idle GPU.
__kernel void fence_cost(publish_arg_t* __UNIFORM__ arg) {
  auto g   = reinterpret_cast<volatile uint32_t*>(arg->data_addr) + threadIdx.x;
  auto out = reinterpret_cast<uint32_t*>(arg->out_addr);
  for (uint32_t i = 0; i < COST_ITERS; ++i) {
    for (uint32_t store = 0; store < 2; ++store) {
      const uint32_t t0 = (uint32_t)vx_rdcycle();
      if (store)
        *g = i;
      vx_fence_cluster();
      const uint32_t v = *g;  // usable only once the fence has been answered
      asm volatile ("add zero, %0, %0" :: "r"(v));
      const uint32_t t1 = (uint32_t)vx_rdcycle();
      if (threadIdx.x == 0)
        out[2 * i + store] = t1 - t0;
      __syncthreads();
    }
  }
}

// What an exiting warp costs the others of its SM while it waits for its last
// store to be acknowledged: the time of a fixed number of reads of the cycle
// counter, which pass through the same unit as the exit. The clusters run one
// after the other: the first fetches the code, the second stores nothing, the
// third stores into its own SM, the fourth into the other. The reading warp
// touches no memory meanwhile: the fence at the end of a block holds the
// load/store unit, which is not what is measured here.
__kernel void exit_hold(publish_arg_t* __UNIFORM__ arg) {
  vortex::cluster_group cl;
  auto lm   = reinterpret_cast<volatile uint32_t*>(__local_mem());
  auto peer = reinterpret_cast<volatile uint32_t*>(cl.map_shared_rank(const_cast<uint32_t*>(lm), 1));
  const uint32_t warp = threadIdx.x / vx_num_threads();
  if (threadIdx.x == 0)
    lm[0] = 0;
  cl.sync();
  if (vx_cluster_block_rank() != 0) {
    while (!vx_vote_any(lm[0] != 0)) {}
    return;
  }
  if (warp == 0) {
    const uint32_t kind = blockIdx.x / 2;
    auto target = ((kind == 3) ? peer : lm) + 32 + threadIdx.x;
    for (uint32_t i = 0; i < HOLD_READS / 4; ++i)
      __asm__ volatile ("nop");
    if (kind >= 2)
      *target = 1;
    return;
  }
  const uint32_t start = (uint32_t)vx_rdcycle();
  uint32_t now = start;
  for (uint32_t i = 0; i < HOLD_READS; ++i)
    now = (uint32_t)vx_rdcycle();
  reinterpret_cast<uint32_t*>(arg->out_addr)[blockIdx.x / 2] = now - start;
  vx_fence_cta();
  peer[0] = 1;
}
