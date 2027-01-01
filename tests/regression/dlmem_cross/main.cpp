// dlmem_cross: every SM of a cluster copies from global memory into the other
// SMs' local memory while its other warps store, add and load there and miss
// in the L1 (kernel.cpp). An SM's L2 replies then wait for the network between
// the SMs, whose far end is an SM in the same state; if anything on that way
// ever waited for an L2 reply, the run would stand still.
//
// A device it does not fit skips a run without options and fails any other.
//
//   -k K   blocks of the cluster, one per SM (default 4)
//   -w W   warps per block, the first one copies (default 4)
//   -c C   copies per block, a multiple of K - 1 (default 48)
//   -i I   rounds of the other warps, a multiple of K - 1 (default 24)
//
// Checked: every byte of every local memory (tiles, untouched bytes, last
// stores), every value read back, and the counters by hand: I rounds of T
// threads per block spread over K - 1 targets give each block I * T adds.
// The copies and the accesses must overlap in time, else nothing was tested.

#include <vortex2.h>
#include <dxa.h>
#include <VX_types.h>
#include "common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n",          \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

static vx_buffer_h upload(vx_device_h dev, vx_queue_h q, const std::vector<uint32_t>& v, uint64_t* addr) {
  vx_buffer_h buf = nullptr;
  CHECK(vx_buffer_create(dev, v.size() * 4, VX_MEM_READ_WRITE, &buf));
  CHECK(vx_enqueue_write(q, buf, 0, v.data(), v.size() * 4, 0, nullptr, nullptr));
  CHECK(vx_buffer_address(buf, addr));
  return buf;
}

int main(int argc, char** argv) {
  uint32_t k = 4, warps = 4, copies = 48, iters = 24;
  for (int c; (c = getopt(argc, argv, "k:w:c:i:")) != -1;) {
    const uint32_t v = optarg ? (uint32_t)std::strtoul(optarg, nullptr, 10) : 0;
    switch (c) {
    case 'k': k = v; break;
    case 'w': warps = v; break;
    case 'c': copies = v; break;
    case 'i': iters = v; break;
    default: return 1;
    }
  }
  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t cores = 0, nw = 0, nt = 0, lmem = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem));

  cross_arg_t a = {};
  a.k        = k;
  a.threads  = warps * (uint32_t)nt;
  a.copies   = copies;
  a.iters    = iters;
  a.lm_tiles = (LM_WORDS + k * a.threads * 4 + 127) / 128 * 128;
  a.lm_bytes = a.lm_tiles + k * SLOTS * TILE_STRIDE;
  std::printf("dlmem_cross: %u SMs, %u warps x %u threads, %u copies of %u bytes and %u rounds each, %u bytes of local memory\n",
              k, warps, (uint32_t)nt, copies, TILE_ELEMS * 4, iters, a.lm_bytes);
  if (k < 2 || k > MAX_RANKS || k > cores || warps < 2 || warps > nw || copies == 0 || copies % (k - 1) || iters == 0
      || iters % (k - 1) || copies / (k - 1) < SLOTS || a.lm_bytes > lmem || (uint64_t)copies * TILE_ELEMS * 4 >= (1u << 20)) {
    std::printf(argc > 1 ? "Error: the run does not fit\nFAILED!\n" : "SKIPPED: the run does not fit this device\nPASSED!\n");
    return argc > 1;
  }

  std::vector<uint32_t> src(k * SLOTS * TILE_ELEMS), glob((size_t)k * a.threads * iters * LINE_WORDS);
  for (uint32_t i = 0; i < src.size(); ++i)
    src[i] = src_word(i);
  for (uint32_t i = 0; i < glob.size(); ++i)
    glob[i] = glob_word(i);
  std::vector<uint32_t> recs((size_t)k * a.threads * REC_WORDS, 0), dump((size_t)k * a.lm_bytes / 4, 0xDEADBEEFu);
  uint64_t src_addr = 0;
  vx_buffer_h bufs[4];
  bufs[0] = upload(dev, q, src, &src_addr);
  bufs[1] = upload(dev, q, glob, &a.glob_addr);
  bufs[2] = upload(dev, q, recs, &a.rec_addr);
  bufs[3] = upload(dev, q, dump, &a.dump_addr);
  if (vortex::dxa::program_1d(dev, DESC_SLOT, src_addr, (uint32_t)src.size(), TILE_ELEMS, 4) != 0) {
    std::printf("Error: cannot program the descriptor\nFAILED!\n");
    return 1;
  }

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "cross_k", &kernel));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel      = kernel;
  li.args_host   = &a;
  li.args_size   = sizeof(a);
  li.ndim        = 1;
  for (uint32_t d = 0; d < 3; ++d)
    li.grid_dim[d] = li.block_dim[d] = li.cluster_dim[d] = 1;
  li.grid_dim[0]    = k;
  li.block_dim[0]   = a.threads;
  li.cluster_dim[0] = k;
  li.lmem_size      = a.lm_bytes;
  li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
  vx_event_h launch = nullptr, evs[2];
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch));
  CHECK(vx_enqueue_read(q, recs.data(), bufs[2], 0, recs.size() * 4, 1, &launch, &evs[0]));
  CHECK(vx_enqueue_read(q, dump.data(), bufs[3], 0, dump.size() * 4, 1, &launch, &evs[1]));
  for (vx_event_h ev : evs) {
    CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev);
  }
  vx_event_release(launch);

  uint64_t errors = 0;
  const uint32_t accs = a.threads - (uint32_t)nt;   // threads that access
  for (uint32_t r = 0; r < k; ++r) {
    uint32_t wrong = 0, undone = 0, acc_end = 0;
    const uint32_t* rec = &recs[(size_t)r * a.threads * REC_WORDS];
    const uint32_t start = rec[REC_START], copy_end = rec[REC_END] - start;
    for (uint32_t t = 0; t < a.threads; ++t, rec += REC_WORDS) {
      wrong  += rec[REC_ERRS];
      undone += (rec[REC_DONE] != 1);
      if (t >= nt)
        acc_end = std::max(acc_end, rec[REC_END] - start);
    }
    // The block's image.
    std::vector<uint32_t> want(a.lm_bytes / 4);
    for (uint32_t w = 0; w < want.size(); ++w)
      want[w] = canary(r, w);
    for (uint32_t c = 0; c < COUNTERS; ++c)
      want[LM_COUNT / 4 + c] = iters * (accs / COUNTERS);
    for (uint32_t s = 0; s < k; ++s) {
      if (s == r)
        continue;
      for (uint32_t t = (uint32_t)nt; t < a.threads; ++t) {
        for (uint32_t i = 0; i < iters; ++i) {
          if (target(s, i, k) == r)
            want[LM_WORDS / 4 + s * a.threads + t] = word_val(s, t, i);
        }
      }
      for (uint32_t n = s * SLOTS; n < (s + 1) * SLOTS; ++n) {
        for (uint32_t e = 0; e < TILE_ELEMS; ++e)
          want[(a.lm_tiles + n * TILE_STRIDE + TILE_SHIFT) / 4 + e] = src_word(n * TILE_ELEMS + e);
      }
    }
    uint32_t bad = 0;
    const uint32_t* got = &dump[(size_t)r * a.lm_bytes / 4];
    for (uint32_t w = 2; w < want.size(); ++w) {      // the mbarrier's phase is judged by the wait
      if (got[w] != want[w] && bad++ < 4)
        std::printf("*** SM %u byte %u: %#010x, expected %#010x\n", r, w * 4, got[w], want[w]);
    }
    const bool apart = 4 * std::min(copy_end, acc_end) < std::max(copy_end, acc_end);
    std::printf("SM %u: copies %u cycles (%.1f B/cycle arrive), accesses %u cycles, %u wrong values read, %u wrong words left, %u threads unfinished\n",
                r, copy_end, (double)copies * TILE_ELEMS * 4 / copy_end, acc_end, wrong, bad, undone);
    if (apart)
      std::printf("*** SM %u: copies and accesses did not run side by side\n", r);
    errors += wrong + bad + undone + apart;
  }
  if (accs % COUNTERS) {
    std::printf("*** the threads must be a multiple of %u\n", COUNTERS);
    ++errors;
  }

  for (vx_buffer_h b : bufs)
    vx_buffer_release(b);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  std::printf(errors ? "Found %lu errors!\nFAILED!\n" : "PASSED!\n", (unsigned long)errors);
  return errors != 0;
}
