// release_order: a release must not pass an older access of its warp. Two
// blocks on two SMs; the producer does one access to DATA and then releases, by
// amoswap.d.rl or an mbarrier arrive, 0 to 8 instructions later (kernel.cpp).
// Expected values follow from release consistency alone: a consumer that saw
// the release of round r reads r, and a load before the release of round r
// reads r - 1.
//
//   -a own|peer|glob   DATA only in the producer's shared memory, the other
//                      SM's, or global memory (default: all three)
//   -a split           instead: a warp sync, a barrier and an exit behind loads
//                      whose packets are answered far apart (split_k)
//   -n N               rounds per case (default 126: twice every spacing)
//   -q                 no noise from the other warps
//
// Global data is checked by a warp of the producer's SM only: these releases
// have CTA scope, and the L1s of two SMs are not coherent.

#include <vortex2.h>
#include <VX_types.h>
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

namespace {

const char* kernel_file = "kernel.vxbin";
const char* const kOp[]  = {"store", "atomic", "load", "bulk"};
const char* const kAt[]  = {"own", "peer", "glob"};
const char* const kRel[] = {"rl", "arrive"};
const char* const kTo[]  = {"warp", "sm"};

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n",          \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

// A wait that left a load open would show the rest of its time afterwards. The
// limit is half of the shortest time the loads take with nothing in between.
int split(vx_device_h dev, vx_queue_h q, vx_module_h mod) {
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_get_kernel(mod, "split_k", &kernel));
  std::vector<uint64_t> cold(SPLIT_BYTES / 8);
  for (size_t i = 0; i < cold.size(); ++i)
    cold[i] = SPLIT_WORD(i);
  std::vector<uint32_t> out(SPLIT_BLOCKS * SPLIT_WARPS * OUT_WORDS, 0);
  vx_buffer_h cold_buf = nullptr, out_buf = nullptr;
  rel_arg_t arg = {};
  CHECK(vx_buffer_create(dev, SPLIT_BYTES, VX_MEM_READ_WRITE | VX_MEM_PHYS, &cold_buf));
  CHECK(vx_buffer_address(cold_buf, &arg.data_addr));
  CHECK(vx_buffer_create(dev, out.size() * 4, VX_MEM_READ_WRITE, &out_buf));
  CHECK(vx_buffer_address(out_buf, &arg.out_addr));
  vx_event_h w[2] = {}, ev_l = nullptr, ev_r = nullptr;
  CHECK(vx_enqueue_write(q, cold_buf, 0, cold.data(), SPLIT_BYTES, 0, nullptr, &w[0]));
  CHECK(vx_enqueue_write(q, out_buf, 0, out.data(), out.size() * 4, 0, nullptr, &w[1]));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel      = kernel;
  li.args_host   = &arg;
  li.args_size   = sizeof(arg);
  li.ndim        = 1;
  li.grid_dim[0] = SPLIT_BLOCKS;
  li.grid_dim[1] = li.grid_dim[2] = 1;
  li.block_dim[0] = SPLIT_WARPS * NT;
  li.block_dim[1] = li.block_dim[2] = 1;
  li.lmem_size    = SPLIT_WARPS * NT * sizeof(uint64_t);
  CHECK(vx_enqueue_launch(q, &li, 2, w, &ev_l));
  CHECK(vx_enqueue_read(q, out.data(), out_buf, 0, out.size() * 4, 1, &ev_l, &ev_r));
  CHECK(vx_event_wait_value(ev_r, 1, VX_TIMEOUT_INFINITE));
  uint32_t ran = 0, val = 0, reg = 0, none = ~0u, wsync = 0, bar = 0;
  for (size_t i = 0; i < out.size(); i += OUT_WORDS) {
    ran += out[i + SP_RAN];
    val += out[i + SP_VAL];
    reg += out[i + SP_REG];
    none  = std::min(none, out[i + SP_NONE]);
    wsync = std::max(wsync, out[i + SP_WSYNC]);
    bar   = std::max(bar, out[i + SP_BAR]);
  }
  const bool bad_run = ran != SPLIT_BLOCKS * SPLIT_WARPS * NT || none < 100;
  const bool bad_w = wsync >= none / 2, bad_b = bar >= none / 2;
  std::printf("%s split loads: %u lanes ran, %u wrong values, the loads take at least %u cycles\n",
              (bad_run || val) ? "BAD " : "ok  ", ran, val, none);
  std::printf("%s split loads, then a warp sync: values ready at most %u cycles after it\n", bad_w ? "BAD " : "ok  ", wsync);
  std::printf("%s split loads, then a barrier  : values ready at most %u cycles after it\n", bad_b ? "BAD " : "ok  ", bar);
  std::printf("%s split loads, then an exit    : %u registers of the next block changed\n", reg ? "BAD " : "ok  ", reg);
  vx_event_release(w[0]); vx_event_release(w[1]); vx_event_release(ev_l); vx_event_release(ev_r);
  vx_buffer_release(cold_buf);
  vx_buffer_release(out_buf);
  vx_kernel_release(kernel);
  return (bad_run || val) + bad_w + bad_b + (reg != 0);
}

}  // namespace

int main(int argc, char** argv) {
  uint32_t rounds = 2 * GAPS * LEADS, noise = 1;
  int only = -1, c;
  bool splits = false;
  while ((c = getopt(argc, argv, "a:n:q")) != -1) {
    bool ok = true;
    if (c == 'a') {
      for (uint32_t i = 0; i < NUM_AT; ++i)
        if (!std::strcmp(optarg, kAt[i]))
          only = (int)i;
      splits = !std::strcmp(optarg, "split");
      ok = splits || (only >= 0);
    } else if (c == 'n') {
      rounds = (uint32_t)std::strtoul(optarg, nullptr, 10);
      ok = (rounds != 0);
    } else if (c == 'q') {
      noise = 0;
    } else {
      ok = false;
    }
    if (!ok) {
      std::printf("Usage: [-a own|peer|glob|split] [-n rounds] [-q]\n");
      return 1;
    }
  }

  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));

  uint64_t nt = 0, nw = 0, max_cluster = 0, isa = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS,       &nt));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS,         &nw));
  CHECK(vx_device_query(dev, VX_CAPS_DLMEM_MAX_CLUSTER, &max_cluster));
  CHECK(vx_device_query(dev, VX_CAPS_ISA_FLAGS,         &isa));
  if (nt != NT || nw < (splits ? SPLIT_WARPS : 4) || max_cluster < 2 || !(isa & VX_ISA_STD_A) || !(isa & VX_ISA_EXT_DXA)) {
    std::printf("Error: needs 32 threads, 4 warps, two cores with DLMEM, A and DXA\nFAILED!\n");
    return 1;
  }

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  if (splits) {
    const int bad = split(dev, q, mod);
    vx_module_release(mod);
    vx_queue_release(q);
    vx_device_release(dev);
    std::printf("release_order: 4 cases, %d bad\n%s\n", bad, bad ? "FAILED!" : "PASSED!");
    return bad ? 1 : 0;
  }
  CHECK(vx_module_get_kernel(mod, "main", &kernel));

  std::vector<uint64_t> zero(NT, 0);   // only DATA itself needs a known start
  vx_buffer_h data_buf = nullptr;
  uint64_t data_addr = 0;
  CHECK(vx_buffer_create(dev, DATA_BYTES, VX_MEM_READ_WRITE | VX_MEM_PHYS, &data_buf));
  CHECK(vx_buffer_address(data_buf, &data_addr));

  const uint64_t out_bytes = 2 * NT * OUT_WORDS * sizeof(uint32_t);
  uint32_t cases = 0, bad = 0;
  for (uint32_t at = 0; at < NUM_AT; ++at)
  for (uint32_t op = 0; op < NUM_OPS; ++op)
  for (uint32_t to = 0; to < NUM_TO; ++to)
  for (uint32_t rel = 0; rel < NUM_REL; ++rel) {
    if ((only >= 0 && at != (uint32_t)only) || (op == OP_BULK && at != AT_GLOB) || (at == AT_GLOB && to == TO_SM))
      continue;
    std::vector<uint32_t> out(out_bytes / sizeof(uint32_t), 0);
    vx_buffer_h out_buf = nullptr;
    rel_arg_t arg = {};
    CHECK(vx_buffer_create(dev, out_bytes, VX_MEM_READ_WRITE, &out_buf));
    CHECK(vx_buffer_address(out_buf, &arg.out_addr));
    vx_event_h ev_a = nullptr, ev_b = nullptr, ev_l = nullptr, ev_r = nullptr;
    CHECK(vx_enqueue_write(q, out_buf, 0, out.data(), out_bytes, 0, nullptr, &ev_a));
    CHECK(vx_enqueue_write(q, data_buf, 0, zero.data(), NT * sizeof(uint64_t), 1, &ev_a, &ev_b));
    arg.data_addr = data_addr;
    arg.op = op; arg.at = at; arg.rel = rel; arg.to = to;
    arg.rounds = rounds;
    arg.noise  = noise;

    vx_launch_info_t li = {};
    li.struct_size = sizeof(li);
    li.kernel      = kernel;
    li.args_host   = &arg;
    li.args_size   = sizeof(arg);
    li.ndim        = 1;
    li.grid_dim[0] = 2;
    li.grid_dim[1] = li.grid_dim[2] = 1;
    li.block_dim[0] = (uint32_t)(nw < 8 ? nw : 8) * NT;
    li.block_dim[1] = li.block_dim[2] = 1;
    li.lmem_size    = LM_WORDS * sizeof(uint64_t);
    li.cluster_dim[0] = 2;
    li.cluster_dim[1] = li.cluster_dim[2] = 1;
    li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
    CHECK(vx_enqueue_launch(q, &li, 1, &ev_b, &ev_l));
    CHECK(vx_enqueue_read(q, out.data(), out_buf, 0, out_bytes, 1, &ev_l, &ev_r));
    CHECK(vx_event_wait_value(ev_r, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(ev_a); vx_event_release(ev_b); vx_event_release(ev_l); vx_event_release(ev_r);
    vx_buffer_release(out_buf);

    uint32_t ran = 0, errs = 0, late = 0, round = 0, got = 0;
    for (uint32_t i = 0; i < 2 * NT; ++i) {
      const uint32_t* o = &out[i * OUT_WORDS];
      ran += o[OUT_RAN];
      late += o[OUT_LATE];
      if (o[OUT_ERRS] && !errs) {
        round = o[OUT_ROUND];
        got = o[OUT_GOT];
      }
      errs += o[OUT_ERRS];
    }
    const bool two = out[OUT_CORE] != out[NT * OUT_WORDS + OUT_CORE];
    const bool ok = ran == 2 * NT && !errs && !late && two == (to == TO_SM);
    std::printf("%s %-6s at %-4s then %-6s seen by another %-4s: %u of %u wrong, %u late, %u cycles a round, noise %u %u",
                ok ? "ok  " : "BAD ", kOp[op], kAt[at], kRel[rel], kTo[to], errs, rounds * NT, late,
                out[OUT_CYCLES] / rounds, out[OUT_NOISE], out[NT * OUT_WORDS + OUT_NOISE]);
    if (errs)
      std::printf(", first in round %u (gap %u, lead %u): %u", round, (round / LEADS) % GAPS, round % LEADS, got);
    std::printf("\n");
    std::fflush(stdout);
    ++cases;
    bad += !ok;
  }

  vx_buffer_release(data_buf);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  std::printf("release_order: %u cases, %u bad\n%s\n", cases, bad, (bad || !cases) ? "FAILED!" : "PASSED!");
  return (bad || !cases) ? 1 : 0;
}
