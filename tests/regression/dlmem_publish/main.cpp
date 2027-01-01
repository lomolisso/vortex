// dlmem_publish: global memory written by one SM and announced to another over
// the SM-to-SM network (see kernel.cpp).
//
//   -w stores|bulk   how the writer writes the block (default stores)
//   -s mbar|copy     the signal: an arrive on the reader's mbarrier (default), or a
//                    bulk copy whose arrival completes it
//   -m pair|exit|cost|hold
//                    pair (default); exit: many blocks, a trap right behind a
//                    cluster fence and another fence as the last instruction; cost: the cycles of a
//                    fence; hold: how long an exit that waits for its last
//                    store into another SM holds up the other warps of its SM
//   -n N             rounds, half with the release and half without (default 32)
//   -b N             bytes per round (default 2048)
//   -u               do not ask for an old word in the rounds without release
//
// With the release no old word may be read. Without it at least one must be:
// otherwise the signal never came before the data and the run proves nothing.

#include <vortex2.h>
#include <VX_types.h>
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

const char* kernel_file = "kernel.vxbin";
std::string kernel_name;   // empty: the pair kernel of the two kinds
uint32_t write_kind = WRITE_STORES;
uint32_t signal_kind = SIGNAL_MBAR;
uint32_t rounds = 32;
uint32_t bytes = 2048;
bool need_control = true;

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n",          \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

[[noreturn]] void usage() {
  std::printf("Usage: [-w stores|bulk] [-s mbar|copy] [-m pair|exit|cost|hold] [-n rounds] [-b bytes] [-u]\n");
  std::exit(-1);
}

uint32_t pick(const char* s, const char* a, const char* b) {
  if (std::strcmp(s, a) == 0)
    return 0;
  if (std::strcmp(s, b) == 0)
    return 1;
  usage();
}

void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "w:s:m:n:b:uh")) != -1) {
    switch (c) {
      case 'w': write_kind = pick(optarg, "stores", "bulk"); break;
      case 's': signal_kind = pick(optarg, "mbar", "copy"); break;
      case 'm':
        if (std::strcmp(optarg, "pair") == 0) {
          kernel_name.clear();
        } else if (std::strcmp(optarg, "hold") == 0) {
          kernel_name = "exit_hold";
        } else {
          kernel_name = pick(optarg, "exit", "cost") ? "fence_cost" : "fence_exit";
        }
        break;
      case 'n': rounds = std::strtoul(optarg, nullptr, 10); break;
      case 'b': bytes = std::strtoul(optarg, nullptr, 10); break;
      case 'u': need_control = false; break;
      default: usage();
    }
  }
  if (optind < argc || rounds < 2 || rounds % 2 != 0 || bytes == 0 || bytes % 1024 != 0)
    usage();
}

}  // namespace

int main(int argc, char** argv) {
  parse_args(argc, argv);
  const bool pair = kernel_name.empty();
  const bool cost = kernel_name == "fence_cost";
  const bool hold = kernel_name == "exit_hold";
  if (pair)
    kernel_name = std::string(write_kind ? "bulk" : "stores") + (signal_kind ? "_copy" : "_mbar");

  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));

  uint64_t nt = 0, nw = 0, cores = 0, max_cluster = 0, lmem = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS,       &nt));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS,         &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES,         &cores));
  CHECK(vx_device_query(dev, VX_CAPS_DLMEM_MAX_CLUSTER, &max_cluster));
  CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE,    &lmem));
  if (pair && (cores < RANKS || max_cluster < RANKS)) {
    std::printf("Error: needs a cluster of 4 on four SMs\nFAILED!\n");
    return 1;
  }

  if (hold && (cores < 2 || max_cluster < 2 || nw < 2)) {
    std::printf("Error: needs a cluster of 2 on two SMs of two warps\nFAILED!\n");
    return 1;
  }

  // hold: four clusters of two blocks, one after the other, of two warps each.
  // exit: blocks of several warps, so many that every warp slot is used several times.
  const uint32_t warps  = (pair || cost) ? 1 : hold ? 2 : std::min<uint32_t>(nw, 4);
  const uint32_t lanes  = (uint32_t)nt * warps;
  const uint32_t blocks = pair ? RANKS : hold ? 8 : cost ? 1 : (uint32_t)(cores * nw * 4 / warps);
  const uint32_t words  = pair ? rounds * bytes / 4 : blocks * lanes;

  std::vector<uint32_t> data(words, 0);
  std::vector<uint32_t> lines(pair ? FLOOD_LINES * 32 : 32, 0);
  std::vector<uint32_t> out(std::max<uint32_t>(blocks * OUT_WORDS, 2 * COST_ITERS), 0);
  vx_buffer_h data_buf = nullptr, out_buf = nullptr, flood_buf = nullptr;
  publish_arg_t arg = {};
  auto upload = [&](std::vector<uint32_t>& h, vx_buffer_h* buf, uint64_t* addr) {
    CHECK(vx_buffer_create(dev, h.size() * 4, VX_MEM_READ_WRITE, buf));
    CHECK(vx_buffer_address(*buf, addr));
    CHECK(vx_enqueue_write(q, *buf, 0, h.data(), h.size() * 4, 0, nullptr, nullptr));
  };
  upload(data, &data_buf, &arg.data_addr);
  upload(out, &out_buf, &arg.out_addr);
  upload(lines, &flood_buf, &arg.flood_addr);
  arg.rounds = rounds;
  arg.bytes  = bytes;

  vx_module_h mod = nullptr;
  vx_kernel_h kernel = nullptr;
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, kernel_name.c_str(), &kernel));

  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &arg;
  li.args_size    = sizeof(arg);
  li.ndim         = 1;
  li.grid_dim[0]  = blocks;
  li.block_dim[0] = lanes;
  for (int d = 1; d < 3; ++d)
    li.grid_dim[d] = li.block_dim[d] = 1;
  if (pair) {
    li.lmem_size      = LM_DATA * 8 + bytes;
    li.cluster_dim[0] = RANKS;
    li.cluster_dim[1] = li.cluster_dim[2] = 1;
    li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
  } else if (hold) {
    li.lmem_size      = lmem / 4 * 3;  // one cluster at a time
    li.cluster_dim[0] = 2;
    li.cluster_dim[1] = li.cluster_dim[2] = 1;
    li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
  }

  vx_event_h ev = nullptr, rd[2] = {};
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
  CHECK(vx_enqueue_read(q, data.data(), data_buf, 0, data.size() * 4, 1, &ev, &rd[0]));
  CHECK(vx_enqueue_read(q, out.data(), out_buf, 0, out.size() * 4, 1, &ev, &rd[1]));
  for (auto& e : rd) {
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  vx_event_release(ev);

  int errors = 0;
  if (cost) {
    for (uint32_t s = 0; s < 2; ++s) {
      std::vector<uint32_t> v;
      for (uint32_t i = 1; i < COST_ITERS; ++i)  // the first one fetches the code
        v.push_back(out[2 * i + s]);
      std::sort(v.begin(), v.end());
      std::printf("dlmem_publish: cluster fence %s, to a usable load: median %u, %u to %u cycles\n",
                  s ? "behind a store" : "alone", v[v.size() / 2], v.front(), v.back());
    }
  } else if (hold) {
    std::printf("dlmem_publish: %u reads of the cycle counter beside a warp that exits take %u cycles, behind its store into its own SM %u, into another SM %u\n",
                HOLD_READS, out[1], out[2], out[3]);
    errors += (out[1] == 0 || out[2] == 0 || out[3] == 0);
  } else if (!pair) {
    for (uint32_t i = 0; i < words; ++i)
      errors += (data[i] != publish_word(i / lanes, i % lanes));
    std::printf("dlmem_publish: %u blocks trapped behind one cluster fence and ended on another, %d wrong words\n", blocks, errors);
  } else {
    for (uint32_t b = 0; b < blocks; ++b) {
      const uint32_t* o = &out[b * OUT_WORDS];
      if (o[OUT_RAN] != 1 || o[OUT_RANK] != b) {
        std::printf("*** block %u: ran %u, rank %u\n", b, o[OUT_RAN], o[OUT_RANK]);
        ++errors;
      }
    }
    for (uint32_t i = 0; i < words; ++i) {
      if (data[i] != publish_word(i / (bytes / 4), i % (bytes / 4)))
        ++errors;
    }
    // Two SMs to a TPC, one TPC to a CPC: the CPC is the core's number halved.
    const uint32_t* o1 = &out[READER * OUT_WORDS];
    const uint32_t cw = out[OUT_CORE], cf = out[FLOODER * OUT_WORDS + OUT_CORE], cr = o1[OUT_CORE];
    if (cw == cf || cw / 2 != cf / 2 || cw / 2 == cr / 2) {
      std::printf("*** writer on core %u, flood on %u, reader on %u: not the placement this test needs\n", cw, cf, cr);
      ++errors;
    }
    std::printf("dlmem_publish: %u rounds of %u bytes by %s, signal by %s, cores %u -> %u\n",
                rounds, bytes, write_kind ? "a bulk store" : "stores", signal_kind ? "a bulk copy" : "an arrive",
                out[OUT_CORE], o1[OUT_CORE]);
    std::printf("dlmem_publish: old words with the release %u, without it %u in %u of %u rounds\n",
                o1[OUT_STALE], o1[OUT_CONTROL], o1[OUT_ROUNDS], rounds / 2);
    if (o1[OUT_STALE] != 0) {
      std::printf("*** the signal passed data that the release should have made visible\n");
      ++errors;
    }
    if (need_control && o1[OUT_ROUNDS] == 0) {
      std::printf("*** without a release the signal never came first: the run proves nothing\n");
      ++errors;
    }
  }

  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_buffer_release(data_buf);
  vx_buffer_release(out_buf);
  vx_buffer_release(flood_buf);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
