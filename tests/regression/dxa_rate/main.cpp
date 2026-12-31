// The rate at which the copy engine loads lines of the L2 into shared memory: bytes per
// cycle of each SM, by its own clock. With one copy at a time it is a copy's time.
// A device it cannot run on prints SKIPPED when the run was launched without options, and
// fails otherwise.
#include <vortex2.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>
#include "common.h"

#define CHECK(expr)                                                                     \
  do {                                                                                  \
    vx_result_t _r = (expr);                                                            \
    if (_r != VX_SUCCESS) {                                                             \
      std::printf("*** %s:%d: %s failed: %s\n", __FILE__, __LINE__, #expr,             \
                  vx_result_string(_r));                                                \
      std::exit(-1);                                                                    \
    }                                                                                   \
  } while (0)

int main(int argc, char** argv) {
  const bool requested = argc > 1;
  rate_arg_t arg = {};
  uint32_t sms = 0, kb = 64;
  double least = 0, share = 0;
  arg.warps = 4;
  arg.depth = 4;
  arg.bytes = 4096;
  arg.passes = 2;
  arg.among = ~0u;
  arg.starts = 1;
  int c;
  while ((c = getopt(argc, argv, "s:n:w:d:b:c:C:k:r:R:m:a:o:G:g:xh")) != -1) {
    switch (c) {
    case 's': sms = atoi(optarg); break;
    case 'n': arg.among = strtoul(optarg, nullptr, 0); break;
    case 'w': arg.warps = atoi(optarg); break;
    case 'd': arg.depth = atoi(optarg); break;
    case 'b': arg.bytes = atoi(optarg); break;
    case 'c': arg.piece = atoi(optarg); break;
    case 'C': arg.piece0 = atoi(optarg); break;
    case 'R': arg.passes0 = atoi(optarg); break;
    case 'x': arg.relaxed = 1; break;
    case 'k': kb = atoi(optarg); break;
    case 'r': arg.passes = atoi(optarg); break;
    case 'm': least = atof(optarg); break;
    case 'a': share = atof(optarg); arg.alone = 1; break;
    case 'o': arg.skew = atoi(optarg); break;
    case 'G': arg.starts = atoi(optarg); break;
    case 'g': arg.late = atoi(optarg); break;
    default:
      std::printf("usage: %s [-s SMs, 0 = all] [-n mask of the SMs, by their number in the GPU, that run together] [-w issuing warps] [-d barrier phases under way per warp] [-b bytes per phase]\n"
                  "  [-c bytes per copy, 0 = the whole phase] [-x relaxed arrives] [-k KB per SM and pass] [-r timed passes] [-m least B/cycle of every SM]\n"
                  "  [-a share: each SM alone first, then all; every SM keeps at least this share of its rate alone]\n"
                  "  [-o bytes by which SM 0's sources miss the rows] [-C bytes per copy of SM 0] [-R timed passes of SM 0]\n"
                  "  [-G rounds of all SMs together, each judged by itself] [-g cycles by which the SMs after SM 0 start later in each of them than in the one before]\n", argv[0]);
      return -1;
    }
  }

  if (arg.piece == 0)
    arg.piece = arg.bytes;
  if (arg.piece0 == 0)
    arg.piece0 = arg.piece;
  if (arg.passes0 == 0)
    arg.passes0 = arg.passes;

  vx_device_h dev;
  vx_queue_h q;
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  CHECK(vx_device_open(0, &dev));
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t nt = 0, nw = 0, nc = 0, lmem = 0, isa = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &nc));
  CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem));
  CHECK(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa));
  const uint64_t need = VX_ISA_EXT_DLMEM | VX_ISA_STD_A | VX_ISA_EXT_DXA;
  const char* skip = nullptr;
  if ((isa & need) != need)
    skip = "the device needs DLMEM, the A extension and the DXA";
  else if ((isa & (VX_ISA_EXT_L2CACHE | VX_ISA_EXT_L3CACHE)) == 0)
    skip = "the SMs count their rounds with global atomics, which need an L2 or L3";
  else if (!requested && (arg.warps > nw || data_off(arg.warps, arg.depth) + (uint64_t)arg.warps * arg.depth * arg.bytes > lmem))
    skip = "the device has too few warps or too little local memory";
  if (skip) {
    std::printf("%s: %s\n", requested ? "Error" : "SKIPPED", skip);
    vx_queue_release(q);
    vx_device_release(dev);
    std::printf(requested ? "FAILED!\n" : "PASSED!\n");
    return requested ? 1 : 0;
  }
  if (sms == 0)
    sms = (uint32_t)nc;
  if (arg.warps < 1 || arg.warps > MAX_WARPS || arg.warps > nw || arg.depth < 1 || arg.depth > MAX_DEPTH
   || arg.bytes < 16 || (arg.skew % 16) != 0 || (arg.piece % 16) != 0 || arg.piece == 0 || (arg.bytes % arg.piece) != 0 || (arg.piece0 % 16) != 0 || (arg.bytes % arg.piece0) != 0 || arg.passes < 1 || arg.starts < 1 || sms > nc) {
    std::printf("*** bad arguments\n");
    return -1;
  }
  const uint32_t places = arg.warps * arg.depth;
  const uint64_t lm_bytes = data_off(arg.warps, arg.depth) + (uint64_t)places * arg.bytes;
  arg.copies = (kb * 1024 / (places * arg.bytes)) * arg.depth;
  if (arg.copies == 0 || lm_bytes > lmem) {
    std::printf("*** %u places of %u B: they need %u B of local memory (it has %u) and a pass of -k %u KB must fill each once\n",
                places, arg.bytes, (uint32_t)lm_bytes, (uint32_t)lmem, kb);
    return -1;
  }

  const uint64_t pass_bytes = (uint64_t)arg.warps * arg.copies * arg.bytes;
  const uint32_t together = arg.alone ? sms : 0, rounds = together + arg.starts;
  std::vector<uint32_t> src((sms * pass_bytes + arg.skew) / 4), err(sms * arg.warps * nt, ~0u);
  std::vector<uint64_t> times(2 * sms * rounds);
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = src_word((uint32_t)i);
  vx_buffer_h sbuf, tbuf, ebuf, cbuf;
  std::vector<uint32_t> turn(sms + 1);
  CHECK(vx_buffer_create(dev, src.size() * 4, VX_MEM_READ, &sbuf));
  CHECK(vx_buffer_create(dev, times.size() * 8, VX_MEM_READ_WRITE, &tbuf));
  CHECK(vx_buffer_create(dev, err.size() * 4, VX_MEM_READ_WRITE, &ebuf));
  CHECK(vx_buffer_address(sbuf, &arg.src_addr));
  CHECK(vx_buffer_address(tbuf, &arg.time_addr));
  CHECK(vx_buffer_address(ebuf, &arg.err_addr));
  CHECK(vx_buffer_create(dev, (sms + 1) * 4, VX_MEM_READ_WRITE, &cbuf));
  CHECK(vx_buffer_address(cbuf, &arg.turn_addr));
  CHECK(vx_enqueue_write(q, cbuf, 0, turn.data(), turn.size() * 4, 0, nullptr, nullptr));
  CHECK(vx_enqueue_write(q, sbuf, 0, src.data(), src.size() * 4, 0, nullptr, nullptr));

  vx_module_h mod;
  vx_kernel_h kernel;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "rate_k", &kernel));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = sms;
  li.grid_dim[1] = li.grid_dim[2] = 1;
  li.block_dim[0] = arg.warps * (uint32_t)nt;
  li.block_dim[1] = li.block_dim[2] = 1;
  li.lmem_size = (uint32_t)lm_bytes;
  li.cluster_dim[0] = li.cluster_dim[1] = li.cluster_dim[2] = 1;
  li.cluster_policy = VX_CLUSTER_POLICY_DEFAULT;
  vx_event_h ev = nullptr, eev = nullptr, tev = nullptr, cev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
  CHECK(vx_enqueue_read(q, err.data(), ebuf, 0, err.size() * 4, 1, &ev, &eev));
  CHECK(vx_enqueue_read(q, times.data(), tbuf, 0, times.size() * 8, 1, &ev, &tev));
  CHECK(vx_enqueue_read(q, turn.data(), cbuf, 0, turn.size() * 4, 1, &ev, &cev));
  CHECK(vx_event_wait_value(cev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(cev);
  CHECK(vx_event_wait_value(eev, 1, VX_TIMEOUT_INFINITE));
  CHECK(vx_event_wait_value(tev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(tev);
  vx_event_release(eev);
  vx_event_release(ev);

  int errors = 0;
  for (size_t t = 0; t < err.size(); ++t) {
    if (err[t]) {
      std::printf("*** thread %zu: %u loaded words are wrong\n", t, err[t]);
      ++errors;
    }
  }
  for (uint32_t round = together; round < rounds; ++round) {
    if (arg.starts > 1)
      std::printf("START %u: the SMs after SM 0 are %u cycles late\n", round - together, (round - together) * arg.late);
    double sum = 0;
    uint32_t ran = 0;
    const uint64_t* spans = &times[2 * sms * round];
    for (uint32_t s = 0; s < sms; ++s) {
      const uint32_t passes = s == 0 ? arg.passes0 : arg.passes, per_warp = arg.copies * passes;
      if (!(arg.among >> turn[1 + s] & 1))
        continue;
      ++ran;
      const uint64_t cycles = spans[2 * s + 1] - spans[2 * s];
      const double rate = (double)pass_bytes * passes / cycles;
      sum += rate;
      std::printf("RATE sm=%u core=%u warps=%u depth=%u bytes=%u copy=%u relaxed=%u phases=%u cycles=%llu B/cycle=%.2f cycles/phase=%.1f\n", s, turn[1 + s], arg.warps,
                  arg.depth, arg.bytes, s == 0 ? arg.piece0 : arg.piece, arg.relaxed, per_warp * arg.warps, (unsigned long long)cycles, rate,
                  (double)cycles / ((double)per_warp * arg.warps));
      if (rate < least) {
        std::printf("*** SM %u loads %.2f B/cycle, at least %.2f are asked for\n", s, rate, least);
        ++errors;
      }
      if (arg.alone) {
        const uint64_t* own = &times[2 * (s * sms + s)];
        const double alone = (double)pass_bytes * passes / (own[1] - own[0]);
        std::printf("RATE sm=%u alone=%.2f share=%.3f\n", s, alone, rate / alone);
        if (rate < share * alone) {
          std::printf("*** SM %u keeps %.3f of its rate alone, at least %.3f are asked for\n", s, rate / alone, share);
          ++errors;
        }
      }
    }
    std::printf("RATE all sms=%u B/cycle=%.2f\n", ran, sum);
    if (arg.among != ~0u && ran != (uint32_t)__builtin_popcount(arg.among)) {
      std::printf("*** only %u of the SMs in the mask got a block\n", ran);
      ++errors;
    }
  }

  vx_buffer_release(cbuf);
  vx_buffer_release(ebuf);
  vx_buffer_release(tbuf);
  vx_buffer_release(sbuf);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  if (errors) {
    std::printf("FAILED!\n");
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
