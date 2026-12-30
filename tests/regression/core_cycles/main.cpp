// core_cycles: a core's cycle counter counts while one of its warps is active or
// an instruction is open, and stands still otherwise.
//  - copy launches leave the last cache level full of dirty lines; its write-back
//    after the launch, at best one line per cycle and memory channel, must not
//    show in the counter of the next launch. The copied data is checked, too.
//  - a launch whose blocks end apart: a core that ended early does not count.
//  - a core whose warps all wait for a block on another core does count.

#include <vortex2.h>
#include <VX_types.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>
#include "common.h"

#define CHECK(x)                                                         \
  do {                                                                   \
    vx_result_t r_ = (x);                                                \
    if (r_ != VX_SUCCESS) {                                              \
      std::printf("Error: '%s' returned %d\nFAILED!\n", #x, (int)r_);    \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)

// The end of the last instructions of one launch and the start-up code of the next.
// The write-back of a full 1-MB L2 takes 13,000 cycles or more (4 SMs: one channel
// of 80 B per cycle at its peak). With a small L2 that thrashes, a core's last stores
// wait behind every open miss of the others, so -g gives a wider limit there, below
// the kSpin cycles by which a core that ended early would be off.
static uint64_t kGap = 8000;
static const uint32_t kSpin = 20000;

static int errors = 0;

int main(int argc, char** argv) {
  uint32_t lines = 40;
  for (int c; (c = getopt(argc, argv, "n:g:")) != -1;) {
    if (c == 'n')
      lines = std::atoi(optarg);
    else if (c == 'g')
      kGap = std::atoi(optarg);
    else
      return 1;
  }
  vx_device_h dev = nullptr;
  CHECK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority    = VX_QUEUE_PRIORITY_NORMAL;
  vx_queue_h q = nullptr;
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t nt = 0, nw = 0, nc = 0, ngpc = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &nc));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CLUSTERS, &ngpc));
  // a cluster of thread blocks stays within one hardware cluster
  const uint64_t k = std::min<uint64_t>(nc / ngpc, VX_CLUSTER_MAX_PORTABLE);

  const uint64_t words = nc * nw * nt * lines * (LINE_BYTES / 8);
  std::vector<uint64_t> init(words), got(words);
  for (uint64_t i = 0; i < words; ++i)
    init[i] = i * 0x9e3779b97f4a7c15ull;
  std::vector<rec_t> rec(nc * nw);
  vx_buffer_h buf[2], rbuf;
  uint64_t addr[2], raddr;
  for (int b = 0; b < 2; ++b) {
    CHECK(vx_buffer_create(dev, words * 8, VX_MEM_READ_WRITE, &buf[b]));
    CHECK(vx_buffer_address(buf[b], &addr[b]));
    CHECK(vx_enqueue_write(q, buf[b], 0, init.data(), words * 8, 0, nullptr, nullptr));
  }
  CHECK(vx_buffer_create(dev, rec.size() * sizeof(rec_t), VX_MEM_READ_WRITE, &rbuf));
  CHECK(vx_buffer_address(rbuf, &raddr));

  vx_module_h mod = nullptr;
  vx_kernel_h copy = nullptr, wait = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "copy_k", &copy));
  CHECK(vx_module_get_kernel(mod, "wait_k", &wait));

  struct { const char* name; uint32_t lines, spin; bool wait; } const L[] = {
    {"empty", 0, 0, false}, {"copy there", lines, 0, false}, {"copy back", lines, 0, false},
    {"ends apart", 0, kSpin, false}, {"after it", 0, 0, false}, {"one works", 0, kSpin, true}};
  std::vector<uint64_t> last(nc, 0);
  std::vector<uint64_t> want[2] = {init, init};
  int copies = 0;
  for (auto& l : L) {
    if (l.wait && k < 2)
      continue;
    const int from = copies & 1;
    arg_t arg = {(uint32_t)nt, (uint32_t)nc, l.lines, l.spin, 0x100u + copies, addr[from], addr[!from], raddr};
    if (l.lines) {
      for (uint64_t n = 0; n < words / 8; ++n)
        want[!from][n * 8 + (n & 7)] = want[from][n * 8 + (n & 7)] + arg.key;
      ++copies;
    }
    std::fill(rec.begin(), rec.end(), rec_t{});
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = l.wait ? wait : copy;
    li.args_host    = &arg;
    li.args_size    = sizeof(arg);
    li.ndim         = 1;
    li.grid_dim[0]  = nc;
    li.block_dim[0] = nw * nt;
    li.grid_dim[1]  = li.grid_dim[2] = li.block_dim[1] = li.block_dim[2] = 1;
    if (l.wait) {
      li.cluster_dim[0] = k;
      li.cluster_dim[1] = li.cluster_dim[2] = 1;
      li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
    }
    vx_event_h wr = nullptr, run = nullptr, rd = nullptr;
    CHECK(vx_enqueue_write(q, rbuf, 0, rec.data(), rec.size() * sizeof(rec_t), 0, nullptr, &wr));
    CHECK(vx_enqueue_launch(q, &li, 1, &wr, &run));
    CHECK(vx_enqueue_read(q, rec.data(), rbuf, 0, rec.size() * sizeof(rec_t), 1, &run, &rd));
    CHECK(vx_event_wait_value(rd, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(wr);
    vx_event_release(run);
    vx_event_release(rd);

    std::vector<uint64_t> first(nc, ~0ull), end(nc, 0), least(nc, ~0ull);
    for (auto& r : rec) {
      if (r.core == 0 || r.core > nc) {
        std::printf("*** %s: no record of a warp\n", l.name);
        ++errors;
        continue;
      }
      const uint64_t c = r.core - 1;
      first[c] = std::min(first[c], r.start);
      end[c]   = std::max(end[c], r.end);
      least[c] = std::min(least[c], r.end - r.start);
    }
    for (uint64_t c = 0; c < nc; ++c) {
      if (end[c] == 0) {
        std::printf("*** %s: core %lu got no block\n", l.name, (unsigned long)c);
        ++errors;
        continue;
      }
      const uint64_t gap = first[c] - last[c];
      std::printf("%-10s core %lu: %lu cycles after the last launch, runs %lu\n", l.name,
                  (unsigned long)c, (unsigned long)gap, (unsigned long)(end[c] - first[c]));
      if (first[c] <= last[c] || gap > kGap) {
        std::printf("*** the counter ran without a warp, or went back\n");
        ++errors;
      }
      if (l.wait && (least[c] < l.spin || least[c] > l.spin + kGap)) {
        std::printf("*** a waiting core counted %lu cycles of %u\n", (unsigned long)least[c], l.spin);
        ++errors;
      }
      last[c] = end[c];
    }
  }

  for (int b = 0; b < 2; ++b) {
    vx_event_h rd = nullptr;
    CHECK(vx_enqueue_read(q, got.data(), buf[b], 0, words * 8, 0, nullptr, &rd));
    CHECK(vx_event_wait_value(rd, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(rd);
    int bad = 0;
    for (uint64_t i = 0; i < words; ++i)
      bad += (got[i] != want[b][i]);
    if (bad)
      std::printf("*** buffer %d: %d wrong words\n", b, bad);
    errors += bad;
  }
  std::printf("core_cycles: %lu lines per copy, %d errors\n", (unsigned long)(words / 8), errors);

  vx_kernel_release(copy);
  vx_kernel_release(wait);
  vx_module_release(mod);
  vx_buffer_release(buf[0]);
  vx_buffer_release(buf[1]);
  vx_buffer_release(rbuf);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  std::printf(errors ? "FAILED!\n" : "PASSED!\n");
  return errors ? 1 : 0;
}
