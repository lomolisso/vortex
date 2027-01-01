// Launches whose traffic can be counted by hand, for the counters of the memory levels
// (docs/traffic_counters.md). ci/level_tests.py holds the counts that must come out and
// reads the file of the counters; this program only does the work and says which launch
// did what.
#include <algorithm>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include <vx_dram_map.h>
#include <vx_hash.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
  do {                                                          \
    int _ret = _expr;                                           \
    if (0 == _ret)                                              \
      break;                                                    \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);    \
    cleanup();                                                  \
    exit(-1);                                                   \
  } while (false)

static const char* const NAMES[T_KINDS] = {"lds", "sts", "lds_atomic", "load", "load_sector", "store", "store_byte",
                                           "atomic", "sm2sm", "copy", "multicast", "reread", "l2_load", "l2_store", "l2_atomic", "l2_copy", "lds_fence",
                                           "one_slice", "warps"};

vx_device_h device = nullptr;
vx_queue_h  queue = nullptr;
vx_buffer_h gmem = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel = nullptr;

static void cleanup() {
  if (device) {
    if (gmem) vx_buffer_release(gmem);
    if (kernel) vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue) vx_queue_release(queue);
    vx_device_release(device);
  }
}

// The lines of [begin, begin + size) on slice 0, one DRAM channel per slice over the GPU.
static std::vector<uint64_t> lines_of_one_slice(uint64_t begin, uint64_t size) {
  std::vector<uint64_t> list;
  for (uint64_t a = begin; a < begin + size; a += VX_CFG_DRAM_LINE_BYTES) {
    if (vx_dram_channel(vx_hash_place(a), vx_hash_log2(VX_CFG_DRAM_LINE_BYTES), vx_hash_log2(VX_CFG_DRAM_CHANNELS)) == 0)
      list.push_back(a);
  }
  return list;
}

// How evenly the warps of each SM got their instructions.
static void print_warps(uint64_t addr, uint32_t sms, uint32_t warps) {
  std::vector<uint32_t> rounds(sms * warps);
  uint64_t base;
  RT_CHECK(vx_buffer_address(gmem, &base));
  RT_CHECK(vx_enqueue_read(queue, rounds.data(), gmem, addr - base, rounds.size() * 4, 0, nullptr, nullptr));
  RT_CHECK(vx_queue_finish(queue, VX_TIMEOUT_INFINITE));
  double share = 100;
  for (uint32_t s = 0; s < sms; ++s) {
    auto first = rounds.begin() + s * warps, last = first + warps;
    const uint32_t least = *std::min_element(first, last), most = *std::max_element(first, last);
    share = std::min(share, 100.0 * least / most);
    printf("WARPS SM %u instructions per warp: least %u, most %u, each:", s, least * WARPS_LOOP, most * WARPS_LOOP);
    for (auto r = first; r != last; ++r)
      printf(" %u", *r * WARPS_LOOP);
    printf("\n");
  }
  printf("WARPS the least of an SM's warps got %.1f %% of the most\n", share);
}

int main(int argc, char* argv[]) {
  uint32_t lines = 16, passes = 0, copy = 4096;
  std::string only;
  int c;
  while ((c = getopt(argc, argv, "b:n:p:r:h")) != -1) {
    switch (c) {
    case 'b': copy = atoi(optarg); break;
    case 'n': lines = atoi(optarg); break;
    case 'r': passes = atoi(optarg); break;
    case 'p': only = optarg; break;
    default:
      std::cout << "Usage: [-b bytes per copy] [-n lines per warp, a power of two] [-p phase] [-r passes: one launch, for the rate]" << std::endl;
      return c == 'h' ? 0 : -1;
    }
  }
  if (lines < 8 || (lines & (lines - 1))) {
    std::cout << "Error: -n must be a power of two from 8" << std::endl;
    return -1;
  }
  if (lines < 16 && (only.empty() || (only != "copy" && only != "l2_copy" && only != "multicast"))) {
    std::cout << "Error: only the copies take -n 8, the others access 16 rows at a time" << std::endl;
    return -1;
  }
  const bool by_warps = (only == NAMES[T_L2_COPY]);
  if (copy < 128 || copy > (by_warps ? 16384 : 8192) || (copy & (copy - 1))) {
    std::cout << "Error: -b must be a power of two from 128 to 8192, for l2_copy to 16384" << std::endl;
    return -1;
  }

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));
  uint64_t warps, threads, sms, max_cluster;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &sms));
  RT_CHECK(vx_device_query(device, VX_CAPS_DLMEM_MAX_CLUSTER, &max_cluster));
  if (max_cluster < 2 || sms % 2) {
    std::cout << "Error: needs clusters of two SMs" << std::endl;
    cleanup();
    return -1;
  }

  if (by_warps && (warps < COPY_WARPS || warps * lines * threads * 4 < COPY_WARPS * (uint64_t)copy)) {
    std::cout << "Error: l2_copy needs " << COPY_WARPS << " warps and a copy for each of them" << std::endl;
    cleanup();
    return -1;
  }

  // Each launch gets rows that no other launch touches. A launch's rows are contiguous,
  // aligned and a power of two, so every partition is home to an equal share of them.
  const uint64_t rows = sms * warps * lines * threads * 4;
  const uint64_t align = 1 << 20;
  RT_CHECK(vx_buffer_create(device, 4 * rows * T_KINDS + align, VX_MEM_READ_WRITE, &gmem));
  uint64_t next;
  RT_CHECK(vx_buffer_address(gmem, &next));
  next = (next + align - 1) & ~(align - 1);
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));

  std::vector<uint64_t> list;
  uint64_t size = rows;
  if (only == NAMES[T_ONE_SLICE]) {
    // each warp its lines, one for every full set of slices among its rows
    const uint64_t count = sms * warps * (lines / VX_CFG_DRAM_CHANNELS);
    list = lines_of_one_slice(next, rows);
    if (!passes || count == 0 || list.size() < count) {
      std::cout << "Error: one_slice needs -r 1 and rows for " << count << " lines, found " << list.size() << std::endl;
      cleanup();
      return -1;
    }
    list.resize(count);
    size = count * VX_CFG_DRAM_LINE_BYTES;
    uint64_t base;
    RT_CHECK(vx_buffer_address(gmem, &base));
    RT_CHECK(vx_enqueue_write(queue, gmem, next + 2 * rows - base, list.data(), count * sizeof(uint64_t), 0, nullptr, nullptr));
  }

  uint32_t launches = 0;
  for (uint32_t kind = 0; kind < T_KINDS; ++kind) {
    if (only.empty() ? (kind >= T_L2_LOAD) : (only != NAMES[kind]))
      continue;
    // The phases that load a level at full rate have a kernel each.
    if (kernel) {
      vx_kernel_release(kernel);
      kernel = nullptr;
    }
    switch (kind) {
    case T_LDS: case T_STS: case T_LOAD: case T_STORE: case T_SM2SM: case T_L2_LOAD: case T_L2_STORE: case T_L2_ATOM: case T_LDS_FENCE:
      RT_CHECK(vx_module_get_kernel(module_, (std::string("rate_") + NAMES[kind]).c_str(), &kernel));
      break;
    case T_WARPS:
      RT_CHECK(vx_module_get_kernel(module_, NAMES[kind], &kernel));
      break;
    default:
      RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));
    }
    // The difference of the last two launches is the work of `lines` rows per warp: what
    // every launch does besides (instructions, arguments) drops out. The first one warms.
    for (uint32_t k = passes ? 2 : 0; k < 3; ++k) {
      kernel_arg_t arg = {};
      arg.kind = kind;
      arg.lines = (k == 2 && !passes) ? 2 * lines : lines;
      arg.passes = passes;
      arg.turn[0] = {80, 1};  // once through the loop over 64 rows and once through that over 16
      arg.turn[1] = {arg.lines, 0};
      arg.copy_bytes = copy;
      arg.gmem_addr = next;
      arg.list_addr = next + 2 * rows;
      arg.until = 16384;
      next += (k == 2) ? 2 * rows : rows;
      vx_launch_info_t li = {};
      li.struct_size = sizeof(li);
      li.kernel      = kernel;
      li.args_host   = &arg;
      li.args_size   = sizeof(arg);
      li.ndim        = 1;
      li.grid_dim[0] = sms;
      li.grid_dim[1] = li.grid_dim[2] = 1;
      li.block_dim[0] = warps * threads;
      li.block_dim[1] = li.block_dim[2] = 1;
      li.lmem_size   = by_warps ? 4096 + COPY_WARPS * copy : 65536;
      li.cluster_dim[0] = 2;
      li.cluster_dim[1] = li.cluster_dim[2] = 1;
      li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
      vx_event_h done = nullptr;
      RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &done));
      RT_CHECK(vx_event_wait_value(done, 1, VX_TIMEOUT_INFINITE));
      vx_event_release(done);
      ++launches;
      if (kind == T_WARPS)
        print_warps(arg.gmem_addr, sms, warps);
    }
    printf("TRAFFIC %s launches %u %u rows %u bytes %llu passes %u\n", NAMES[kind], launches - 1, launches, lines,
           (unsigned long long)size, passes);
  }
  cleanup();
  if (launches == 0) {
    std::cout << "Error: no phase '" << only << "'" << std::endl;
    return -1;
  }
  std::cout << "PASSED!" << std::endl;
  return 0;
}
