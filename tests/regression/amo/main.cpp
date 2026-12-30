#include <algorithm>
#include <iostream>
#include <vector>
#include <unordered_set>
#include <unistd.h>
#include <string.h>
#include <vortex2.h>
#include "testcases.h"
#include "common.h"

TestSuite* testSuite = nullptr;
const char* kernel_file = "kernel.vxbin";
const char* opt_kernel_file = "kernel_cas.vxbin";
uint32_t iters = 64;
std::unordered_set<std::string> selected;
std::unordered_set<std::string> excluded;
int testid_s = 0;
int testid_e = 0;
bool stop_on_error = true;

vx_device_h device = nullptr;
vx_buffer_h shared_buffer = nullptr;
vx_buffer_h per_hart_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;
const char* loaded_file = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex AMO regression test." << std::endl;
  std::cout << "Usage: [-t<name>: select test (opt-in: cas-global, cas-local, lrsc_wide_lmem) [-x<name>: exclude]] "
            << "[-s<id>: start id] [-e<id>: end id] [-k<kernel>] "
            << "[-n<iters>: per-hart iters] [-c: continue on error] [-h]"
            << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "n:t:x:s:e:k:ch")) != -1) {
    switch (c) {
    case 'n': iters = (uint32_t)atoi(optarg); break;
    case 't': selected.insert(optarg); break;
    case 'x': excluded.insert(optarg); break;
    case 's': testid_s = atoi(optarg); break;
    case 'e': testid_e = atoi(optarg); break;
    case 'k': kernel_file = optarg; break;
    case 'c': stop_on_error = false; break;
    case 'h': show_usage(); exit(0);
    default:  show_usage(); exit(-1);
    }
  }
}

void cleanup() {
  if (testSuite) delete testSuite;
  if (device) {
    if (shared_buffer)   vx_buffer_release(shared_buffer);
    if (per_hart_buffer) vx_buffer_release(per_hart_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);
  if (iters == 0) iters = 1;

  std::cout << "iters per hart: " << iters << std::endl;

  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));

  uint32_t num_harts = (uint32_t)(num_cores * num_warps * num_threads);
  std::cout << "num_harts: " << num_harts << std::endl;

  kernel_arg.num_harts = num_harts;
  kernel_arg.iters = iters;

  // Shared region: contended tests use the first word (a full line so
  // AMOs stay on one bank). self_consistency uses one private 64B line
  // per hart (shared + hart_id*64) to test issuer self-consistency
  // WITHOUT false sharing, the lrsc_foreign cases one last-level-cache
  // line per thread of a warp, and lrsc_peer its LRSC_PEER_LINES lines.
  // Size to the largest need.
  const size_t shared_bytes  = std::max({(size_t)num_harts * 64,
                                         (size_t)num_threads * LLC_LINE_SIZE,
                                         (size_t)LRSC_PEER_LINES * LLC_LINE_SIZE});
  const size_t per_hart_bytes = num_harts * sizeof(uint32_t);

  RT_CHECK(vx_buffer_create(device, shared_bytes,   VX_MEM_READ_WRITE, &shared_buffer));
  RT_CHECK(vx_buffer_address(shared_buffer, &kernel_arg.shared_addr));
  RT_CHECK(vx_buffer_create(device, per_hart_bytes, VX_MEM_READ_WRITE, &per_hart_buffer));
  RT_CHECK(vx_buffer_address(per_hart_buffer, &kernel_arg.per_hart_addr));

  std::cout << "shared_addr=0x"   << std::hex << kernel_arg.shared_addr
            << ", per_hart_addr=0x" << kernel_arg.per_hart_addr
            << std::dec << std::endl;

  std::vector<uint32_t> shared_host(shared_bytes / sizeof(uint32_t));
  std::vector<uint32_t> per_hart_host(num_harts);

  testSuite = new TestSuite(device);
  if (testid_e == 0) testid_e = (int)testSuite->size() - 1;
  bool ids_moved = false;
#if VX_CFG_EXT_ZACAS_ENABLED
  ids_moved |= std::strcmp(testSuite->get_test(CASG_TEST_GLOBAL)->name(), "cas-global")
            || std::strcmp(testSuite->get_test(CASG_TEST_LOCAL)->name(), "cas-local");
#endif
#if VX_CFG_XLEN == 64
  ids_moved |= std::strcmp(testSuite->get_test(LRSCW_TEST)->name(), "lrsc_wide_lmem") != 0;
#endif
  if (ids_moved) {
    std::cout << "Error: " << opt_kernel_file << "'s test ids moved" << std::endl;
    cleanup();
    return -1;
  }
  kernel_arg.peer_core = testSuite->peer_core();
  kernel_arg.peer_warp = testSuite->peer_warp();

  int errors = 0;
  for (int t = testid_s; t <= testid_e; ++t) {
    auto test = testSuite->get_test(t);
    auto name = test->name();

    if (!selected.empty() && selected.count(name) == 0) continue;
    if (!excluded.empty() && excluded.count(name) != 0) continue;
    if (test->opt_in() && selected.count(name) == 0) continue;

    if (auto reason = test->skip_reason()) {
      std::cout << "Test" << t << "-" << name << " SKIPPED (" << reason << ")" << std::endl;
      continue;
    }

    std::cout << "Test" << t << ": " << name << std::endl;

    // Both kernels link at the same startup address, so only one is loaded at a time.
    const char* file = test->opt_in() ? opt_kernel_file : kernel_file;
    if (loaded_file != file) {
      if (kernel)  { vx_kernel_release(kernel);  kernel  = nullptr; }
      if (module_) { vx_module_release(module_); module_ = nullptr; }
      std::cout << "kernel: " << file << std::endl;
      RT_CHECK(vx_module_load_file(device, file, &module_));
      RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));
      loaded_file = file;
    }

    // Initialize buffers per the test's setup.
    std::memset(shared_host.data(), 0, shared_bytes);
    std::memset(per_hart_host.data(), 0, per_hart_bytes);
    test->setup(num_harts, shared_host.data(), per_hart_host.data());

    RT_CHECK(vx_enqueue_write(queue, shared_buffer,   0, shared_host.data(),   shared_bytes, 0, nullptr, nullptr));
    RT_CHECK(vx_enqueue_write(queue, per_hart_buffer, 0, per_hart_host.data(), per_hart_bytes, 0, nullptr, nullptr));

    kernel_arg.testid = (uint32_t)t;

    vx_event_h launch_ev = nullptr, read_ev0 = nullptr, read_ev1 = nullptr;
    {
      uint32_t grid_dim[1], block_dim[1];
      const uint32_t block = test->block_threads();
      if (block != 0) {
        grid_dim[0]  = 1;
        block_dim[0] = block;
      } else {
        uint32_t n = num_harts;
        RT_CHECK(vx_device_max_occupancy_grid(device, 1, &n, grid_dim, block_dim));
      }
      vx_launch_info_t li = {};
      li.struct_size  = sizeof(li);
      li.kernel       = kernel;
      li.args_host    = &kernel_arg;
      li.args_size    = sizeof(kernel_arg);
      li.ndim         = 1;
      li.grid_dim[0]  = grid_dim[0];
      li.block_dim[0] = block_dim[0];
      RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launch_ev));
    }

    RT_CHECK(vx_enqueue_read(queue, shared_host.data(),   shared_buffer,   0, shared_bytes, 1, &launch_ev, &read_ev0));
    RT_CHECK(vx_enqueue_read(queue, per_hart_host.data(), per_hart_buffer, 0, per_hart_bytes, 1, &launch_ev, &read_ev1));
    RT_CHECK(vx_event_wait_value(read_ev1, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(read_ev1);
    vx_event_release(read_ev0);
    vx_event_release(launch_ev);

    int err = test->verify(num_harts, iters, shared_host.data(), per_hart_host.data());
    if (err != 0) {
      std::cout << "Test" << t << "-" << name << " FAILED (" << err << " errors)" << std::endl;
      errors += err;
      if (stop_on_error) break;
    } else {
      std::cout << "Test" << t << "-" << name << " PASSED" << std::endl;
    }
  }

  cleanup();
  return errors ? 1 : 0;
}
