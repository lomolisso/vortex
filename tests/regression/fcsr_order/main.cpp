#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
   do {                                                         \
     int _ret = _expr;                                          \
     if (0 == _ret)                                             \
       break;                                                   \
     printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);   \
     cleanup();                                                 \
     exit(-1);                                                  \
   } while (false)

const char* kernel_file = "kernel.vxbin";
uint32_t iters = 64;

vx_device_h device = nullptr;
vx_buffer_h bad_buffer = nullptr;
vx_buffer_h runs_buffer = nullptr;
vx_buffer_h info_buffer = nullptr;
vx_queue_h  queue   = nullptr;
vx_module_h module_ = nullptr;
vx_kernel_h kernel  = nullptr;
kernel_arg_t kernel_arg = {};

static void show_usage() {
  std::cout << "Vortex Test." << std::endl;
  std::cout << "Usage: [-k: kernel] [-n: cases per warp] [-h: help]" << std::endl;
}

static void parse_args(int argc, char** argv) {
  int c;
  while ((c = getopt(argc, argv, "k:n:h")) != -1) {
    switch (c) {
    case 'k':
      kernel_file = optarg;
      break;
    case 'n':
      iters = atoi(optarg);
      break;
    case 'h':
      show_usage();
      exit(0);
      break;
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    if (bad_buffer) vx_buffer_release(bad_buffer);
    if (runs_buffer) vx_buffer_release(runs_buffer);
    if (info_buffer) vx_buffer_release(info_buffer);
    if (kernel)  vx_kernel_release(kernel);
    if (module_) vx_module_release(module_);
    if (queue)   vx_queue_release(queue);
    vx_device_dump_perf(device, stdout);
    vx_device_release(device);
  }
}

// one CTA per core, holding all of its warps
static int launch(uint32_t num_cores, uint64_t num_warps, uint64_t num_threads, vx_event_h wait_ev, vx_event_h* ev) {
  uint32_t grid_dim[1]  = {num_cores};
  uint32_t block_dim[1] = {static_cast<uint32_t>(num_warps * num_threads)};
  vx_launch_info_t li = {};
  li.struct_size  = sizeof(li);
  li.kernel       = kernel;
  li.args_host    = &kernel_arg;
  li.args_size    = sizeof(kernel_arg);
  li.ndim         = 1;
  li.grid_dim[0]  = grid_dim[0];
  li.block_dim[0] = block_dim[0];
  return vx_enqueue_launch(queue, &li, wait_ev ? 1 : 0, wait_ev ? &wait_ev : nullptr, ev);
}

int main(int argc, char* argv[]) {
  parse_args(argc, argv);

  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_device_open(0, &device));

  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));

  uint64_t num_cores, num_warps, num_threads;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &num_cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &num_warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &num_threads));
  std::cout << "num_cores=" << num_cores
            << ", num_warps=" << num_warps
            << ", num_threads=" << num_threads << std::endl;
  uint32_t num_cores32 = num_cores;
  uint32_t total = num_cores * num_warps * num_threads;
  kernel_arg.iters = iters;

  uint32_t buf_size = total * sizeof(uint32_t);
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ_WRITE, &bad_buffer));
  RT_CHECK(vx_buffer_address(bad_buffer, &kernel_arg.bad_addr));
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ_WRITE, &runs_buffer));
  RT_CHECK(vx_buffer_address(runs_buffer, &kernel_arg.runs_addr));
  RT_CHECK(vx_buffer_create(device, buf_size, VX_MEM_READ_WRITE, &info_buffer));
  RT_CHECK(vx_buffer_address(info_buffer, &kernel_arg.info_addr));

  std::vector<uint32_t> h_bad(total, 0xffffffff), h_runs(total, 0xffffffff), h_info(total, 0xffffffff);
  RT_CHECK(vx_enqueue_write(queue, bad_buffer, 0, h_bad.data(), buf_size, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, runs_buffer, 0, h_runs.data(), buf_size, 0, nullptr, nullptr));
  RT_CHECK(vx_enqueue_write(queue, info_buffer, 0, h_info.data(), buf_size, 0, nullptr, nullptr));

  std::cout << "load kernel module" << std::endl;
  RT_CHECK(vx_module_load_file(device, kernel_file, &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  std::cout << "start device" << std::endl;
  vx_event_h launch_ev = nullptr, read_ev0 = nullptr, read_ev1 = nullptr, read_ev2 = nullptr;
  RT_CHECK(launch(num_cores32, num_warps, num_threads, nullptr, &launch_ev));
  RT_CHECK(vx_enqueue_read(queue, h_bad.data(), bad_buffer, 0, buf_size, 1, &launch_ev, &read_ev0));
  RT_CHECK(vx_enqueue_read(queue, h_runs.data(), runs_buffer, 0, buf_size, 1, &read_ev0, &read_ev1));
  RT_CHECK(vx_enqueue_read(queue, h_info.data(), info_buffer, 0, buf_size, 1, &read_ev1, &read_ev2));
  RT_CHECK(vx_event_wait_value(read_ev2, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev2);
  vx_event_release(read_ev1);
  vx_event_release(read_ev0);
  vx_event_release(launch_ev);

  int errors = 0;
  uint32_t seen = 0;
  uint32_t last_warp = ~0u;
  for (uint32_t i = 0; i < total; ++i) {
    if (h_runs[i] >> FO_NUM_CASES) {
      printf("thread %u: no result\n", i);
      ++errors;
      continue;
    }
    seen |= h_runs[i];
    if (h_bad[i] != 0) {
      if (i / num_threads != last_warp) {   // the flags are the warp's: one line is enough
        last_warp = i / num_threads;
        printf("warp %u: wrong cases 0x%x, last: case %u got 0x%x expected 0x%x\n", last_warp, h_bad[i],
               h_info[i] >> 24, (h_info[i] >> 12) & 0xfff, h_info[i] & 0xfff);
      }
      ++errors;
    }
  }
  if (seen != (1u << FO_NUM_CASES) - 1) {
    printf("not every case ran: 0x%x\n", seen);
    ++errors;
  }

  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << errors << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return 1;
  }

  std::cout << "PASSED!" << std::endl;
  return 0;
}
