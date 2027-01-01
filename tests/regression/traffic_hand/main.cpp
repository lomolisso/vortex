// One program whose bytes at the SM port, the L2, the DRAM and between SMs are worked out below by
// hand, for the traffic counters (docs/traffic_counters.md). Two launches that differ only in their
// rounds: the difference is the rounds alone, without code, arguments and start-up. check.py
// compares the HAND lines with the counters' file.
#include <iostream>
#include <string>
#include <vortex2.h>
#include "common.h"

#define RT_CHECK(_expr)                                         \
  do {                                                          \
    int _ret = _expr;                                           \
    if (0 == _ret)                                              \
      break;                                                    \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret);    \
    exit(-1);                                                   \
  } while (false)

int main() {
  const uint32_t rounds[2] = {8, 24};
  vx_device_h device = nullptr;
  vx_queue_h queue = nullptr;
  vx_buffer_h gmem = nullptr;
  vx_module_h module_ = nullptr;
  vx_kernel_h kernel = nullptr;
  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));
  uint64_t warps, threads, sms;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &sms));
  if (threads != 32 || sms % 2) {
    std::cout << "Error: needs 32 lanes and pairs of SMs" << std::endl;
    return -1;
  }

  const uint64_t align = 1 << 20;
  RT_CHECK(vx_buffer_create(device, 3 * align, VX_MEM_READ_WRITE, &gmem));
  uint64_t base;
  RT_CHECK(vx_buffer_address(gmem, &base));
  base = (base + align - 1) & ~(align - 1);
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  for (uint32_t k = 0; k < 2; ++k) {
    kernel_arg_t arg = {};
    arg.rounds = rounds[k];
    arg.gmem_addr = base + k * align;
    if (sms * warps * rounds[k] * LINES_PER_ROUND * LINE > align) {
      std::cout << "Error: too many SMs for the buffer" << std::endl;
      return -1;
    }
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
    li.lmem_size   = 8192;
    li.cluster_dim[0] = 2;
    li.cluster_dim[1] = li.cluster_dim[2] = 1;
    li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
    vx_event_h done = nullptr;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &done));
    RT_CHECK(vx_event_wait_value(done, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(done);
  }

  // One round of one warp, in bytes. The L1 has 32-B sectors, the L2 and the DRAM 64-B ones
  // (VX_CFG_MEM_BLOCK_SIZE); the L1 writes through and sends an atomic lane by lane (VX_sm_l1);
  // the L2 writes a dirty 32-B sector back whole (line_mask in VX_l2_mem). A link flit is 32 B, a
  // store with a partial sector sends one more for the mask.
  //   whole line   port 128, L2 128, DRAM 2 x 64    second time: L1 only
  //   half a line  port  64, L2  64, DRAM 64
  //   5 words      port  20 in 32 + 32, L2 20, DRAM 32 at the write-back
  //   6 atomics    port  24 in 6 flits, L2 24, DRAM 64 read, 32 at the write-back
  //   3 words      12 to the other SM
  const uint64_t n = (rounds[1] - rounds[0]) * warps * sms;
  auto hand = [&](const char* where, uint64_t bytes) {
    printf("HAND %s %llu\n", where, (unsigned long long)(bytes * n));
  };
  hand("l1 lsu read bytes",          128 + 128 + 64);
  hand("sm_port l1 read bytes",      128 + 64);
  hand("sm_port l1 write bytes",     20);
  hand("sm_port l1 write wire",      32 + 32);
  hand("sm_port l1 atomic bytes",    24);
  hand("sm_port l1 atomic wire",     6 * 32);
  // from here to the DRAM: with the crossbars. Without them a cache of the cluster comes before the L2.
  hand("l2 sm read bytes",           128 + 64);
  hand("l2 sm write bytes",          20);
  hand("l2 sm atomic bytes",         24);
  hand("dram l2 read bytes",         128 + 64 + 64);
  hand("dram l2 write bytes",        32 + 32);
  hand("sm2sm request write bytes",  12);
  hand("sm_mem sm2sm write bytes",   12);

  vx_buffer_release(gmem);
  vx_kernel_release(kernel);
  vx_module_release(module_);
  vx_queue_release(queue);
  vx_device_release(device);
  std::cout << "PASSED!" << std::endl;
  return 0;
}
