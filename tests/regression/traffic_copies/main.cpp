// A multicast, copies from SM to SM and the load/store unit's messages to other SMs, all at once, with
// what they move at each level worked out below by hand for the traffic counters
// (docs/traffic_counters.md). Two launches that differ only in their rounds: the difference is the
// rounds alone. check.py compares the HAND lines with the counters' file.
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
  const uint32_t rounds[2] = {6, 30};
  vx_device_h device = nullptr;
  vx_queue_h queue = nullptr;
  vx_buffer_h gmem = nullptr;
  vx_module_h module_ = nullptr;
  vx_kernel_h kernel = nullptr;
  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));
  uint64_t threads, sms;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &threads));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &sms));
  if (threads != 32 || sms != RANKS) {
    std::cout << "Error: needs 32 lanes and one cluster of four SMs" << std::endl;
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
    vx_launch_info_t li = {};
    li.struct_size = sizeof(li);
    li.kernel      = kernel;
    li.args_host   = &arg;
    li.args_size   = sizeof(arg);
    li.ndim        = 1;
    li.grid_dim[0] = sms;
    li.grid_dim[1] = li.grid_dim[2] = 1;
    li.block_dim[0] = threads;
    li.block_dim[1] = li.block_dim[2] = 1;
    li.lmem_size   = 8192;
    li.cluster_dim[0] = RANKS;
    li.cluster_dim[1] = li.cluster_dim[2] = 1;
    li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
    vx_event_h done = nullptr;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &done));
    RT_CHECK(vx_event_wait_value(done, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(done);
  }

  // One round of the cluster, in bytes. L1 sectors 32 B, L2 and DRAM sectors 64 B, an array row 128 B.
  // The multicast, bytes 48 to 447 of a round's 512: a line from 32 on, two lines, a line up to 64.
  //   SM port and L2   96 + 128 + 128 + 64, once for the four SMs; DRAM 128 + 128 + 128 + 64
  //   SM to SM         400 to each of the three others; 400 written in each of the four memories
  //   the issuer's own barrier, once 8
  // The copies, 208 bytes in each of the four SMs from byte 16 on: two rows read, 208 sent and written.
  // The load/store units, each message 4 bytes: in each SM 3 stores, 5 loads (each reads a row at the
  // target), 2 atomics. Three SMs tell rank 0 and all four tell the SM before them that the place is
  // free, 8 bytes each.
  const uint64_t n = rounds[1] - rounds[0];
  auto hand = [&](const char* where, uint64_t bytes) {
    printf("HAND %s %llu\n", where, (unsigned long long)(bytes * n));
  };
  hand("sm_port tma read",     96 + 128 + 128 + 64);
  hand("l2 sm read",           96 + 128 + 128 + 64);
  hand("dram l2 read",         128 + 128 + 128 + 64);
  hand("sm2sm tma write",      3 * 400 + 4 * 208);
  hand("sm2sm request write",  4 * 3 * 4);
  hand("sm2sm request read",   4 * 5 * 4);
  hand("sm2sm request atomic", 4 * 2 * 4 + (3 + 4) * 8);
  hand("sm_mem tma write",     4 * 400 + 4 * 208);
  hand("sm_mem tma read",      4 * 2 * 128);
  hand("sm_mem tma atomic",    8);
  hand("sm_mem sm2sm write",   4 * 3 * 4);
  hand("sm_mem sm2sm read",    4 * 5 * 128);

  vx_buffer_release(gmem);
  vx_kernel_release(kernel);
  vx_module_release(module_);
  vx_queue_release(queue);
  vx_device_release(device);
  std::cout << "PASSED!" << std::endl;
  return 0;
}
