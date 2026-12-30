// Bulk loads and bulk stores of one core at the same time: the copy engine changes
// from one kind to the other while the memory port is busy. The kernel checks every
// loaded word, the host every stored one.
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
  mix_arg_t arg = {};
  uint32_t storers = 2;
  arg.loaders = 2;
  arg.rounds = 16;
  arg.copies = 2;
  arg.bytes = 512;
  int c;
  while ((c = getopt(argc, argv, "l:s:r:c:b:h")) != -1) {
    switch (c) {
    case 'l': arg.loaders = atoi(optarg); break;
    case 's': storers = atoi(optarg); break;
    case 'r': arg.rounds = atoi(optarg); break;
    case 'c': arg.copies = atoi(optarg); break;
    case 'b': arg.bytes = atoi(optarg); break;
    default:
      std::printf("usage: %s [-l loading warps] [-s storing warps] [-r rounds] [-c copies] [-b bytes]\n", argv[0]);
      return -1;
    }
  }
  const uint32_t warps = arg.loaders + storers;
  if (warps < 1 || warps > MAX_WARPS || arg.rounds < 1 || arg.copies < 1 || arg.copies > 255 || arg.bytes < 16
   || arg.bytes > 0x10000 || (arg.bytes % 16) != 0) {
    std::printf("*** bad arguments\n");
    return -1;
  }

  vx_device_h dev;
  vx_queue_h q;
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  CHECK(vx_device_open(0, &dev));
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t nt = 0, nw = 0, lmem = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem));
  const uint32_t block = arg.copies * arg.bytes;
  const uint64_t lm_bytes = LM_DATA + (uint64_t)warps * block;
  if (warps > nw || lm_bytes > lmem) {
    std::printf("*** the device has %u warps and %u B of local memory, the test needs %u and %u\n", (uint32_t)nw,
                (uint32_t)lmem, warps, (uint32_t)lm_bytes);
    return -1;
  }

  // At least one block each, so that a run of one kind alone has its buffers too.
  std::vector<uint32_t> src((size_t)(arg.loaders + 1) * arg.rounds * block / 4);
  std::vector<uint32_t> dst((size_t)(storers + 1) * arg.rounds * block / 4), old(dst.size());
  std::vector<uint32_t> err(warps * nt, ~0u);
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = src_word((uint32_t)i);
  for (size_t i = 0; i < old.size(); ++i)
    old[i] = 0xa5a50000u + (uint32_t)i;
  vx_buffer_h gsrc, gdst, ebuf;
  CHECK(vx_buffer_create(dev, src.size() * 4, VX_MEM_READ, &gsrc));
  CHECK(vx_buffer_create(dev, dst.size() * 4, VX_MEM_READ_WRITE, &gdst));
  CHECK(vx_buffer_create(dev, err.size() * 4, VX_MEM_READ_WRITE, &ebuf));
  CHECK(vx_buffer_address(gsrc, &arg.gsrc_addr));
  CHECK(vx_buffer_address(gdst, &arg.gdst_addr));
  CHECK(vx_buffer_address(ebuf, &arg.err_addr));
  CHECK(vx_enqueue_write(q, gsrc, 0, src.data(), src.size() * 4, 0, nullptr, nullptr));
  CHECK(vx_enqueue_write(q, gdst, 0, old.data(), old.size() * 4, 0, nullptr, nullptr));

  vx_module_h mod;
  vx_kernel_h kernel;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "mix_k", &kernel));

  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = li.grid_dim[1] = li.grid_dim[2] = 1;
  li.block_dim[0] = warps * (uint32_t)nt;
  li.block_dim[1] = li.block_dim[2] = 1;
  li.lmem_size = (uint32_t)lm_bytes;
  li.cluster_dim[0] = li.cluster_dim[1] = li.cluster_dim[2] = 1;
  li.cluster_policy = VX_CLUSTER_POLICY_DEFAULT;
  vx_event_h ev = nullptr, eev = nullptr, dev_ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
  CHECK(vx_enqueue_read(q, err.data(), ebuf, 0, err.size() * 4, 1, &ev, &eev));
  CHECK(vx_enqueue_read(q, dst.data(), gdst, 0, dst.size() * 4, 1, &ev, &dev_ev));
  CHECK(vx_event_wait_value(eev, 1, VX_TIMEOUT_INFINITE));
  CHECK(vx_event_wait_value(dev_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(dev_ev);
  vx_event_release(eev);
  vx_event_release(ev);

  int errors = 0;
  for (size_t t = 0; t < err.size(); ++t) {
    if (err[t]) {
      std::printf("*** warp %zu lane %zu: %u loaded words are wrong\n", t / nt, t % nt, err[t]);
      ++errors;
    }
  }
  const size_t words = arg.bytes / 4, bw = block / 4, stored = (size_t)storers * arg.rounds * bw;
  int shown = 0;
  for (size_t i = 0; i < dst.size(); ++i) {
    const uint32_t w = arg.loaders + (uint32_t)(i / (arg.rounds * bw));
    const uint32_t want = (i < stored) ? st_word(w, (uint32_t)(i % bw / words), (uint32_t)(i % words)) : old[i];
    if (dst[i] != want) {
      if (shown++ < 8)
        std::printf("*** gdst word %zu: 0x%08x, expected 0x%08x\n", i, dst[i], want);
      ++errors;
    }
  }
  std::printf("mix loaders=%u storers=%u rounds=%u copies=%u bytes=%u errors=%d\n", arg.loaders, storers, arg.rounds,
              arg.copies, arg.bytes, errors);

  vx_buffer_release(ebuf);
  vx_buffer_release(gdst);
  vx_buffer_release(gsrc);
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
