// rodinia_bfs: breadth-first search as in Rodinia 3.1's CUDA version, two
// launches per level over all nodes, from node 0.
//
//   -n <nodes>  (default 65536)
//   -d <degree> mean number of edges per node (default 6)
//   -s <seed>   (default 1)
//   -h          this help
//
// The graph is undirected and uniformly random, the shape of the suite's
// graph1MW_6 input. The level of every node must equal the host's own queue
// based search, unreached nodes included, and a guard tail must stay unchanged.

#include <vortex2.h>
#include <vx_cuda_runtime.h>
#include <VX_types.h>
#include "common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unistd.h>
#include <vector>

namespace vc = vx::cuda;

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "Error %s:%d: '%s' returned %s\n",         \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

static vx_device_h dev = nullptr;
static vx_queue_h q = nullptr;

static void wait(vx_event_h e) {
  CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(e);
}

template <typename T>
struct Buf {
  vx_buffer_h h = nullptr;
  uint64_t addr = 0;
  explicit Buf(const std::vector<T>& v) {
    CHECK(vx_buffer_create(dev, v.size() * sizeof(T), VX_MEM_READ_WRITE, &h));
    CHECK(vx_buffer_address(h, &addr));
    write(v);
  }
  void write(const std::vector<T>& v) const {
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_write(q, h, 0, v.data(), v.size() * sizeof(T), 0, nullptr, &e));
    wait(e);
  }
  void read(std::vector<T>& v) const {
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_read(q, v.data(), h, 0, v.size() * sizeof(T), 0, nullptr, &e));
    wait(e);
  }
  ~Buf() { vx_buffer_release(h); }
};

static void generate(int n, int degree, int seed, std::vector<Node>& nodes, std::vector<int32_t>& edges) {
  std::mt19937 rng(seed);
  const size_t pairs = (size_t)n * degree / 2;
  std::vector<int32_t> a(pairs), b(pairs);
  nodes.assign(n, Node{0, 0});
  for (size_t i = 0; i < pairs; ++i) {
    a[i] = rng() % n;
    do
      b[i] = rng() % n;
    while (b[i] == a[i]);
    nodes[a[i]].no_of_edges++;
    nodes[b[i]].no_of_edges++;
  }
  for (int i = 1; i < n; ++i)
    nodes[i].starting = nodes[i - 1].starting + nodes[i - 1].no_of_edges;
  std::vector<int32_t> next(n);
  for (int i = 0; i < n; ++i)
    next[i] = nodes[i].starting;
  edges.resize(2 * pairs);
  for (size_t i = 0; i < pairs; ++i) {
    edges[next[a[i]]++] = b[i];
    edges[next[b[i]]++] = a[i];
  }
}

int main(int argc, char** argv) {
  int n = 65536, degree = 6, seed = 1, c;
  while ((c = getopt(argc, argv, "n:d:s:h")) != -1) {
    switch (c) {
    case 'n': n = std::atoi(optarg); break;
    case 'd': degree = std::atoi(optarg); break;
    case 's': seed = std::atoi(optarg); break;
    default:
      std::printf("Usage: [-n nodes] [-d degree] [-s seed] [-h]\n");
      return c == 'h' ? 0 : 1;
    }
  }
  if (n < 2 || n > (1 << 26) || degree < 2 || degree > 16) {
    std::printf("Error: bad option\nFAILED!\n");
    return 1;
  }

  CHECK(vx_device_open(0, &dev));
  uint64_t cores = 0, nw = 0, nt = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &cores));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  if (nw * nt < kBlockThreads) {
    std::printf("Error: needs %u threads per core\nFAILED!\n", kBlockThreads);
    return 1;
  }
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  vx_kernel_h expand = nullptr, commit = nullptr;
  CHECK(vx_module_get_kernel(mod, "bfs_expand", &expand));
  CHECK(vx_module_get_kernel(mod, "bfs_commit", &commit));

  std::vector<Node> nodes;
  std::vector<int32_t> edges;
  generate(n, degree, seed, nodes, edges);

  std::vector<int32_t> ref(n, -1), queue;
  ref[0] = 0;
  queue.push_back(0);
  for (size_t head = 0; head < queue.size(); ++head) {
    const int v = queue[head];
    for (int i = 0; i < nodes[v].no_of_edges; ++i) {
      const int w = edges[nodes[v].starting + i];
      if (ref[w] < 0) {
        ref[w] = ref[v] + 1;
        queue.push_back(w);
      }
    }
  }
  const int depth = ref[queue.back()];

  constexpr int kGuard = 32, kGuardWord = 0x5eed5eed;
  std::vector<uint8_t> flags(n, 0);
  std::vector<int32_t> cost(n + kGuard, -1);
  for (int i = 0; i < kGuard; ++i)
    cost[n + i] = kGuardWord;
  cost[0] = 0;
  Buf<Node> d_nodes(nodes);
  Buf<int32_t> d_edges(edges), d_cost(cost);
  Buf<uint8_t> d_updating(flags);
  flags[0] = 1;
  Buf<uint8_t> d_mask(flags), d_visited(flags);
  std::vector<int32_t> over(1, 0);
  Buf<int32_t> d_over(over);

  const kernel_arg_t arg = {d_nodes.addr, d_edges.addr, d_mask.addr, d_updating.addr,
                            d_visited.addr, d_cost.addr, d_over.addr, n};
  vc::launch_config_t cfg;
  cfg.grid = vc::dim3((n + kBlockThreads - 1) / kBlockThreads, 1, 1);
  cfg.block = vc::dim3(kBlockThreads, 1, 1);
  // a frontier that never empties would loop for ever: a correct search needs
  // depth + 1 levels, the last of which finds nothing
  int levels = 0;
  do {
    over[0] = 0;
    d_over.write(over);
    vx_event_h ev = nullptr;
    CHECK(vc::launch_kernel_ex(q, expand, cfg, arg, &ev));
    wait(ev);
    CHECK(vc::launch_kernel_ex(q, commit, cfg, arg, &ev));
    wait(ev);
    d_over.read(over);
    ++levels;
  } while (over[0] && levels <= depth + 1);

  d_cost.read(cost);
  size_t bad = 0, guard = 0;
  for (int i = 0; i < n; ++i) {
    if (cost[i] != ref[i] && bad++ < 5)
      std::printf("Error: node %d has level %d, expected %d\n", i, cost[i], ref[i]);
  }
  for (int i = 0; i < kGuard; ++i)
    guard += cost[n + i] != kGuardWord;
  const size_t bytes = nodes.size() * sizeof(Node) + edges.size() * 4 + (size_t)n * 7;
  std::printf("rodinia_bfs: %d nodes, %zu edges (%.1f MB), %zu reached, depth %d in %d levels; %llu cores; "
              "%zu nodes differ, %zu guard words changed\n",
              n, edges.size(), bytes / 1048576.0, queue.size(), depth, levels, (unsigned long long)cores, bad, guard);

  vx_kernel_release(expand);
  vx_kernel_release(commit);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  if (bad || guard || levels != depth + 1) {
    std::printf("FAILED!\n");
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
