#ifndef _RODINIA_BFS_COMMON_H_
#define _RODINIA_BFS_COMMON_H_

#include <stdint.h>

constexpr uint32_t kBlockThreads = 512;

// node: {first edge, number of edges}; mask, updating and visited are the
// original's bool arrays, one byte per node.
struct Node {
  int32_t starting, no_of_edges;
};

typedef struct {
  uint64_t nodes, edges, mask, updating, visited, cost, over;
  int32_t num_nodes;
} kernel_arg_t;

#endif
