// The two kernels of Rodinia 3.1's CUDA bfs. Both run over all nodes at every
// level: bfs_expand visits the neighbours of the frontier, bfs_commit turns the
// nodes it touched into the next frontier and says whether there are any.

#include <vx_cuda.h>
#include "common.h"

__global__ void bfs_expand(kernel_arg_t* __UNIFORM__ arg) {
  const int tid = blockIdx.x * kBlockThreads + threadIdx.x;
  bool* mask = (bool*)arg->mask;
  if (tid < arg->num_nodes && mask[tid]) {
    const Node* nodes = (const Node*)arg->nodes;
    const int* edges = (const int*)arg->edges;
    bool* updating = (bool*)arg->updating;
    const bool* visited = (const bool*)arg->visited;
    int* cost = (int*)arg->cost;
    mask[tid] = false;
    for (int i = nodes[tid].starting; i < nodes[tid].no_of_edges + nodes[tid].starting; i++) {
      const int id = edges[i];
      if (!visited[id]) {
        cost[id] = cost[tid] + 1;
        updating[id] = true;
      }
    }
  }
}

__global__ void bfs_commit(kernel_arg_t* __UNIFORM__ arg) {
  const int tid = blockIdx.x * kBlockThreads + threadIdx.x;
  bool* updating = (bool*)arg->updating;
  if (tid < arg->num_nodes && updating[tid]) {
    ((bool*)arg->mask)[tid] = true;
    ((bool*)arg->visited)[tid] = true;
    *(int*)arg->over = 1;
    updating[tid] = false;
  }
}
