#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include <vx_barrier.h>
#include <vx_dlmem.h>
#include <vx_dxa.h>
#include <vx_mbar.h>
#include "common.h"

// In every round the SMs whose turn it is run; the others wait for the next one.
// Every warp of a running SM keeps `depth` places under way, each filled by one copy or several and reported
// by its own mbarrier, and fills a place again as soon as its copies have ended.
__kernel void rate_k(rate_arg_t* __UNIFORM__ arg) {
  const uint32_t nt = (uint32_t)vx_num_threads();
  const uint32_t w = get_sub_group_id(), lane = threadIdx.x % nt;
  const uint32_t depth = arg->depth, bytes = arg->bytes, copies = arg->copies;
  const uint32_t relaxed = arg->relaxed;
  auto lm = reinterpret_cast<uint8_t*>(__local_mem());
  auto mb = reinterpret_cast<uint64_t*>(lm) + w * depth;
  uint8_t* data = lm + data_off(arg->warps, depth) + w * depth * bytes;
  const uint32_t sms = gridDim.x, sm = blockIdx.x;
  const uint32_t piece = sm == 0 ? arg->piece0 : arg->piece;
  const uint32_t passes = sm == 0 ? arg->passes0 : arg->passes;
  const uint64_t base = (uint64_t)(sm * arg->warps + w) * copies * bytes + (sm == 0 ? arg->skew : 0);
  auto src = reinterpret_cast<const uint8_t*>(arg->src_addr) + base;
  auto times = reinterpret_cast<volatile uint64_t*>(arg->time_addr);
  auto ended = reinterpret_cast<volatile uint32_t*>(arg->turn_addr);

  if (w == 0 && lane == 0)
    ended[1 + sm] = (uint32_t)vx_core_id();
  if (lane == 0) {
    for (uint32_t d = 0; d < depth; ++d)
      vx_mbar_init(mb + d, 1);
  }
  vx_fence_proxy_async();
  __syncthreads();

  uint32_t turn = 0;   // how often each place has been used
  const uint32_t together = arg->alone ? sms : 0;   // the first round of all SMs
  const uint32_t rounds = together + arg->starts;
  for (uint32_t round = 0; round < rounds; ++round) {
    if (w == 0 && lane == 0) {
      while (__atomic_fetch_add(ended, 0, __ATOMIC_RELAXED) != round * sms) {}
    }
    __syncthreads();
    const bool runs = round >= together ? (arg->among >> vx_core_id()) & 1 : round == sm;
    if (sm != 0 && round > together) {
      const uint64_t now = vx_rdcycle(), wait = (uint64_t)(round - together) * arg->late;
      while (vx_rdcycle() - now < wait) {}
      __syncthreads();
    }
    uint64_t start = 0;
    for (uint32_t part = 0; part < 2 && runs; ++part) {
      const uint32_t total = part ? copies * passes : copies;
      if (part)
        start = vx_rdcycle();
      uint32_t from = 0;
      for (uint32_t i = 0; i < total; i += depth, ++turn) {
        for (uint32_t d = 0; d < depth; ++d) {
          if (turn != 0) {
            while (!vx_mbar_try_wait_parity(mb + d, (turn - 1) & 1)) {}
          }
          if (lane == 0) {
            if (relaxed)
              vx_mbar_arrive_tx_relaxed(mb + d, bytes);
            else
              vx_mbar_arrive_tx(mb + d, bytes);
            for (uint32_t o = 0; o < bytes; o += piece)
              vx_dxa_bulk_load(data + d * bytes + o, src + from + o, piece, mb + d);
          }
          from += bytes;
        }
        if (from == copies * bytes)
          from = 0;
      }
      for (uint32_t d = 0; d < depth; ++d) {
        while (!vx_mbar_try_wait_parity(mb + d, (turn - 1) & 1)) {}
      }
      __syncthreads();
    }
    const uint64_t end = vx_rdcycle();
    if (w == 0 && lane == 0) {
      if (runs) {
        times[2 * (round * sms + sm)] = start;
        times[2 * (round * sms + sm) + 1] = end;
      }
      __atomic_fetch_add(ended, 1, __ATOMIC_RELAXED);
    }
  }

  // The places hold the last `depth` copies of the region.
  auto dw = reinterpret_cast<volatile uint32_t*>(data);
  const uint32_t first = (uint32_t)((base + (uint64_t)(copies - depth) * bytes) / 4);
  uint32_t errors = 0;
  for (uint32_t i = lane; i < depth * bytes / 4; i += nt)
    errors += (dw[i] != src_word(first + i));
  reinterpret_cast<uint32_t*>(arg->err_addr)[blockIdx.x * blockDim.x + threadIdx.x] = errors;
  __syncthreads();
}
