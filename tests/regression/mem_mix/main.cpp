// mem_mix: every thread of the device mixes stores of whole lines, scattered
// words and bytes, loads, atomics, tickets and messages behind fences, on data
// spread over all L2 slices. A thread checks the order it may rely on (its own
// stores to a word, atomics on one counter, a word that never goes back, data
// before its flag); the host replays the program and compares every byte.
//   -n rounds (default 16, a multiple of 4), -s seed
//   -l launches (default 1): each starts from data that the host has cleared, with
//      the next seed, so what a cache kept of the launch before shows up

#include <algorithm>
#include <iostream>
#include <map>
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
     exit(-1);                                                  \
   } while (false)

static vx_device_h device = nullptr;
static vx_queue_h  queue = nullptr;
static vx_module_h module_ = nullptr;
static vx_kernel_h kernel = nullptr;

template <typename T>
struct Region {
  std::vector<T> data;
  vx_buffer_h buffer = nullptr;
  Region(size_t n, uint64_t* addr) : data(n, 0) {
    RT_CHECK(vx_buffer_create(device, n * sizeof(T), VX_MEM_READ_WRITE, &buffer));
    RT_CHECK(vx_buffer_address(buffer, addr));
  }
  void clear() {
    std::fill(data.begin(), data.end(), T(0));
    RT_CHECK(vx_enqueue_write(queue, buffer, 0, data.data(), data.size() * sizeof(T), 0, nullptr, nullptr));
  }
  void read() { RT_CHECK(vx_enqueue_read(queue, data.data(), buffer, 0, data.size() * sizeof(T), 0, nullptr, nullptr)); }
  ~Region() { vx_buffer_release(buffer); }
};

static int errors = 0;
template <typename T>
static void compare(const char* what, const std::vector<T>& got, const std::vector<T>& want) {
  uint32_t bad = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    if (got[i] == want[i]) continue;
    if (bad++ < 4) std::cout << "error: " << what << " " << i << " is " << uint32_t(got[i]) << ", not " << uint32_t(want[i]) << std::endl;
  }
  std::cout << what << ": " << want.size() << " compared, " << bad << " wrong" << std::endl;
  errors += bad;
}

int main(int argc, char* argv[]) {
  uint32_t rounds = 16, seed = 1, launches = 1;
  for (int c; (c = getopt(argc, argv, "n:s:l:")) != -1;) {
    if (c == 'n') rounds = atoi(optarg);
    else if (c == 's') seed = atoi(optarg);
    else if (c == 'l') launches = atoi(optarg);
    else return 1;
  }
  rounds = (rounds + MSG_EVERY - 1) / MSG_EVERY * MSG_EVERY;

  RT_CHECK(vx_device_open(0, &device));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  RT_CHECK(vx_queue_create(device, &qi, &queue));
  uint64_t cores, warps, lanes;
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_CORES, &cores));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_WARPS, &warps));
  RT_CHECK(vx_device_query(device, VX_CAPS_NUM_THREADS, &lanes));
  const uint32_t T = cores * warps * lanes;
  if (cores < 2 || (T & (T - 1)) != 0) {
    std::cout << "Error: two cores and a power of two of threads are needed" << std::endl;
    return 1;
  }
  RT_CHECK(vx_module_load_file(device, "kernel.vxbin", &module_));
  RT_CHECK(vx_module_get_kernel(module_, "main", &kernel));

  const uint32_t msgs = rounds / MSG_EVERY, room = T * msgs;
  kernel_arg_t arg = {};
  arg.rounds = rounds; arg.threads = T; arg.lanes = lanes;
  {
    Region<uint32_t> full(size_t(OWN_WORDS) * T, &arg.full_addr), word(size_t(OWN_WORDS) * T, &arg.word_addr);
    Region<uint8_t>  bytes(size_t(OWN_BYTES) * T, &arg.byte_addr);
    Region<uint32_t> count(COUNTERS, &arg.count_addr), head(HEADS * HEAD_WORDS, &arg.head_addr);
    Region<uint32_t> slot(size_t(HEADS) * room, &arg.slot_addr);
    Region<uint32_t> msg(size_t(room) * MSG_WORDS, &arg.msg_addr), flag(T, &arg.flag_addr);
    Region<uint32_t> rec(size_t(T) * REC_WORDS, &arg.rec_addr);

    for (uint32_t end = seed + launches; seed < end; ++seed) {
    arg.seed = seed;
    full.clear(); word.clear(); bytes.clear(); count.clear(); head.clear(); slot.clear(); msg.clear(); flag.clear(); rec.clear();

    uint32_t grid_dim[1], block_dim[1], n = T;
    RT_CHECK(vx_device_max_occupancy_grid(device, 1, &n, grid_dim, block_dim));
    vx_launch_info_t li = {};
    li.struct_size  = sizeof(li);
    li.kernel       = kernel;
    li.args_host    = &arg;
    li.args_size    = sizeof(arg);
    li.ndim         = 1;
    li.grid_dim[0]  = grid_dim[0];
    li.block_dim[0] = block_dim[0];
    std::cout << "mem_mix: " << T << " threads, " << rounds << " rounds, seed " << seed << std::endl;
    vx_event_h launched = nullptr;
    RT_CHECK(vx_enqueue_launch(queue, &li, 0, nullptr, &launched));
    RT_CHECK(vx_event_wait_value(launched, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(launched);
    full.read(); word.read(); bytes.read(); count.read(); head.read(); slot.read(); msg.read(); flag.read(); rec.read();
    RT_CHECK(vx_queue_finish(queue, VX_TIMEOUT_INFINITE));

    std::vector<uint32_t> w_full(full.data.size()), w_word(word.data.size()), w_count(COUNTERS), w_head(head.data.size());
    std::vector<uint32_t> w_msg(msg.data.size()), w_flag(T, msgs);
    std::vector<uint8_t>  w_bytes(bytes.data.size());
    std::vector<std::map<uint32_t, uint32_t>> takers(HEADS);
    for (uint32_t g = 0; g < T; ++g) {
      const uint32_t at = apart(g, T);
      for (uint32_t i = 0; i < rounds; ++i) {
        const uint32_t p = plan(seed, g / lanes, i), last = value(i, plan_stores(p) - 1);
        if (plan_full(p)) w_full[(p >> 16) % OWN_WORDS * T + g] = last;
        else              w_word[draw(seed, g, i, 1) % OWN_WORDS * T + at] = last;
        w_bytes[draw(seed, g, i, 2) % OWN_BYTES * T + at] = byte_value(g, i);
        w_count[draw(seed, g, i, 3) % COUNTERS] += 2 * (1 + (g & 3));
        if (i % MSG_EVERY != MSG_EVERY - 1) continue;
        const uint32_t h = draw(seed, g, i, 5) % HEADS;
        ++w_head[h * HEAD_WORDS];
        ++takers[h][g + 1];
        for (uint32_t j = 0; j < MSG_WORDS; ++j)
          w_msg[(i / MSG_EVERY * MSG_WORDS + j) * T + at] = msg_value(g, i / MSG_EVERY, j);
      }
    }
    compare("whole lines", full.data, w_full);
    compare("words", word.data, w_word);
    compare("bytes", bytes.data, w_bytes);
    compare("counters", count.data, w_count);
    compare("ticket heads", head.data, w_head);
    compare("messages", msg.data, w_msg);
    compare("flags", flag.data, w_flag);
    uint32_t bad = 0;
    for (uint32_t h = 0; h < HEADS; ++h) {
      auto left = takers[h];
      for (uint32_t t = 0; t < room; ++t) {
        const uint32_t who = slot.data[size_t(h) * room + t];
        if (t >= w_head[h * HEAD_WORDS]) bad += (who != 0);
        else if (left[who]-- == 0) { ++bad; left[who] = 0; }
      }
    }
    std::cout << "tickets: " << room << " taken, " << bad << " wrong" << std::endl;
    errors += bad;
    const char* names[] = {"own store then atomic", "own store then load", "own byte", "word went back", "atomic order", "stale behind a flag", "flag never came"};
    std::vector<uint64_t> sum(REC_WORDS);
    uint32_t absent = 0;
    for (uint32_t g = 0; g < T; ++g) {
      for (uint32_t k = 0; k < REC_DONE; ++k) sum[k] += rec.data[g * REC_WORDS + k];
      absent += (rec.data[g * REC_WORDS + REC_DONE] != g + 1);
    }
    for (uint32_t k = 0; k < REC_DONE; ++k) { std::cout << names[k] << ": " << sum[k] << std::endl; errors += (sum[k] != 0); }
    std::cout << "threads that did not finish: " << absent << std::endl;
    errors += absent;
    }
  }
  vx_device_dump_perf(device, stdout);
  vx_kernel_release(kernel);
  vx_module_release(module_);
  vx_queue_release(queue);
  vx_device_release(device);
  std::cout << (errors ? "FAILED!" : "PASSED!") << std::endl;
  return errors ? 1 : 0;
}
