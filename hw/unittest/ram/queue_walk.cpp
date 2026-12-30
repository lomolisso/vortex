// The deep queue against a std::deque, for the rate it must keep: in every cycle in
// which the queue holds something its oldest entry is on data_out, whatever was pushed
// and popped before. A queue that needs one idle cycle shows a wrong entry here.
//
// walk:   every control state reachable from reset, and from each one every legal push
//         and pop. Each path starts with one reset cycle in the middle of traffic.
// traffic: long runs with full, empty, wrapped and one-sided phases, for larger queues.

#include "Vqueue_walk.h"
#include "verilated.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <vector>

typedef std::array<uint32_t, 4> state_t;

static Vqueue_walk* dut;
static std::deque<uint32_t> model;
static std::mt19937 rng(12345);
static uint64_t cycles, compared, wrong;

static void compare() {
  size_t held = model.size(), depth = dut->depth;
  bool bad = held && (dut->data_out != model.front() || !dut->data_ok);
  compared += (held != 0);
  if (dut->whole) {
    unsigned flags = (held == 0) | (held == depth) << 1 | (held <= 2) << 2 | (held >= depth - 3) << 3;
    bad |= dut->size != held || dut->flags != flags;
  }
  if (bad && wrong++ < 5)
    printf("cycle %lu: %zu held, out %08x ok %d size %d flags %x, expected %08x\n", cycles, held, dut->data_out,
           dut->data_ok, dut->size, dut->flags, held ? model.front() : 0);
}

static void tick(bool reset, bool push, bool pop) {
  dut->reset = reset;
  dut->push = push;
  dut->pop = pop;
  dut->data_in = rng();
  dut->clk = 0;
  dut->eval();
  dut->clk = 1;
  dut->eval();
  ++cycles;
  if (reset) {
    model.clear();
  } else {
    if (push) model.push_back(dut->data_in);
    if (pop) model.pop_front();
  }
  compare();
}

static bool legal(size_t held, bool push, bool pop) {
  return (!push || pop || held < dut->depth) && (!pop || push || held > 0);
}

static state_t state() {
  state_t s;
  for (int i = 0; i < 4; ++i) s[i] = dut->state[i];
  return s;
}

static void walk() {
  struct node_t { int from; uint8_t in; uint16_t held; };
  std::vector<node_t> nodes;
  std::map<state_t, int> seen;
  size_t steps = 0;
  tick(true, false, false);
  nodes.push_back({-1, 0, 0});
  seen[state()] = 0;
  for (size_t n = 0; n < nodes.size() && !wrong; ++n) {
    std::vector<uint8_t> path;
    for (int i = n; nodes[i].from >= 0; i = nodes[i].from) path.push_back(nodes[i].in);
    for (int in = 0; in < 4; ++in) {
      if (!legal(nodes[n].held, in & 1, in & 2)) continue;
      tick(true, in & 1, false); // reset with traffic on the ports; the push must not count
      for (size_t i = path.size(); i-- > 0;) tick(false, path[i] & 1, path[i] & 2);
      tick(false, in & 1, in & 2);
      ++steps;
      if (seen.emplace(state(), nodes.size()).second) nodes.push_back({int(n), uint8_t(in), uint16_t(model.size())});
      // the control state fixes how many entries are held
      if (nodes[seen[state()]].held != model.size() && wrong++ < 5) printf("one state, two fill levels\n");
    }
  }
  printf("%zu states, %zu steps, ", nodes.size(), steps);
}

static void traffic(uint64_t length) {
  tick(true, false, false);
  while (cycles < length && wrong < 5) {
    unsigned p = rng() % 5 * 25, q = rng() % 5 * 25, run = rng() % (4 * dut->depth) + 1, beat = rng() % 7 + 1;
    bool beats = rng() % 3 == 0;
    for (unsigned i = 0; i < run; ++i) {
      bool push = beats ? i % beat == 0 : rng() % 100 < p, pop = beats ? (i / beat) & 1 : rng() % 100 < q;
      if (!legal(model.size(), push, pop)) (rng() & 1 ? push : pop) = !(rng() & 1);
      if (!legal(model.size(), push, pop)) push = pop = false;
      tick(false, push, pop);
    }
    if (rng() % 64 == 0) tick(true, rng() & 1, false);
  }
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Verilated::randReset(2);
  dut = new Vqueue_walk;
  uint64_t length = argc > 1 ? strtoull(argv[1], nullptr, 0) : 0;
  length ? traffic(length) : walk();
  printf("%lu cycles, %lu compared, %lu wrong\n", cycles, compared, wrong);
  return wrong || !compared;
}
