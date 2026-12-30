// Fairness, stability and loss check of VX_stream_arb (see VX_stream_arb_fair_tb.sv).
#include "vl_simulator.h"
#include "VVX_stream_arb_fair_top.h"
#include <cstdio>
#include <cstdlib>
static uint64_t timestamp = 0;
double sc_time_stamp() { return timestamp; }
bool sim_trace_enabled() { return false; }
void sim_trace_enable(bool) {}
int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  vl_simulator<VVX_stream_arb_fair_top> sim;
  uint32_t cycles = argc > 1 ? atoi(argv[1]) : 100000;
  uint64_t tick = 0;
  sim->drain = 0; sim->reset = 1; tick = sim.step(tick, 8); sim->reset = 0;
  tick = sim.step(tick, 2 * (uint64_t)cycles);
  sim->drain = 1; tick = sim.step(tick, 2 * 5000);
  int bad = 0;
  constexpr int N = sizeof(sim->delivered) / 4;
  for (int c = 0; c < N; ++c) {
    bool idle = (sim->idle >> c) & 1;
    bool ok = idle && sim->errors[c] == 0 && sim->delivered[c] > cycles / 8;
    std::printf("shape %2d: delivered=%u longest wait=%u changed under stall=%u errors=%u%s%s\n", c, sim->delivered[c], sim->longest[c], sim->unstable[c], sim->errors[c], idle ? "" : " NOT DRAINED", ok ? "" : "  <-- RED");
    bad += !ok;
  }
  std::printf(bad ? "FAILED! %d shapes\n" : "PASSED!\n", bad);
  return bad != 0;
}
