// VX_serial_div at several widths and lane counts (see VX_serial_div_shapes_tb.sv).
#include "vl_simulator.h"
#include "VVX_serial_div_shapes_top.h"
#include <cstdio>
#include <cstdlib>

static uint64_t timestamp = 0;
double sc_time_stamp() { return timestamp; }
bool sim_trace_enabled() { return false; }
void sim_trace_enable(bool) {}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  vl_simulator<VVX_serial_div_shapes_top> sim;
  // all 2^17 signed and unsigned 8-bit pairs take below 2 million cycles
  uint64_t cycles = argc > 1 ? strtoull(argv[1], nullptr, 0) : 2500000;
  const int width[] = {8, 8, 32, 32, 64, 64, 33};
  sim->reset = 1;
  uint64_t tick = sim.step(0, 8);
  sim->reset = 0;
  sim.step(tick, 2 * cycles);
  int bad = 0;
  for (int c = 0; c < 7; ++c) {
    // the design's count: magnitudes, one step per bit, signs
    uint32_t steps = width[c] + 2;
    uint32_t least = (width[c] == 8) ? (1u << 17) : uint32_t(cycles / (2 * steps));
    bool ok = sim->errors[c] == 0 && sim->checked[c] >= least && sim->steps[c] == steps;
    std::printf("%2d bits: checked=%u errors=%u busy=%u cycles%s\n", width[c], sim->checked[c], sim->errors[c],
                sim->steps[c], ok ? "" : "  <-- RED");
    bad += !ok;
  }
  std::printf(bad ? "FAILED!\n" : "PASSED!\n");
  return bad != 0;
}
