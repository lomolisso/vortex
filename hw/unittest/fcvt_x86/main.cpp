// Copyright © 2019-2026
// Licensed under the Apache License, Version 2.0; see LICENSE.

// VX_fcvt_unit against the conversion instructions of the host (fcvt_x86.h).
//   mix:   every conversion of the unit, a different one in almost every cycle, with
//          lanes masked off (their operands would raise flags) and pipeline stalls.
//   sweep: every half, and every STEP-th single in the five rounding modes, STEP = 1
//          being all 2^32. usage: fcvt_x86 [mix vectors] [STEP] [part] [parts]
#include "vl_simulator.h"
#include "VVX_fcvt_unit.h"
#include "fcvt_x86.h"

#include <cstdio>
#include <cstdlib>
#include <random>

#ifndef VX_CFG_XLEN
#define VX_CFG_XLEN 64
#endif

double sc_time_stamp() { return 0; }

namespace {

using namespace fcvt_x86;
constexpr bool X64 = (VX_CFG_XLEN == 64), D64 = (FLEN == 64);
constexpr uint64_t REG = X64 ? ~0ull : 0xffffffffull;

enum Op { H2S, S2H, D2S, S2D, S2I, S2U, D2I, D2U, I2S, U2S, I2D, U2D, S2L, S2LU, D2L, D2LU, L2S, LU2S, L2D, LU2D, NUM_OPS };
const char* kName[] = {"h2s", "s2h", "d2s", "s2d", "s2i", "s2u", "d2i", "d2u", "i2s", "u2s", "i2d", "u2d",
                       "s2l", "s2lu", "d2l", "d2lu", "l2s", "lu2s", "l2d", "lu2d"};
bool exists(int o) {
  const bool l = o >= S2L;
  const bool d = o == D2S || o == S2D || o == D2I || o == D2U || o == I2D || o == U2D || o == D2L || o == D2LU || o == L2D || o == LU2D;
  return (!l || X64) && (!d || D64);
}

struct Exp { uint64_t res, mask, a; uint32_t ff; uint8_t op, frm; bool live; };

struct Bench {
  vl_simulator<VVX_fcvt_unit> sim;
  uint64_t ticks = 0;
  Exp ring[64];
  uint64_t head = 0;            // enabled cycles so far
  uint64_t checked = 0, errors = 0, per_op[NUM_OPS] = {}, masked = 0, stalls = 0, switches = 0;

  Bench() { std::memset(ring, 0, sizeof(ring)); sim->enable = 1; sim->mask = 0; ticks = sim.reset(ticks); }

  Exp expect(int op, uint64_t a, int rm) {
    const uint32_t s = uint32_t(a);
    Res r{};
    uint64_t box = 0, mask = REG;
    switch (op) {
    case H2S: r = ((a | 0xffff) == REG) ? half_to_single(uint16_t(a)) : Res{0x7fc00000, 0}; box = ~0ull << 32; break;
    case S2H: r = ((a | 0xffffffff) == REG) ? single_to_half(s, rm) : Res{0x7e00, 0}; box = ~0ull << 16; break;
    case D2S: r = double_to_single(a, rm); box = ~0ull << 32; break;
    case S2D: r = single_to_double(s); break;
    case S2I: case S2U: r = single_to_int(s, op == S2I, false, rm); mask = 0xffffffff; break;
    case D2I: case D2U: r = double_to_int(a, op == D2I, false, rm); mask = 0xffffffff; break;
    case S2L: case S2LU: r = single_to_int(s, op == S2L, true, rm); break;
    case D2L: case D2LU: r = double_to_int(a, op == D2L, true, rm); break;
    case I2S: case I2D: r = int_to_float(uint64_t(int64_t(int32_t(s))), true, op == I2D, rm); box = op == I2S ? ~0ull << 32 : 0; break;
    case U2S: case U2D: r = int_to_float(s, false, op == U2D, rm); box = op == U2S ? ~0ull << 32 : 0; break;
    case L2S: case L2D: r = int_to_float(a, true, op == L2D, rm); box = op == L2S ? ~0ull << 32 : 0; break;
    default:            r = int_to_float(a, false, op == LU2D, rm); box = op == LU2S ? ~0ull << 32 : 0; break;
    }
    return {(r.bits | box) & mask, mask, a, r.ff, uint8_t(op), uint8_t(rm), true};
  }

  void drive(int op, uint64_t a, int rm, bool live) {
    const bool to_int = (op >= S2I && op <= D2U) || (op >= S2L && op <= D2LU);
    const bool of_int = (op >= I2S && op <= U2D) || op >= L2S;
    const bool dbl = op == D2I || op == D2U || op == I2D || op == U2D || op == D2L || op == D2LU || op == L2D || op == LU2D;
    sim->is_ftoi = to_int; sim->is_itof = of_int; sim->is_f2f = !to_int && !of_int;
    sim->is_signed = !(op == S2U || op == D2U || op == U2S || op == U2D || op == S2LU || op == D2LU || op == LU2S || op == LU2D);
    sim->is_int64 = op >= S2L;
    sim->src_fmt = op == H2S ? 2 : op == D2S ? 1 : dbl;      // FPU_FMT_*
    sim->dst_fmt = op == S2H ? 2 : op == S2D ? 1 : dbl;
    sim->frm = rm; sim->dataa = a; sim->mask = live;
  }

  void push(int op, uint64_t a, int rm, bool live = true) {
    drive(op, a, rm, live);
    ring[head % 64] = live ? expect(op, a, rm) : Exp{};
    sim->enable = 1;
    ticks = sim.step(ticks, 2);
    ++head;
    if (head >= LATENCY) check(ring[(head - LATENCY) % 64]);
  }
  void stall(int op, uint64_t a) {                            // other inputs, nothing may move
    drive(op, a, RUP, true);
    sim->enable = 0;
    ticks = sim.step(ticks, 2);
    ++stalls;
    if (head >= LATENCY) check(ring[(head - LATENCY) % 64], false);
  }
  void flush() { for (int i = 0; i < LATENCY; ++i) push(S2H, 0, 0, false); }

  void check(const Exp& e, bool count = true) {
    if (!e.live) return;
    checked += count;
    const uint64_t got = uint64_t(sim->result) & e.mask;
    if (got == e.res && uint32_t(sim->fflags) == e.ff) return;
    ++per_op[e.op];
    if (errors++ < 20)
      std::printf("MISMATCH %s a=%016llx frm=%u: got %016llx/%02x, host %016llx/%02x\n", kName[e.op], (unsigned long long)e.a, e.frm,
                  (unsigned long long)got, unsigned(sim->fflags), (unsigned long long)e.res, e.ff);
  }
};

uint64_t operand(std::mt19937_64& g, int op) {
  const uint64_t r = g(), k = g() % 16;
  uint32_t s = uint32_t(r);
  uint64_t d = r;
  if (op == H2S) {
    uint64_t v = ~0xffffull | (r & 0xffff);
    if (k == 0) v &= ~(1ull << (16 + r % (VX_CFG_XLEN - 16)));
    if (k == 1) v = (v & 0xffff) | (g() & ~0xffffull);
    return v & REG;
  }
  if (op == S2H || op == S2D || op == S2I || op == S2U || op == S2L || op == S2LU) {
    const int lo = op == S2H ? 127 - 27 : 127 - 3, n = op == S2H ? 45 : 70;
    if (k < 11) s = (s & 0x807fffff) | (uint32_t(lo + (r >> 32) % n) << 23);
    if (k < 4) s &= ~0u << (r >> 58) % 24;                     // few bits set: exact values and ties
    if (k == 4) s += 1 - 2 * (r >> 63) + (s & 0xff800000 ? 0 : 1);
    if (k == 14) s |= 0x7f800000;
    if (k == 15) s &= 0x807fffff;
    uint64_t v = (~0ull << 32) | s;
    if (op == S2H && X64 && g() % 16 == 0) v &= ~(1ull << (32 + r % 32));
    return v & REG;
  }
  if (op == D2S || op == D2I || op == D2U || op == D2L || op == D2LU) {
    const int lo = op == D2S ? (r & 1 ? 1023 - 152 : 1023 + 120) : 1023 - 3, n = op == D2S ? (r & 1 ? 30 : 12) : 70;
    if (k < 11) d = (d & 0x800fffffffffffffull) | (uint64_t(lo + (r >> 32) % n) << 52);
    if (k < 5) d &= ~0ull << (g() % 53);
    if (k == 14) d |= 0x7ff0000000000000ull;
    if (k == 15) d &= 0x800fffffffffffffull;
    return d;
  }
  if (k < 8) d >>= g() % 64;
  if (k < 4) d = uint64_t(int64_t(r) >> (g() % 64)) & (~0ull << (g() % 64));
  if (k == 8) d = (1ull << (g() % 64)) - (r & 1);
  return d & REG;
}

} // namespace

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  const uint64_t mix = argc > 1 ? std::strtoull(argv[1], nullptr, 0) : 3000000;
  const uint64_t step = argc > 2 ? std::strtoull(argv[2], nullptr, 0) : 4093;
  const uint64_t part = argc > 3 ? std::strtoull(argv[3], nullptr, 0) : 0, parts = argc > 4 ? std::strtoull(argv[4], nullptr, 0) : 1;
  Bench b;

  std::mt19937_64 g(0x5eed + part);
  int last = -1;
  for (uint64_t i = 0; i < mix; ++i) {
    int op;
    do op = g() % 3 ? int(g() % 4) : int(g() % NUM_OPS); while (!exists(op));
    if (g() % 8 == 0) b.stall(g() % 2, g() & REG);
    const bool live = g() % 4 != 0;
    // a masked lane carries a signalling NaN of its format
    b.push(op, live ? operand(g, op) : op == H2S ? REG & ~0x2ffull : REG & ~0x5fffffull, int(g() % 5), live);
    b.masked += !live;
    b.switches += op != last;
    last = op;
  }
  b.flush();
  std::printf("mix: %llu checked, %llu masked off, %llu stalls, %llu changes of the operation, %llu errors\n",
              (unsigned long long)b.checked, (unsigned long long)b.masked, (unsigned long long)b.stalls, (unsigned long long)b.switches, (unsigned long long)b.errors);
  if (mix && (b.checked < mix / 2 || !b.masked || !b.stalls)) { std::printf("mix ran nothing\nFAILED\n"); return 1; }

  if (step) {
    const uint64_t c0 = b.checked;
    for (int rm = 0; rm < 5; ++rm)
      for (uint32_t h = 0; h < 0x10000; ++h) b.push(H2S, REG & (~0xffffull | h), rm);
    for (int rm = 0; rm < 5; ++rm)
      for (uint64_t s = part * step; s < (1ull << 32); s += parts * step) b.push(S2H, REG & (~0xffffffffull | s), rm);
    b.flush();
    std::printf("sweep: step %llu part %llu/%llu, %llu checked, %llu errors\n", (unsigned long long)step, (unsigned long long)part,
                (unsigned long long)parts, (unsigned long long)(b.checked - c0), (unsigned long long)b.errors);
  }
  for (int o = 0; o < NUM_OPS; ++o) if (b.per_op[o]) std::printf(" %s=%llu", kName[o], (unsigned long long)b.per_op[o]);
  std::printf("fcvt_x86: xlen=%d flen=%d latency=%d checked=%llu errors=%llu\n%s\n", VX_CFG_XLEN, FLEN, LATENCY,
              (unsigned long long)b.checked, (unsigned long long)b.errors, b.errors ? "FAILED" : "PASSED");
  return b.errors != 0;
}
