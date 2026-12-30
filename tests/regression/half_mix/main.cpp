// fcvt.s.h and fcvt.h.s among the other conversions, back to back in one block:
// -m 0: results of every destination register and the warp's flags, with lanes
//       masked off (their registers must keep their value and their operands,
//       which would raise flags, must raise none), static and dynamic rounding
//       modes; reference: the host's own conversion instructions (fcvt_x86.h).
// -m 1: a loop of nothing but the two instructions against the same loop of
//       fcvt.d.s / fcvt.s.d (RV32: fsgnj.s), which pass through the same port of
//       the FPU, one warp instruction per cycle at most.
// -m 2: operations next to fcvt.h.s in the encoding space, which do not exist here:
//       both models must stop at each, as they do at every other unknown encoding,
//       and must not return a wrong number. One process per encoding. SimX aborts;
//       a Verilog assertion ends the process with status 1, a runtime error with 2.
#include <vortex2.h>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "common.h"
#include "fcvt_x86.h"

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(2); \
    } \
} while (0)

namespace {

using namespace fcvt_x86;

vx_device_h dev;
vx_queue_h q;
vx_kernel_h kern;
vx_module_h mod;
bool x64;
uint32_t threads, warps, cores;

void launch(kernel_arg_t& arg, uint32_t blocks, vx_buffer_h out, void* dst, size_t size) {
  vx_launch_info_t li{};
  li.struct_size = sizeof(li);
  li.kernel = kern;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = blocks;
  li.block_dim[0] = threads;
  vx_event_h launch_ev = nullptr, read_ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
  CHECK(vx_enqueue_read(q, dst, out, 0, size, 1, &launch_ev, &read_ev));
  CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(read_ev);
  vx_event_release(launch_ev);
}

struct Want { uint64_t r[HM_OUTS]; uint32_t ff; };

Want expect(const hm_in_t& v, int rm) {
  Want w{};
  int n = 0;
  auto put = [&](Res r, uint64_t box) { w.r[n++] = r.bits | box; w.ff |= r.ff; };
  const uint64_t bh = ~0xffffull, bs = ~0ull << 32;
  const uint16_t h = uint16_t(v.h);
  const uint32_t s = uint32_t(v.s), i = uint32_t(v.i);
  const uint64_t sx = uint64_t(int64_t(int32_t(i)));
  if (x64) {
    put(half_to_single(h), bs);
    put(double_to_single(v.d, rm), bs);
    put(single_to_half(s, rm), bh);
    put(single_to_double(s), 0);
    put(single_to_half(s, RTZ), bh);
    const Res l = single_to_int(s, true, true, rm);
    put(half_to_single(h), bs);
    put(int_to_float(v.i, false, false, rm), bs);
    put(single_to_half(s, RUP), bh);
    const Res wu = double_to_int(v.d, false, false, rm);
    put(int_to_float(sx, true, true, RNE), 0);
    put(single_to_half(s, RMM), bh);
    put(l, 0);
    put(wu, 0);
    put(double_to_int(v.d, false, true, RDN), 0);
    put(single_to_int(s, true, false, RMM), 0);
  } else {
    put(half_to_single(h), bs);
    put(int_to_float(sx, true, false, rm), bs);
    put(single_to_half(s, rm), bh);
    put(int_to_float(i, false, false, rm), bs);
    put(single_to_half(s, RTZ), bh);
    const Res l = single_to_int(s, true, false, rm);
    put(half_to_single(h), bs);
    put(int_to_float(sx, true, false, RUP), bs);
    put(single_to_half(s, RUP), bh);
    const Res wu = single_to_int(s, false, false, rm);
    put(int_to_float(i, false, false, RDN), bs);
    put(single_to_half(s, RMM), bh);
    put(l, 0);
    put(wu, 0);
    put(single_to_int(s, false, false, RDN), 0);
    put(single_to_int(s, true, false, RMM), 0);
  }
  return w;
}

int run_mix(uint32_t blocks) {
  const uint32_t lanes = blocks * threads;
  const uint64_t reg = x64 ? ~0ull : 0xffffffffull;
  std::vector<hm_in_t> in(lanes);
  std::vector<uint32_t> mask(blocks);
  std::vector<hm_out_t> out(lanes);
  std::mt19937_64 g(77);
  int errors = 0;
  uint64_t off = 0, quiet = 0, loud = 0;
  for (int rm = RNE; rm <= RMM; ++rm) {
    for (uint32_t b = 0; b < blocks; ++b) {
      const uint32_t all = threads == 32 ? ~0u : (1u << threads) - 1;
      do mask[b] = uint32_t(g()) & all; while (!mask[b]);
      if (b % 8 == 0) mask[b] = all;
      const int kind = b % 3; // 0: nothing may raise a flag; 1: one lane may; 2: any lane
      const uint32_t one = uint32_t(g() % threads);
      for (uint32_t t = 0; t < threads; ++t) {
        hm_in_t v;
        if (!((mask[b] >> t) & 1)) {                          // signalling NaNs and an inexact integer
          v = {0x7c01, 0x7f800001, 0x7ff0000000000001ull, 0x7ffffffffffffffdull};
        } else if (kind == 0 || (kind == 1 && t != one)) {    // small integers: exact in every format
          const int n = int(g() % 1024);
          v.s = as<uint32_t>(float(n));
          v.d = as<uint64_t>(double(n));
          v.h = single_to_half(uint32_t(v.s), RNE).bits;
          v.i = uint64_t(g() % 65536);
        } else {
          const uint64_t r = g();
          v.h = r & 0xffff;
          uint32_t s = uint32_t(r >> 16);
          if (r >> 62) s = (s & 0x807fffff) | (uint32_t(127 - 27 + g() % 45) << 23);
          if (r >> 62 == 1) s &= 0xfffff000;
          v.s = s;
          v.d = g();
          if (g() % 4) v.d = (v.d & 0x800fffffffffffffull) | ((1023 - 40 + g() % 100) << 52);
          v.i = g() >> (g() % 64);
        }
        v.h |= ~0xffffull;
        v.s |= ~0ull << 32;
        v.h &= reg; v.s &= reg; v.i &= reg;
        in[b * threads + t] = v;
      }
    }
    kernel_arg_t arg{};
    arg.op = HM_MIX;
    arg.rm = uint32_t(rm);
    vx_buffer_h bi = nullptr, bm = nullptr, bo = nullptr;
    CHECK(vx_buffer_create(dev, lanes * sizeof(hm_in_t), VX_MEM_READ, &bi));
    CHECK(vx_buffer_create(dev, blocks * sizeof(uint32_t), VX_MEM_READ, &bm));
    CHECK(vx_buffer_create(dev, lanes * sizeof(hm_out_t), VX_MEM_WRITE, &bo));
    CHECK(vx_buffer_address(bi, &arg.in_addr));
    CHECK(vx_buffer_address(bm, &arg.mask_addr));
    CHECK(vx_buffer_address(bo, &arg.out_addr));
    CHECK(vx_enqueue_write(q, bi, 0, in.data(), lanes * sizeof(hm_in_t), 0, nullptr, nullptr));
    CHECK(vx_enqueue_write(q, bm, 0, mask.data(), blocks * sizeof(uint32_t), 0, nullptr, nullptr));
    launch(arg, blocks, bo, out.data(), lanes * sizeof(hm_out_t));
    vx_buffer_release(bi);
    vx_buffer_release(bm);
    vx_buffer_release(bo);

    for (uint32_t b = 0; b < blocks; ++b) {
      uint32_t ff = 0;
      for (uint32_t t = 0; t < threads; ++t)
        if ((mask[b] >> t) & 1) ff |= expect(in[b * threads + t], rm).ff;
      ff ? ++loud : ++quiet;
      for (uint32_t t = 0; t < threads; ++t) {
        const uint32_t i = b * threads + t;
        const bool on = (mask[b] >> t) & 1;
        off += !on;
        const Want w = expect(in[i], rm);
        for (int k = 0; k < HM_OUTS; ++k) {
          const uint64_t e = (on ? w.r[k] : HM_SENTINEL) & reg;
          if (out[i].r[k] != e && errors++ < 12)
            std::printf("*** rm=%d block %u lane %u %s result %d: expected 0x%llx, actual 0x%llx\n", rm, b, t, on ? "on" : "off", k,
                        (unsigned long long)e, (unsigned long long)out[i].r[k]);
        }
        if (out[i].fflags != ff && errors++ < 12)
          std::printf("*** rm=%d block %u lane %u: expected fflags 0x%x, actual 0x%x\n", rm, b, t, ff, out[i].fflags);
      }
    }
  }
  std::printf("half_mix: %u blocks x 5 modes x %d conversions, %llu lanes masked off, %llu blocks without a flag, %llu with, %d errors\n", blocks,
              HM_OUTS, (unsigned long long)off, (unsigned long long)quiet, (unsigned long long)loud, errors);
  if (!off || !quiet || !loud) { std::printf("a case never ran\n"); ++errors; }
  return errors;
}

double run_rate(uint32_t op, uint32_t passes) {
  const uint32_t blocks = warps * cores;
  std::vector<uint64_t> t(2 * blocks);
  kernel_arg_t arg{};
  arg.op = op;
  arg.passes = passes;
  vx_buffer_h bo = nullptr;
  CHECK(vx_buffer_create(dev, t.size() * 8, VX_MEM_WRITE, &bo));
  CHECK(vx_buffer_address(bo, &arg.out_addr));
  launch(arg, blocks, bo, t.data(), t.size() * 8);
  vx_buffer_release(bo);
  // The rate while every warp runs its loop, per core.
  uint64_t first = ~0ull, last = 0;
  for (uint32_t b = 0; b < blocks; ++b) {
    if (t[2 * b] < first) first = t[2 * b];
    if (t[2 * b + 1] > last) last = t[2 * b + 1];
  }
  const double rate = double(warps) * passes * HM_UNROLL / double(last - first);
  std::printf("%s loop: %llu cycles, %.4f warp instructions per cycle\n", op == HM_RATE_HALF ? "half" : "other",
              (unsigned long long)(last - first), rate);
  return rate;
}

void open_device(const char* kernel_file) {
  CHECK(vx_device_open(0, &dev));
  uint64_t isa = 0, v = 0;
  CHECK(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa));
  x64 = VX_ISA_ARCH(isa) == 64;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &v)); threads = uint32_t(v);
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &v)); warps = uint32_t(v);
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &v)); cores = uint32_t(v);
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CHECK(vx_queue_create(dev, &qi, &q));
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, "main", &kern));
}

int run_refuse(const char* kernel_file) {
  static const struct { uint32_t funct7, rs2; bool exists; const char* name; } list[] = {
#define X(f7, r2, ok, name) {f7, r2, ok != 0, name},
    HM_NEIGHBOURS
#undef X
  };
  int errors = 0;
  for (const auto& e : list) {
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
      const rlimit none = {0, 0};
      setrlimit(RLIMIT_CORE, &none);
      open_device(kernel_file);
      kernel_arg_t arg{};
      arg.op = HM_REFUSE;
      arg.rm = HM_ENC(e.funct7, e.rs2);
      uint64_t r = 0;
      vx_buffer_h bo = nullptr;
      CHECK(vx_buffer_create(dev, sizeof(r), VX_MEM_WRITE, &bo));
      CHECK(vx_buffer_address(bo, &arg.out_addr));
      launch(arg, 1, bo, &r, sizeof(r));
      std::printf("%s of 1.5 returned 0x%llx\n", e.name, (unsigned long long)r);
      std::fflush(stdout);
      _exit(0);
    }
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid) { std::printf("*** no process\n"); return 1; }
    const bool done = WIFEXITED(st) && WEXITSTATUS(st) == 0, stopped = (WIFSIGNALED(st) && WTERMSIG(st) == SIGABRT) || (WIFEXITED(st) && WEXITSTATUS(st) == 1);
    if (e.exists ? !done : !stopped) {
      std::printf("*** %s (funct7 0x%x, rs2 %u): expected %s, status 0x%x\n", e.name, e.funct7, e.rs2, e.exists ? "a result" : "the simulator to stop", st);
      ++errors;
    }
  }
  return errors;
}

} // namespace

int main(int argc, char** argv) {
  const char* kernel_file = "kernel.vxbin";
  int mode = 0, c;
  uint32_t n = 0;
  while ((c = getopt(argc, argv, "k:m:n:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'm': mode = std::atoi(optarg); break;
    case 'n': n = std::atoi(optarg); break;
    default: std::printf("Usage: [-k kernel] [-m 0 results | 1 rate | 2 unknown encodings] [-n blocks or passes] [-h]\n"); return c == 'h' ? 0 : -1;
    }
  }
  if (mode == 2) {
    const int errors = run_refuse(kernel_file);
    std::printf(errors ? "Found %d errors!\nFAILED!\n" : "PASSED!\n", errors);
    return errors != 0;
  }
  open_device(kernel_file);

  int errors = 0;
  if (mode == 0) {
    errors = run_mix(n ? n : 96);
  } else {
    const uint32_t passes = n ? n : 500;
    const double other = run_rate(HM_RATE_OTHER, passes), half = run_rate(HM_RATE_HALF, passes);
    // Same port, same pipeline: the two instructions may cost no cycle more.
    if (half < other * 0.99) { std::printf("*** the half loop is slower than the other one\n"); ++errors; }
  }
  vx_device_dump_perf(dev, stdout);
  vx_kernel_release(kern);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  if (errors) { std::printf("Found %d errors!\nFAILED!\n", errors); return 1; }
  std::printf("PASSED!\n");
  return 0;
}
