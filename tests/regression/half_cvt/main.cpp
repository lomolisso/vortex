// fcvt.s.h and fcvt.h.s: every half value, and single values on, beside and
// between the halves in the five rounding modes, with flags and badly boxed
// operands, against a reference computed here from the exact values (not
// softfloat, which the simulators share). Then the ways software reaches the two
// instructions: the kernel library's functions, the compiler's _Float16 helpers
// and __half, whose results must equal the header's own integer code on the host,
// as must those of the __half operations on every triple of special values.
#include <vortex2.h>
#include "common.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", \
                     __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr uint32_t NV = 0x10, OF = 0x04, UF = 0x02, NX = 0x01;
enum { RNE, RTZ, RDN, RUP, RMM };

struct Ref { uint32_t bits, fflags; };

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float value(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

Ref ref_s_h(uint16_t h) {
  const uint32_t s = (h >> 15) << 31, e = (h >> 10) & 31, m = h & 0x3ff;
  if (e == 31) return m ? Ref{0x7fc00000, (m & 0x200) ? 0 : NV} : Ref{s | 0x7f800000, 0};
  const double v = e ? std::ldexp(1024.0 + m, int(e) - 25) : std::ldexp(double(m), -24);
  return {s | bits(float(v)), 0};
}

// v >= 0 in units of the quantum, rounded to an integer.
double round_to(double v, bool neg, int rm) {
  const double n = std::floor(v), r = v - n;
  switch (rm) {
  case RNE: return r > 0.5 || (r == 0.5 && std::fmod(n, 2.0) != 0) ? n + 1 : n;
  case RMM: return r >= 0.5 ? n + 1 : n;
  case RDN: return r > 0 && neg ? n + 1 : n;
  case RUP: return r > 0 && !neg ? n + 1 : n;
  default:  return n;
  }
}

Ref ref_h_s(uint32_t u, int rm) {
  const bool neg = u >> 31;
  const uint32_t s = neg ? 0x8000 : 0, a = u & 0x7fffffff;
  if (a > 0x7f800000) return {0x7e00, (a & 0x400000) ? 0 : NV};
  if (a == 0x7f800000) return {s | 0x7c00, 0};
  if (a == 0) return {s, 0};
  const double v = std::fabs(double(value(u)));
  const int exp = std::ilogb(v);
  // Tiny: below the smallest normal even when rounded with no lower exponent bound.
  const bool tiny = std::ldexp(round_to(std::ldexp(v, 10 - exp), neg, rm), exp - 10) < std::ldexp(1.0, -14);
  const int q = (exp < -14 ? -14 : exp) - 10;
  const double units = std::ldexp(v, -q), n = round_to(units, neg, rm);
  const double r = std::ldexp(n, q);
  if (r >= 65536.0) {
    const bool inf = rm == RNE || rm == RMM || (rm == RUP && !neg) || (rm == RDN && neg);
    return {s | (inf ? 0x7c00u : 0x7bffu), OF | NX};
  }
  const uint32_t ff = n == units ? 0 : NX | (tiny ? UF : 0);
  if (r == 0) return {s, ff};
  const int re = std::ilogb(r);
  const uint32_t code = re < -14 ? uint32_t(std::ldexp(r, 24))
                                 : uint32_t((re + 15) << 10) + uint32_t(std::ldexp(r, 10 - re)) - 1024;
  return {s | code, ff};
}

const char* op_names[] = {"fcvt.s.h", "fcvt.h.s", "vx_fcvt_s_h", "vx_fcvt_h_s", "_Float16 extend", "_Float16 trunc", "__half to float", "float to __half", "__half operations"};

struct Bench {
  vx_device_h dev;
  vx_queue_h q;
  vx_kernel_h kern;
  bool x64;
  uint32_t threads;
  int errors = 0;
  uint64_t checked = 0;

  // An operand register: the value NaN-boxed above its width.
  uint64_t box_h(uint32_t h) const { return (x64 ? ~0xffffull : 0xffff0000ull) | (h & 0xffff); }
  uint64_t box_s(uint32_t s) const { return (x64 ? ~0ull << 32 : 0) | s; }
  bool half_boxed(uint64_t v) const { return box_h(uint32_t(v)) == v; }
  bool single_boxed(uint64_t v) const { return box_s(uint32_t(v)) == v; }

  Ref expect(uint32_t op, int rm, uint64_t in) const {
    switch (op) {
    case HC_FCVT_S_H:   return half_boxed(in) ? ref_s_h(uint16_t(in)) : Ref{0x7fc00000, 0};
    case HC_FCVT_H_S:   return single_boxed(in) ? ref_h_s(uint32_t(in), rm) : Ref{0x7e00, 0};
    case HC_LIB_S_H:
    case HC_F16_EXTEND: return {ref_s_h(uint16_t(in)).bits, 0};
    case HC_LIB_H_S:
    case HC_F16_TRUNC:  return {ref_h_s(uint32_t(in), RNE).bits, 0};
    case HC_CUDA_H2F:   return {bits(vx_cuda_fp::f16_to_f32(uint16_t(in))), 0};
    case HC_CUDA_OPS:   return {cuda_op(in), 0};
    default:            return {vx_cuda_fp::from_f32<vx_cuda_fp::fmt_f16>(value(uint32_t(in))), 0};
    }
  }

  // block: work items per warp. With one, an item's flags are its own; otherwise
  // the flags of the block's items are merged.
  void run(uint32_t op, int rm, std::vector<uint64_t> in, uint32_t block) {
    while (in.size() % block) in.push_back(in.back());
    const uint32_t count = in.size();
    std::vector<hc_out_t> out(count);
    vx_buffer_h src = nullptr, dst = nullptr;
    kernel_arg_t arg{};
    arg.op = op;
    arg.rm = rm;
    CHECK(vx_buffer_create(dev, count * sizeof(uint64_t), VX_MEM_READ, &src));
    CHECK(vx_buffer_create(dev, count * sizeof(hc_out_t), VX_MEM_WRITE, &dst));
    CHECK(vx_buffer_address(src, &arg.src_addr));
    CHECK(vx_buffer_address(dst, &arg.dst_addr));
    CHECK(vx_enqueue_write(q, src, 0, in.data(), count * sizeof(uint64_t), 0, nullptr, nullptr));
    vx_launch_info_t li{};
    li.struct_size = sizeof(li);
    li.kernel      = kern;
    li.args_host   = &arg;
    li.args_size   = sizeof(arg);
    li.ndim        = 1;
    li.grid_dim[0] = count / block;
    li.block_dim[0]= block;
    vx_event_h launch_ev = nullptr, read_ev = nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(q, out.data(), dst, 0, count * sizeof(hc_out_t), 1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(src);
    vx_buffer_release(dst);

    int bad = 0;
    for (uint32_t b = 0; b < count; b += block) {
      uint32_t ff = 0;
      for (uint32_t i = b; i < b + block; ++i) ff |= expect(op, rm, in[i]).fflags;
      for (uint32_t i = b; i < b + block; ++i) {
        uint64_t e = expect(op, rm, in[i]).bits;
        if (op == HC_FCVT_S_H) e = box_s(uint32_t(e));
        if (op == HC_FCVT_H_S) e = box_h(uint32_t(e));
        if (out[i].result != e || out[i].fflags != ff) {
          if (bad++ < 8)
            std::printf("*** %s rm=%d a=0x%llx: expected 0x%llx/fflags 0x%x, actual 0x%llx/fflags 0x%x\n", op_names[op], rm,
                        (unsigned long long)in[i], (unsigned long long)e, ff, (unsigned long long)out[i].result, out[i].fflags);
        }
      }
    }
    checked += count;
    errors += bad;
    std::printf("%-16s rm=%d block=%u: %u values, %d errors\n", op_names[op], rm, block, count, bad);
  }
};

// Singles at the edges of what a half can hold, both signs.
std::vector<uint32_t> edge_singles() {
  std::vector<uint32_t> v = {0x00000000, 0x00000001, 0x007fffff, 0x00800000, 0x7f7fffff, 0x7f800000,
                             0x7fc00000, 0x7f800001, 0x7fa00000, 0x7fc01234, 0x7fffffff};
  for (uint32_t c : {0x33000000,   // half the smallest subnormal
                     0x33800000,   // the smallest subnormal
                     0x33c00000,   // a tie between the first two
                     0x387fc000,   // the largest subnormal
                     0x387fe000,   // the tie below the smallest normal
                     0x387ff000,   // where rounding at full precision reaches it
                     0x38800000,   // the smallest normal
                     0x3f800000, 0x3f801000, 0x3f803000,  // one and two ties
                     0x477fe000,   // the largest half
                     0x477ff000,   // the tie to overflow
                     0x47800000, 0x4b000000})
    for (int d = -2; d <= 2; ++d) v.push_back(c + d);
  const size_t n = v.size();
  for (size_t i = 0; i < n; ++i) v.push_back(v[i] | 0x80000000u);
  return v;
}

} // namespace

int main(int argc, char** argv) {
  const char* kernel_file = "kernel.vxbin";
  uint32_t num_random = 4096;
  int c;
  while ((c = getopt(argc, argv, "k:n:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'n': num_random = std::atoi(optarg); break;
    default:
      std::printf("Usage: [-k kernel] [-n random singles per rounding mode] [-h]\n");
      return (c == 'h') ? 0 : -1;
    }
  }

  Bench b{};
  CHECK(vx_device_open(0, &b.dev));
  uint64_t isa = 0, threads = 0;
  CHECK(vx_device_query(b.dev, VX_CAPS_ISA_FLAGS, &isa));
  CHECK(vx_device_query(b.dev, VX_CAPS_NUM_THREADS, &threads));
  b.x64 = VX_ISA_ARCH(isa) == 64;
  b.threads = threads;
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CHECK(vx_queue_create(b.dev, &qi, &b.q));
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(b.dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, "main", &b.kern));

  std::vector<uint64_t> halves, halves_plain;
  for (uint32_t h = 0; h < 0x10000; ++h) {
    halves.push_back(b.box_h(h));
    halves_plain.push_back(h);
  }
  std::vector<uint64_t> bad_h, bad_s;
  for (int k = 16; k < (b.x64 ? 64 : 32); ++k) bad_h.push_back(b.box_h(0x3c00) & ~(1ull << k));
  bad_h.push_back(0x3c00);
  for (int k = 32; k < 64 && b.x64; ++k) bad_s.push_back(b.box_s(0x3f800000) & ~(1ull << k));

  std::vector<uint64_t> edges, singles;
  for (uint32_t s : edge_singles()) edges.push_back(b.box_s(s));
  std::mt19937 rng(20);
  for (uint32_t i = 0; i < num_random; ++i) {
    uint32_t s = rng();
    if (i % 4) s = (s & 0x807fffff) | ((127 - 27 + rng() % 45) << 23); // around the half range
    if (i % 4 == 1) s &= 0xfffff000;                                   // on a half or a tie
    singles.push_back(b.box_s(s));
  }

  b.run(HC_FCVT_S_H, RNE, halves, b.threads);
  for (int rm = RNE; rm <= RMM; ++rm) {
    std::vector<uint64_t> nans;                                       // the only halves that can raise a flag
    for (uint32_t h : {0x0000, 0x0001, 0x03ff, 0x7bff, 0x7c00, 0x7c01, 0x7dff, 0x7e00, 0x7fff, 0xfc00, 0xfc01, 0xfe00}) nans.push_back(b.box_h(h));
    nans.insert(nans.end(), bad_h.begin(), bad_h.end());
    b.run(HC_FCVT_S_H, rm, nans, 1);
    auto one = edges;
    one.insert(one.end(), bad_s.begin(), bad_s.end());
    b.run(HC_FCVT_H_S, rm, one, 1);
    b.run(HC_FCVT_H_S, rm, singles, b.threads);
  }
  auto all = edges;
  all.insert(all.end(), singles.begin(), singles.end());
  for (uint32_t op : {HC_LIB_S_H, HC_F16_EXTEND, HC_CUDA_H2F}) b.run(op, RNE, halves_plain, b.threads);
  for (uint32_t op : {HC_LIB_H_S, HC_F16_TRUNC, HC_CUDA_F2H}) b.run(op, RNE, all, b.threads);

  // NaNs of both signs, quiet and signalling, with and without a payload.
  const uint16_t sp[] = {0x7e00, 0xfe00, 0x7c01, 0xfc01, 0x7dff, 0x7e55, 0xffff, 0x7fff, 0x7c00, 0xfc00,
                         0x0000, 0x8000, 0x0001, 0x83ff, 0x3c00, 0xbc00, 0x7bff, 0x5555};
  // One launch per operation: the compiler can move the body of a divergent
  // switch case behind the vx_join that ends it, and the case then never runs.
  for (uint64_t op = 0; op < HC_CUDA_NUM_OPS; ++op) {
    std::vector<uint64_t> ops;
    for (uint64_t a : sp)
      for (uint64_t b_ : sp)
        for (uint64_t c_ : sp) {
          if ((op != 5 && op != 13) && c_ != sp[0]) continue;
          ops.push_back(op << 48 | c_ << 32 | b_ << 16 | a);
        }
    b.run(HC_CUDA_OPS, RNE, ops, b.threads);
  }

  vx_kernel_release(b.kern);
  vx_module_release(mod);
  vx_queue_release(b.q);
  vx_device_release(b.dev);

  std::printf("half_cvt: xlen=%d, %llu values\n", b.x64 ? 64 : 32, (unsigned long long)b.checked);
  if (b.errors) {
    std::printf("Found %d errors!\nFAILED!\n", b.errors);
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
