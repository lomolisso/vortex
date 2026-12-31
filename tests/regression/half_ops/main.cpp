// The half-precision operations of vx_cuda_fp.h on the device against a
// reference that shares no code with the header: the exact result in 113-bit
// arithmetic, kept to a float by round-to-odd and rounded once to a half by the
// host's own vcvtps2ph; maximum, minimum and comparisons from CUDA's description:
// one NaN gives the other operand, +0 > -0, the _nan forms and arithmetic give the
// canonical NaN 0x7fff, a comparison with a NaN is false, its u form true.
#include <vortex2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <unistd.h>
#include <vector>
#include "common.h"

#define CHECK(expr) do { \
    vx_result_t _r = (expr); \
    if (_r != VX_SUCCESS) { \
        std::fprintf(stderr, "FAIL %s:%d: '%s' returned %s\n", __FILE__, __LINE__, #expr, vx_result_string(_r)); \
        std::exit(1); \
    } \
} while (0)

namespace {

__extension__ typedef __float128 Q;

const char* const names[] = {
#define X(n, e) #n,
  HO_OPS(X)
#undef X
};

uint32_t f_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
bool nan(uint16_t h) { return (h & 0x7fff) > 0x7c00; }

double value(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const double v = e == 31 ? INFINITY : e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
  return h >> 15 ? -v : v;
}

// x to a float whose last bit is set if anything was lost.
float to_odd(Q x) {
  float f = float(x);
  if (std::isinf(f) || Q(f) == x) return f;
  uint32_t u = f_bits(f);
  if ((x < 0 ? -Q(f) : Q(f)) > (x < 0 ? -x : x)) --u;
  return bits_f(u | 1);
}

uint32_t to_half(float f) {
  if (std::isnan(f)) return 0x7fff;
  return uint32_t(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0));
}

float quotient(double a, double b) {
  if (b == 0 || std::isinf(a) || std::isinf(b)) return float(a / b);
  if (a == 0) return float(a / b);
  const Q x = a < 0 ? -a : a, y = b < 0 ? -b : b;
  float q = float(double(x) / double(y));
  if (Q(q) * y > x) q = bits_f(f_bits(q) - 1);
  if (Q(q) * y != x) q = bits_f(f_bits(q) | 1);
  return (a < 0) != (b < 0) ? -q : q;
}

float root(double a) {
  if (!(a > 0) || std::isinf(a)) return float(std::sqrt(a));
  float r = float(std::sqrt(a));
  if (Q(r) * r > Q(a)) r = bits_f(f_bits(r) - 1);
  if (Q(r) * r != Q(a)) r = bits_f(f_bits(r) | 1);
  return r;
}

Q exact(int op, uint16_t a, uint16_t b, uint16_t c) {
  const Q x = value(a), y = value(b), z = value(c);
  switch (op) {
  case HO_ADD: return x + y;
  case HO_SUB: return x - y;
  case HO_MUL: return x * y;
  default:     return x * y + z;
  }
}

uint32_t larger(uint16_t a, uint16_t b, bool max) {
  const double x = value(a), y = value(b);
  if (x == y) return (std::signbit(x) == max) ? b : a;   // only the two zeros differ here
  return (x > y) == max ? a : b;
}

uint32_t expect(int op, uint64_t in) {
  const uint16_t a = uint16_t(in), b = uint16_t(in >> 16), c = uint16_t(in >> 32);
  const bool na = nan(a), nb = nan(b), nc = nan(c);
  switch (op) {
  case HO_ADD: case HO_SUB: case HO_MUL:
    return na || nb ? 0x7fff : to_half(to_odd(exact(op, a, b, c)));
  case HO_FMA:
    return na || nb || nc ? 0x7fff : to_half(to_odd(exact(op, a, b, c)));
  case HO_MACF: {                                        // the product of two halves is exact in a float
    const float f = na || nb || nc ? NAN : float(exact(op, a, b, c));
    return std::isnan(f) ? 0x7fc00000 : f_bits(f);
  }
  case HO_DIV: return na || nb ? 0x7fff : to_half(quotient(value(a), value(b)));
  case HO_SQRT: return na ? 0x7fff : to_half(root(value(a)));
  case HO_MAX: case HO_MIN:
    if (na || nb) return na && nb ? 0x7fff : na ? b : a;
    return larger(a, b, op == HO_MAX);
  case HO_MAXN: case HO_MINN: return na || nb ? 0x7fff : larger(a, b, op == HO_MAXN);
  case HO_CMP: case HO_CMPU: {
    if (na || nb) return op == HO_CMP ? 0 : 63;
    const double x = value(a), y = value(b);
    return (x == y) | (x != y) << 1 | (x < y) << 2 | (x <= y) << 3 | (x > y) << 4 | (x >= y) << 5;
  }
  default: return uint32_t(_mm_cvtsi128_si32(_mm_castps_si128(_mm_cvtph_ps(_mm_cvtsi32_si128(a)))));  // with its payload
  }
}

std::vector<uint64_t> operands(int op, uint32_t count) {
  static const uint16_t sp[] = {0x0000, 0x0001, 0x0002, 0x03ff, 0x0400, 0x0401, 0x07ff, 0x3800, 0x3bff, 0x3c00, 0x3c01, 0x3fff,
                                0x4000, 0x5555, 0x7800, 0x7bfe, 0x7bff, 0x7c00, 0x7c01, 0x7dff, 0x7e00, 0x7fff};
  const int n = sizeof(sp) / sizeof(sp[0]);
  std::vector<uint64_t> v;
  if (op == HO_SQRT || op == HO_TOF) {
    for (uint64_t h = 0; h < 0x10000; ++h) v.push_back(h);
    return v;
  }
  std::mt19937_64 g(5 + op);
  for (int i = 0; i < 4 * n * n; ++i) {                  // every pair with every sign
    const uint64_t a = sp[i / 4 / n] | (i & 1) << 15, b = sp[i / 4 % n] | (i & 2) << 14;
    v.push_back(a | b << 16 | uint64_t(sp[g() % n] | (g() & 1) << 15) << 32);
  }
  while (v.size() < count) {
    const uint64_t r = g();
    uint16_t a = uint16_t(r), b = uint16_t(r >> 16), c = uint16_t(r >> 32);
    switch (r >> 62) {
    case 0: break;
    case 1:                                              // exponents close to each other
      b = uint16_t((b & 0x83ff) | ((a & 0x7c00) + ((r >> 48) % 3 << 10)) % 0x7c00);
      break;
    case 2:                                              // a result among the subnormals
      a = uint16_t((a & 0x83ff) | (r >> 48) % 16 << 10);
      b = uint16_t((b & 0x83ff) | (op == HO_DIV ? 30 - (r >> 52) % 12 : (r >> 52) % 16) << 10);
      c = uint16_t((c & 0x83ff) | (r >> 56) % 3 << 10);
      break;
    default:                                             // c cancels the product, or all but its low bits
      a = uint16_t((a & 0x83ff) | (8 + (r >> 48) % 14) << 10);
      b = uint16_t((b & 0x83ff) | (8 + (r >> 52) % 14) << 10);
      c = uint16_t(to_half(float(-value(a) * value(b))) + (r >> 56) % 3 - 1);
    }
    v.push_back(a | uint64_t(b) << 16 | uint64_t(c) << 32);
  }
  return v;
}

} // namespace

int main(int argc, char** argv) {
  const char* kernel_file = "kernel.vxbin";
  uint32_t count = 8192;
  int c;
  while ((c = getopt(argc, argv, "k:n:h")) != -1) {
    switch (c) {
    case 'k': kernel_file = optarg; break;
    case 'n': count = std::atoi(optarg); break;
    default: std::printf("Usage: [-k kernel] [-n operands per operation] [-h]\n"); return c == 'h' ? 0 : -1;
    }
  }
  vx_device_h dev;
  vx_queue_h q;
  vx_module_h mod;
  vx_kernel_h kern;
  uint64_t threads = 0;
  CHECK(vx_device_open(0, &dev));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &threads));
  vx_queue_info_t qi = { sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0 };
  CHECK(vx_queue_create(dev, &qi, &q));
  CHECK(vx_module_load_file(dev, kernel_file, &mod));
  CHECK(vx_module_get_kernel(mod, "main", &kern));

  int errors = 0;
  uint64_t checked = 0;
  for (int op = 0; op < HO_NUM; ++op) {
    auto in = operands(op, count);
    while (in.size() % threads) in.push_back(in[in.size() % 7]);
    std::vector<uint32_t> out(in.size());
    kernel_arg_t arg{};
    arg.op = op;
    vx_buffer_h bi = nullptr, bo = nullptr;
    CHECK(vx_buffer_create(dev, in.size() * 8, VX_MEM_READ, &bi));
    CHECK(vx_buffer_create(dev, out.size() * 4, VX_MEM_WRITE, &bo));
    CHECK(vx_buffer_address(bi, &arg.in_addr));
    CHECK(vx_buffer_address(bo, &arg.out_addr));
    CHECK(vx_enqueue_write(q, bi, 0, in.data(), in.size() * 8, 0, nullptr, nullptr));
    vx_launch_info_t li{};
    li.struct_size = sizeof(li);
    li.kernel = kern;
    li.args_host = &arg;
    li.args_size = sizeof(arg);
    li.ndim = 1;
    li.grid_dim[0] = in.size() / threads;
    li.block_dim[0] = threads;
    vx_event_h launch_ev = nullptr, read_ev = nullptr;
    CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &launch_ev));
    CHECK(vx_enqueue_read(q, out.data(), bo, 0, out.size() * 4, 1, &launch_ev, &read_ev));
    CHECK(vx_event_wait_value(read_ev, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(read_ev);
    vx_event_release(launch_ev);
    vx_buffer_release(bi);
    vx_buffer_release(bo);

    int bad = 0;
    size_t nans = 0, subs = 0;
    for (size_t i = 0; i < in.size(); ++i) {
      const uint32_t e = expect(op, in[i]);
      nans += nan(uint16_t(in[i])) || nan(uint16_t(in[i] >> 16));
      subs += op < HO_MAX && (e & 0x7fff) && !(e & 0x7c00);
      if (out[i] != e && bad++ < 6)
        std::printf("*** %s a=%04x b=%04x c=%04x: expected 0x%x, actual 0x%x\n", names[op], unsigned(in[i] & 0xffff),
                    unsigned(in[i] >> 16 & 0xffff), unsigned(in[i] >> 32 & 0xffff), e, out[i]);
    }
    std::printf("%-5s %zu operands, %zu with a NaN, %zu subnormal results, %d errors\n", names[op], in.size(), nans, subs, bad);
    if (!nans || (op < HO_SQRT && !subs)) { std::printf("*** a case never ran\n"); ++bad; }
    errors += bad;
    checked += in.size();
  }
  vx_kernel_release(kern);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  std::printf("half_ops: %llu results\n", (unsigned long long)checked);
  if (errors) { std::printf("Found %d errors!\nFAILED!\n", errors); return 1; }
  std::printf("PASSED!\n");
  return 0;
}
