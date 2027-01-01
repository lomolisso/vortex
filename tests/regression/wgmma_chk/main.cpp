// wgmma_chk: random programs around WGMMA, every warp with its own list of
// operations (kernel.cpp is an interpreter).
//
//   -m rand    warpgroups with independent random operands, descriptors, warp
//              delays (up to thousands of cycles), fences and barriers next to
//              the wgmmas; the operand memory is rewritten under the same
//              descriptors by stores or by bulk copies
//   -m cross   the same, and the issue slots meet the warpgroups' wgmmas in
//              opposite order
//   -m exit    more blocks than fit; half of them leave with wgmmas in flight
//   -m stress  warpgroups stream wgmmas while the other warps do -x lsh|lgl|
//              ssh|ash|tma|bst|sfl|lfl (or idle); prints the longest single access
//   -m late    three warps of a warpgroup issue -c wgmmas and then a bar.sync,
//              the fourth warp issues its wgmmas thousands of cycles later
//   -m mix     one warp of each warpgroup is late with its wgmma because it does
//              -x KIND first, the others do KIND after theirs (KIND,KIND2: the
//              late warp KIND2; none given: random kinds, no bar.sync)
//   -m hot     accumulators are read or written right behind a wgmma, without a
//              wait, while the warps compute with every unit; the results of the
//              computation are compared with this host's
//   -m behind  a wgmma, a read of the clock, one instruction, a read of the clock:
//              at least 8 cycles between the two reads if the instruction names an
//              accumulator (the last micro-op writes its bank eight cycles after
//              its issue, the first clock read may issue one cycle after it)
//   -m formats chains of eight wgmmas of different types and widths, back to back on
//              the same registers, warps skewed, a commit behind each or behind all,
//              the registers read with and without a wait_group. -g 1 with -L 1: a
//              chain takes at most 10 % more than the sum of the longer of each
//              wgmma's micro-ops and rows
//   -m rate    cycles per wgmma at random warp skews, layouts and majors
//   -m hold    a warp holds back its wgmma until another warpgroup's completed
//   -m turns   as hold, in both directions for -c steps: the late warps of two
//              warpgroups take turns, each issues its next wgmma only when the
//              other's is complete, while the other six warps run ahead
//   -m lead    the warps of a warpgroup run ahead of one of them, warps 1-3 by 64
//              wgmmas and warp 0 by the 6 it may, into a bar.sync that the late
//              warp executes before its own
//   -m mixed   one warp runs one wgmma ahead and reads registers that only the
//              finished one before wrote, in front of the others' bar.sync
//   -m groups  24 wgmmas with a commit each, warps -c cycles apart: wait_group N
//              returns with the wgmma N before the last, for N of 7 to 0
//   -m edge    -c times a commit at every distance from its wgmma, so in the
//              cycle in which it completes as well
//   -m unequal one warp has another descriptor than the other three of its
//              warpgroup: the simulator must stop with a message
//   -t pair -n N -a k|mn -b k|mn    fixed instead of random per launch
//   -w warps per block, -g tensor warpgroups, -b blocks, -S shared bytes
//   -r launches from -i on, -v prints the warps' programs, -s seed, -c wgmmas (rand: steps; stress: streamed / 8)
//
// Expected values come from an exact fixed-point sum written here, wherever
// the 25-bit window of the datapath loses nothing, and from tcu_fedp_ref bit
// for bit everywhere. Operand addresses, swizzle and fragment are written here
// too (PTX ISA layouts, CuTe's Swizzle<3|2|1, 4, 3>).

#include <vortex2.h>
#include <vx_cuda_runtime.h>
#include <VX_types.h>
#include <tcu_fedp_ref.h>
#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace vc = vx::cuda;
namespace tf = vortex::tcu_fedp_ref;

#define CHECK(expr) do {                                              \
    vx_result_t _r = (expr);                                          \
    if (_r != VX_SUCCESS) {                                           \
      std::fprintf(stderr, "Error %s:%d: '%s' returned %s\n",         \
                   __FILE__, __LINE__, #expr, vx_result_string(_r));  \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

vx_device_h dev = nullptr;
vx_queue_h q = nullptr;

struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return (uint32_t)(next() % n); }
  bool pct(uint32_t p) { return below(100) < p; }
};

struct Opts {
  std::string mode = "rand", stress = "idle";
  int pair = -1, n = -1, a_mn = -1, b_mn = -1;
  uint32_t warps = 8, groups = 2, blocks = 1, smem = 0, first = 0, launches = 4, steps = 10, limit = 0;
  uint64_t seed = 1;
  bool verbose = false;
} o;

struct Buf {
  vx_buffer_h h = nullptr;
  uint64_t addr = 0, size = 0;
  explicit Buf(uint64_t n) : size(std::max<uint64_t>(n, 64)) {
    CHECK(vx_buffer_create(dev, size, VX_MEM_READ_WRITE, &h));
    CHECK(vx_buffer_address(h, &addr));
  }
  Buf(const Buf&) = delete;
  ~Buf() { vx_buffer_release(h); }
  template <typename T> void write(const std::vector<T>& v) {
    if (v.empty())
      return;
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_write(q, h, 0, v.data(), v.size() * sizeof(T), 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
  template <typename T> void read(std::vector<T>& v) {
    vx_event_h e = nullptr;
    CHECK(vx_enqueue_read(q, v.data(), h, 0, v.size() * sizeof(T), 0, nullptr, &e));
    CHECK(vx_event_wait_value(e, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(e);
  }
};

///////////////////////////////////////////////////////////////////////////////
// Arithmetic

struct Fmt { int eb, sb; };
Fmt fmt_of(uint32_t pair) {
  switch (pair) {
  case PAIR_BF16F32: return {8, 7};
  case PAIR_E4M3F32: return {4, 3};
  case PAIR_E5M2F32: return {5, 2};
  default: return {5, 10};
  }
}
uint32_t esize(uint32_t pair) { return (pair == PAIR_E4M3F32 || pair == PAIR_E5M2F32) ? 1 : 2; }

struct Num { int cls; bool neg; uint64_t m; int e; };   // cls 0 finite (m * 2^e), 1 inf, 2 NaN

Num decode(uint32_t v, Fmt f) {
  const int bias = (1 << (f.eb - 1)) - 1, top = (1 << f.eb) - 1;
  const int e = (v >> f.sb) & top;
  const uint32_t m = v & ((1u << f.sb) - 1);
  const bool neg = (v >> (f.eb + f.sb)) & 1;
  if (e == top && !(f.eb == 4 && m != 7))
    return {(f.eb != 4 && m == 0) ? 1 : 2, neg, 0, 0};
  if (e == 0)
    return {0, neg, m, 1 - bias - f.sb};
  return {0, neg, m | (1u << f.sb), e - bias - f.sb};
}

// Two's complement fixed point, bit 0 = 2^kLsb.
struct Big {
  static constexpr int W = 10, kLsb = -280;
  uint64_t w[W] = {};
  void add(bool neg, uint64_t m, int e) {
    if (m == 0)
      return;
    const int sh = e - kLsb, i = sh / 64, b = sh % 64;
    uint64_t t[W] = {};
    t[i] = m << b;
    if (b && i + 1 < W)
      t[i + 1] = m >> (64 - b);
    if (neg)
      negate(t);
    uint64_t c = 0;
    for (int k = 0; k < W; ++k) {
      const uint64_t x = w[k] + t[k], y = x + c;
      c = (x < w[k]) || (y < x);
      w[k] = y;
    }
  }
  static void negate(uint64_t* t) {
    uint64_t c = 1;
    for (int k = 0; k < W; ++k) {
      t[k] = ~t[k] + c;
      c = (c && t[k] == 0) ? 1 : 0;
    }
  }
};

// Rounds to nearest even: p significand bits, unbiased exponents emin..emax.
uint32_t round_to(const Big& v, int p, int emin, int emax, int ebits, bool flush) {
  uint64_t t[Big::W];
  std::memcpy(t, v.w, sizeof(t));
  const bool neg = t[Big::W - 1] >> 63;
  if (neg)
    Big::negate(t);
  int top = -1;
  for (int k = Big::W - 1; k >= 0 && top < 0; --k)
    if (t[k])
      top = k * 64 + 63 - __builtin_clzll(t[k]);
  const uint32_t sign = neg ? 1u << (ebits + p - 1) : 0;
  if (top < 0)
    return 0;
  auto bit = [&](int i) -> uint64_t { return i < 0 ? 0 : (t[i / 64] >> (i % 64)) & 1; };
  const int e = top + Big::kLsb;
  int lsb = std::max(e, emin) - (p - 1) - Big::kLsb;           // position of the last kept bit
  uint64_t m = 0;
  for (int i = top; i >= lsb; --i)
    m = (m << 1) | bit(i);
  bool st = false;
  for (int i = 0; i < lsb - 1; ++i)
    st |= bit(i);
  if (bit(lsb - 1) && (st || (m & 1)))
    ++m;
  int be = std::max(e, emin) - emin + 1;
  if (m >> p) { m >>= 1; ++be; }
  if (!(m >> (p - 1)))
    be = 0;
  if (be == 0 && flush)
    return sign;
  if (be > emax - emin + 1)
    return sign | (((1u << ebits) - 1) << (p - 1));
  return sign | ((uint32_t)be << (p - 1)) | (uint32_t)(m & ((1ull << (p - 1)) - 1));
}

uint64_t n_exact, n_window, n_special, n_ref_bad;

// n products plus c, checked: the exact sum where the window loses nothing,
// an error bound where it does.
uint32_t dot(uint32_t pair, const uint32_t* aw, const uint32_t* bw, uint32_t c, bool audit) {
  const bool packed = pair == PAIR_F16F16;
  const uint32_t fs = pair == PAIR_BF16F32 ? tf::FMT_BF16 : pair == PAIR_E4M3F32 ? tf::FMT_FP8
                    : pair == PAIR_E5M2F32 ? tf::FMT_BF8 : tf::FMT_FP16;
  const uint32_t got = tf::fedp(fs, packed ? tf::FMT_FP16 : tf::FMT_FP32, aw, bw, c, 4);
  if (!audit)
    return got;
  const Fmt f = fmt_of(pair);
  const int width = 1 + f.eb + f.sb, per = 32 / width;
  bool nan = false, pinf = false, ninf = false;
  Big sum;
  int hi = -100000, lo = 100000;
  auto term = [&](bool neg, uint64_t m, int e) {
    if (m == 0)
      return;
    sum.add(neg, m, e);
    hi = std::max(hi, e + 63 - __builtin_clzll(m));
    lo = std::min(lo, e + __builtin_ctzll(m));
  };
  for (int i = 0; i < 4 * per; ++i) {
    const uint32_t mask = (1u << width) - 1;
    const Num x = decode((aw[i / per] >> (width * (i % per))) & mask, f);
    const Num y = decode((bw[i / per] >> (width * (i % per))) & mask, f);
    const bool neg = x.neg != y.neg;
    if (x.cls == 2 || y.cls == 2 || (x.cls == 1 && y.cls == 0 && y.m == 0) || (y.cls == 1 && x.cls == 0 && x.m == 0))
      nan = true;
    else if (x.cls == 1 || y.cls == 1)
      (neg ? ninf : pinf) = true;
    else
      term(neg, x.m * y.m, x.e + y.e);
  }
  const Num z = packed ? decode(c & 0xffff, {5, 10}) : decode(c, {8, 23});
  if (z.cls == 2)
    nan = true;
  else if (z.cls == 1)
    (z.neg ? ninf : pinf) = true;
  else
    term(z.neg, z.m, z.e);
  const uint32_t inf = packed ? 0x7c00 : 0x7f800000, sgn = packed ? 0x8000 : 0x80000000u;
  bool ok;
  if (nan || (pinf && ninf)) {
    ++n_special;
    ok = (got & ~sgn) > inf;
  } else if (pinf || ninf) {
    ++n_special;
    ok = got == (inf | (ninf ? sgn : 0));
  } else {
    const uint32_t want = packed ? round_to(sum, 11, -14, 15, 5, false) : round_to(sum, 24, -126, 127, 8, true);
    if (hi - lo <= 20) {
      ++n_exact;
      ok = got == want || ((got | want) & ~sgn) == 0;
    } else {
      ++n_window;
      const Fmt df = packed ? Fmt{5, 10} : Fmt{8, 23};
      const Num gx = decode(got, df), wx = decode(want, df);
      if (gx.cls || wx.cls) {
        ok = got == want;
      } else {
        const double dg = std::ldexp((double)gx.m, gx.e) * (gx.neg ? -1 : 1);
        const double dw = std::ldexp((double)wx.m, wx.e) * (wx.neg ? -1 : 1);
        ok = std::fabs(dg - dw) <= std::ldexp(17.0, hi - 21) + std::ldexp(1.0, gx.e) + std::ldexp(1.0, -126);
      }
    }
    if (!ok && n_ref_bad < 8)
      std::printf("  arithmetic: got %08x, exact %08x (terms from 2^%d to 2^%d)\n", got, want, hi, lo);
  }
  n_ref_bad += !ok;
  return got;
}

// Operand elements. cls: 0 narrow, 1 wide, 2 a few specials, 3 many subnormals, 4 small integers (ties),
// 5 so small that the sums stay near one: their bits are of use as f32 and as two f16.
uint32_t element(Rng& g, uint32_t pair, int cls) {
  const Fmt f = fmt_of(pair);
  const uint32_t r = (uint32_t)g.next(), x = (uint32_t)(g.next() >> 32);
  const int bias = (1 << (f.eb - 1)) - 1, top = (1 << f.eb) - 1;
  uint32_t m = r & ((1u << f.sb) - 1), s = r >> 31;
  int e;
  if (cls == 1)
    e = f.eb == 8 ? bias - 30 + (int)(x % 60) : (int)(x % top);
  else if (cls == 3 && x % 2)
    e = 0;
  else if (cls == 5)
    e = bias - 3 + (int)(x % 2);
  else
    e = bias - 3 + (int)(x % 6);
  if (cls == 4)
    m &= ~((1u << (f.sb - 1)) - 1);
  if (cls == 2 && (x >> 8) % 300 == 0) {
    e = top;
    if (x & 0x80000)
      m = 0;
  } else if (f.eb == 4 && e == top && m == 7) {
    m = 6;
  }
  return (s << (f.eb + f.sb)) | ((uint32_t)e << f.sb) | m;
}

uint32_t initial(Rng& g, bool packed, int cls) {
  const uint32_t r = (uint32_t)g.next(), x = (uint32_t)(g.next() >> 32);
  if (packed) {
    uint32_t e = cls == 3 ? x % 4 : 10 + x % 8;
    if (cls == 2 && (x >> 8) % 500 == 0)
      e = 31;
    return ((r >> 31) << 15) | (e << 10) | (r & 0x3ff);
  }
  uint32_t e = cls == 3 ? x % 110 : cls == 1 ? 90 + x % 60 : 118 + x % 20;
  if (cls == 2 && (x >> 8) % 500 == 0)
    e = 255;
  uint32_t m = r & 0x7fffff;
  if (cls == 4)
    m &= 0x7f8007;
  return ((r >> 31) << 31) | (e << 23) | m;
}

///////////////////////////////////////////////////////////////////////////////
// Descriptors (16-byte chunk addresses, CTA-relative, mod 256 KB)

constexpr uint32_t kMask = 0x3ffff;

struct Desc {
  uint32_t start = 0, lbo = 0, sbo = 0, layout = 0;   // layout 0 none, 1 128 B, 2 64 B, 3 32 B
  uint64_t enc() const {
    return (uint64_t)(start >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | ((uint64_t)layout << 62);
  }
};

uint32_t chunk_addr(const Desc& d, bool mn, uint32_t line, uint32_t c) {
  static const uint32_t bits[4] = {0, 3, 2, 1};
  const uint32_t W = 1u << bits[d.layout];
  uint32_t a = d.start;
  if (!mn)
    a += (line % 8) * 16 * W + (line / 8) * d.sbo + (W == 1 ? c * d.lbo : c * 16);
  else if (W == 1)
    a += c * d.sbo + (line % 8) * 16 + (line / 8) * d.lbo;
  else
    a += (c % W) * 16 + (c / W) * d.lbo + (line % 8) * 16 * W + (line / 8) * d.sbo;
  a ^= ((a >> 7) & (W - 1)) << 4;
  return a & kMask;
}

struct Region { uint32_t lo = 0, size = 0; };   // may cross the 256 KB end

// A random operand of x lines (mn) by 32 bytes of k that stays in the region.
Desc random_desc(Rng& g, const Region& rg, bool mn, uint32_t x, uint32_t e, int layout) {
  const uint32_t lines = mn ? 32 / e : x, chunks = mn ? x * e / 16 : 2;
  for (;;) {
    Desc d;
    d.layout = layout >= 0 ? (uint32_t)layout : g.below(4);
    const uint32_t W = d.layout == 0 ? 1 : 16u >> d.layout;
    const uint32_t atom = 128 * W;
    if (!mn) {
      d.sbo = g.pct(50) ? atom : 16 * (1 + g.below(rg.size / 8 / 16));
      d.lbo = d.layout ? 16 : g.pct(50) ? (x / 8) * d.sbo : 16 * g.below(rg.size / 2 / 16);
    } else if (W == 1) {
      d.sbo = g.pct(50) ? 128 : 16 * (1 + g.below(rg.size / chunks / 16));
      d.lbo = g.pct(50) ? chunks * d.sbo : 16 * g.below(rg.size / 2 / 16);
    } else {
      const uint32_t atoms = (chunks + W - 1) / W;
      d.lbo = g.pct(50) ? atom : 16 * (1 + g.below(rg.size / atoms / 16));
      d.sbo = g.pct(50) ? atoms * d.lbo : 16 * g.below(rg.size / 2 / 16);
    }
    const uint32_t how = g.below(4);
    uint32_t off = how == 0 ? 1024 * g.below(rg.size / 1024) + 32 * g.below(W / 2 + 1) : 16 * g.below(rg.size / 16);
    d.start = (rg.lo + off) & kMask;
    // how 1: moved up until the last byte of the region is used
    for (int round = 0; round < 3; ++round) {
      uint32_t last = 0;
      bool ok = true;
      for (uint32_t l = 0; l < lines && ok; ++l)
        for (uint32_t c = 0; c < chunks; ++c) {
          const uint32_t r = (chunk_addr(d, mn, l, c) - rg.lo) & kMask;
          ok &= r + 16 <= rg.size;
          last = std::max(last, r + 16);
        }
      if (!ok)
        break;
      if (how != 1 || rg.size - last < 1024 || round == 2)
        return d;
      d.start = (d.start + (rg.size - last) / 1024 * 1024) & kMask;
    }
  }
}

///////////////////////////////////////////////////////////////////////////////
// Program of one launch

struct Expect { uint32_t out; uint32_t w; uint32_t block, group, seg; std::vector<uint32_t> v; };

struct Prog {
  std::vector<op_t> ops;
  std::vector<uint32_t> prog, c;
  std::vector<uint8_t> img;
  uint32_t out_words = 0;
  std::vector<Expect> expect;
};

op_t op(uint32_t code, uint32_t n = 0, uint32_t p0 = 0, uint32_t p1 = 0, uint32_t p2 = 0, uint32_t p3 = 0) {
  op_t x;
  std::memset(&x, 0, sizeof(x));
  x.code = code; x.n = n; x.p0 = p0; x.p1 = p1; x.p2 = p2; x.p3 = p3;
  return x;
}

struct Shape { uint32_t pair, n; bool a_mn, b_mn; uint32_t e, nrc; bool packed; };

using Lists = std::vector<std::vector<op_t>>;

struct Group {
  Prog& P;
  Rng& g;
  const Shape& s;
  Lists& L;
  uint32_t block, id, w0;
  Region rg;
  uint32_t mb;
  std::vector<uint8_t> mem;            // the region's bytes
  std::vector<uint32_t> D;
  uint32_t parity[2] = {0, 0};
  uint32_t seg = 0;
  int cls = 0;
  Desc a[2] = {}, b[2] = {};
  uint64_t audits = 0;

  void all(const op_t& x) { for (uint32_t w = 0; w < 4; ++w) L[w0 + w].push_back(x); }
  void bar() { all(op(OP_BAR, 4, 1 + id)); }

  uint32_t new_image() {
    const uint32_t at = (uint32_t)P.img.size();
    for (uint32_t i = 0; i < rg.size / s.e; ++i) {
      const uint32_t v = element(g, s.pair, cls);
      for (uint32_t x = 0; x < s.e; ++x)
        P.img.push_back((uint8_t)(v >> (8 * x)));
    }
    mem.assign(P.img.begin() + at, P.img.end());
    return at;
  }
  // The region in at most two runs, split where it crosses the 256 KB end.
  void runs(uint32_t* n0) const { *n0 = std::min(rg.size, kMask + 1 - rg.lo); }

  void fill(bool tma, bool one_warp) {
    const uint32_t at = new_image();
    uint32_t n0;
    runs(&n0);
    const uint32_t lo[2] = {rg.lo, 0}, n[2] = {n0, rg.size - n0}, im[2] = {at, at + n0};
    for (int i = 0; i < 2; ++i) {
      if (n[i] == 0)
        continue;
      if (tma) {
        L[w0].push_back(op(OP_TMA, n[i], lo[i], im[i], mb + 8 * i));
      } else {
        for (uint32_t w = 0; w < (one_warp ? 1 : 4); ++w)
          L[w0 + w].push_back(op(OP_COPY, n[i], lo[i], im[i], w, one_warp ? 1 : 4));
      }
    }
    if (tma) {
      for (int i = 0; i < 2; ++i)
        if (n[i]) {
          all(op(OP_MBWAIT, 0, mb + 8 * i, parity[i]));
          parity[i] ^= 1;
        }
    } else {
      all(op(OP_PROXY));
      bar();
    }
  }

  int force_cls = -1;
  void begin() {
    cls = g.below(5);
    if (force_cls >= 0)
      cls = force_cls;
    L[w0].push_back(op(OP_MBINIT, 0, mb));
    L[w0].push_back(op(OP_MBINIT, 0, mb + 8));
    bar();
    fill(false, false);
    pick(0);
    pick(1);
  }
  int force_layout = -1;
  void pick(int i) {
    a[i] = random_desc(g, rg, s.a_mn, 64, s.e, force_layout);
    b[i] = random_desc(g, rg, s.b_mn, s.n, s.e, force_layout);
  }

  void init() {
    D.assign(64 * s.n, 0);
    for (auto& x : D)
      x = initial(g, s.packed, cls);
    for (uint32_t w = 0; w < 4; ++w) {
      const uint32_t at = (uint32_t)P.c.size();
      const std::vector<uint32_t> v = frag(w);
      P.c.insert(P.c.end(), v.begin(), v.end());
      L[w0 + w].push_back(op(OP_INIT, 0, at));
    }
  }
  // Warp w's registers [r][lane].
  std::vector<uint32_t> frag(uint32_t w) const {
    std::vector<uint32_t> v(s.nrc * 32);
    for (uint32_t r = 0; r < s.nrc; ++r)
      for (uint32_t l = 0; l < 32; ++l) {
        if (s.packed) {
          const uint32_t m = 16 * w + l / 4 + 8 * (r % 2), n = 8 * (r / 2) + 2 * (l % 4);
          v[r * 32 + l] = D[m * s.n + n] | (D[m * s.n + n + 1] << 16);
        } else {
          const uint32_t m = 16 * w + l / 4 + 8 * ((r / 2) % 2), n = 8 * (r / 4) + 2 * (l % 4) + r % 2;
          v[r * 32 + l] = D[m * s.n + n];
        }
      }
    return v;
  }
  void out() {
    all(op(OP_WAIT0));
    out_now();
  }
  void out_now() {
    for (uint32_t w = 0; w < 4; ++w) {
      L[w0 + w].push_back(op(OP_OUT, 0, P.out_words));
      P.expect.push_back({P.out_words, w, block, id, seg, frag(w)});
      P.out_words += s.nrc * 32;
    }
    ++seg;
  }

  // The operand's lines: x rows of 32 bytes of k.
  std::vector<uint32_t> operand(const Desc& d, bool mn, uint32_t x) const {
    std::vector<uint32_t> v(x * 8);
    uint8_t* p = (uint8_t*)v.data();
    for (uint32_t i = 0; i < x; ++i)
      for (uint32_t k = 0; k < 32 / s.e; ++k) {
        const uint32_t line = mn ? k : i, along = (mn ? i : k) * s.e;
        const uint32_t at = (chunk_addr(d, mn, line, along / 16) - rg.lo) & kMask;
        for (uint32_t y = 0; y < s.e; ++y)
          p[i * 32 + k * s.e + y] = mem.at(at + along % 16 + y);
      }
    return v;
  }
  // On the first of `parts` equal parts of the columns.
  void model(int i, uint32_t parts = 1) {
    const auto A = operand(a[i], s.a_mn, 64), B = operand(b[i], s.b_mn, s.n);
    for (uint32_t m = 0; m < 64; ++m)
      for (uint32_t n = 0; n < s.n / parts; ++n)
        for (uint32_t k = 0; k < 2; ++k) {
          uint32_t& d = D[m * s.n + n];
          d = dot(s.pair, &A[m * 8 + 4 * k], &B[n * 8 + 4 * k], d, (audits++ % 13) == 0);
        }
  }
  op_t mma(uint32_t code, uint32_t n, int i, int j) const {
    op_t x = op(code, n);
    x.da = a[i].enc(); x.db = b[i].enc();
    x.da2 = a[j].enc(); x.db2 = b[j].enc();
    return x;
  }
};

// Chains of different types on one warpgroup's registers. T has a group for each
// input type: its operands and one pair of descriptors for up to 128 columns.
struct Formats {
  Prog& P;
  Rng& g;
  Lists& L;
  uint32_t block, id;
  std::vector<Group*> T;
  std::vector<uint32_t> R[4];                          // registers [r][lane] of each warp
  uint64_t audits = 0;

  void link(const link_t& k) {
    const Group& t = *T[input_of(k.pair)];
    const bool packed = k.pair == PAIR_F16F16;
    const auto A = t.operand(t.a[0], t.s.a_mn, 64), B = t.operand(t.b[0], t.s.b_mn, k.n);
    for (uint32_t w = 0; w < 4; ++w)
      for (uint32_t r = 0; r < (packed ? k.n / 4 : k.n / 2); ++r)
        for (uint32_t l = 0; l < 32; ++l) {
          uint32_t& x = R[w][r * 32 + l];
          const uint32_t m = 16 * w + l / 4 + 8 * (packed ? r % 2 : (r / 2) % 2);
          uint32_t v[2] = {packed ? x & 0xffff : x, x >> 16};
          for (uint32_t h = 0; h < (packed ? 2u : 1u); ++h) {
            const uint32_t n = packed ? 8 * (r / 2) + 2 * (l % 4) + h : 8 * (r / 4) + 2 * (l % 4) + r % 2;
            for (uint32_t i = 0; i < 2; ++i)
              v[h] = dot(k.pair, &A[m * 8 + 4 * i], &B[n * 8 + 4 * i], v[h], (audits++ % 13) == 0);
          }
          x = packed ? (v[0] & 0xffff) | (v[1] << 16) : v[0];
        }
  }

  void add(uint32_t which, uint32_t turns, uint32_t how, uint32_t seg, const uint32_t* delay) {
    op_t x[4];
    for (uint32_t w = 0; w < 4; ++w) {
      x[w] = op(OP_FORMATS, turns, (uint32_t)P.c.size(), which, P.out_words, how);
      R[w].resize(32 * 32);
      for (auto& v : R[w])                             // two f16 of 1/8 to 2 in magnitude
        v = ((uint32_t)g.next() & 0x83ff83ffu) | ((12 + g.below(4)) << 26) | ((12 + g.below(4)) << 10);
      P.c.insert(P.c.end(), R[w].begin(), R[w].end());
      for (const Group* t : T)
        for (int ab = 0; ab < 2; ++ab) {
          const uint64_t d = (ab ? t->b[0] : t->a[0]).enc() | (uint64_t)(ab ? t->s.b_mn : t->s.a_mn) << 52;
          P.c.push_back((uint32_t)d);
          P.c.push_back((uint32_t)(d >> 32));
        }
      P.out_words += 32 * 32;
    }
    for (uint32_t i = 0; i < turns; ++i)
      for (const link_t& k : kChain[which])
        link(k);
    for (uint32_t w = 0; w < 4; ++w) {
      if (delay && delay[w])
        L[4 * id + w].push_back(op(OP_SPIN, delay[w]));
      L[4 * id + w].push_back(x[w]);
      P.expect.push_back({x[w].p2, w, block, id, seg, R[w]});
    }
  }

  // The tensor unit's cycles for a chain, by the design: per wgmma the longer of
  // its micro-ops and the rows it reads.
  static uint32_t cycles(uint32_t which) {
    uint32_t sum = 0;
    for (const link_t& k : kChain[which])
      sum += std::max(k.n, 16 + k.n / 4);
    return sum;
  }
};

// OP_CALC for warp w, computed on the host.
void calc(Prog& P, Lists& L, const Shape& s, uint32_t block, uint32_t w, uint32_t turns, uint32_t seed) {
  std::vector<uint32_t> v(2 * kChains * 32);
  for (uint32_t i = 0; i < kChains; ++i)
    for (uint32_t l = 0; l < 32; ++l) {
      uint32_t x = seed + i * 77777u + l * 131u;
      float f = 0.0f;
      for (uint32_t t = 0; t < turns; ++t) {
        uint32_t word;
        std::memcpy(&word, &P.img.at(4 * ((x >> 7) % kCalcWords)), 4);
        x = calc_int(x, word, l);
        if (s.nrc <= 16)
          f = calc_float(f, x);
      }
      v[i * 32 + l] = x;
      std::memcpy(&v[(kChains + i) * 32 + l], &f, 4);
    }
  L[w].push_back(op(OP_CALC, turns, P.out_words, seed));
  P.expect.push_back({P.out_words, w % 4, block, w / 4, 1000, v});
  P.out_words += (uint32_t)v.size();
}

// Accumulators used right behind their wgmmas.
void hot_steps(Group& G, Rng& g, uint32_t steps) {
  G.begin();
  G.init();
  uint32_t open = 0;
  for (uint32_t i = 0; i < steps; ++i) {
    for (uint32_t j = 1 + g.below(3); j != 0; --j) {
      const uint32_t d = g.below(2);
      G.all(G.mma(OP_MMA, 0, d, d));
      G.model(d);
      ++open;
      for (uint32_t w = 0; w < 4; ++w) {
        const uint32_t r = g.below(100);
        if (r < 30)
          calc(G.P, G.L, G.s, G.block, G.w0 + w, 1 + g.below(12), (uint32_t)g.next());
        else if (r < 45)
          G.L[G.w0 + w].push_back(op(OP_SPIN, g.below(300)));
      }
    }
    if (g.pct(65))
      G.out_now();
    if (g.pct(60))
      G.init();                                          // the wgmma's results are lost or were read above
    if (open >= 5) {                                     // at most 8 committed groups (vx_tensor.h)
      G.all(op(OP_WAIT0));
      open = 0;
    }
  }
  G.out();
}

uint32_t random_delay(Rng& g) {
  const uint32_t r = g.below(100);
  return r < 45 ? 0 : r < 70 ? g.below(100) : r < 92 ? g.below(1500) : 2000 + g.below(6000);
}

void random_steps(Group& G, Rng& g, uint32_t steps, bool cross) {
  G.begin();
  G.init();
  int cur = 0;
  uint32_t since = 0;
  for (uint32_t i = 0; i < steps; ++i) {
    const uint32_t r = g.below(100);
    if (i && r < 30) {                                   // new bytes under the same descriptors
      G.all(op(OP_WAIT0));
      G.bar();
      G.fill(g.pct(50), g.pct(20));
    } else if (r < 60) {
      cur ^= 1;
    } else if (r < 75) {
      G.pick(cur);
    }
    if (g.pct(12)) {
      G.out();
      if (g.pct(40)) {
        G.all(op(OP_WAIT0));
        G.bar();
        G.cls = g.below(5);
        G.fill(g.pct(50), false);
      }
      G.init();
      since = 0;
    }
    const bool bar_before = g.pct(15), bar_after = g.pct(15);
    if (bar_before)
      G.bar();
    for (uint32_t w = 0; w < 4; ++w) {
      auto& l = G.L[G.w0 + w];
      const uint32_t delay = cross ? (((w ^ G.id) & 1) ? 1000 + g.below(4000) : g.below(30)) : random_delay(g);
      if (delay)
        l.push_back(op(OP_SPIN, delay));
      if (g.pct(10)) l.push_back(op(OP_FBLK));
      if (g.pct(6)) l.push_back(op(OP_FGLB));
      if (g.pct(6)) l.push_back(op(OP_PROXY));
      l.push_back(G.mma(OP_MMA, 0, cur, cur));
      if (g.pct(10)) l.push_back(op(OP_FBLK));
      if (g.pct(6)) l.push_back(op(OP_FGLB));
      if (g.pct(20)) l.push_back(op(OP_WAIT1));
      if (g.pct(8)) l.push_back(op(OP_WAIT0));
    }
    if (bar_after)
      G.bar();
    G.model(cur);
    ++since;
  }
  (void)since;
  G.out();
}

constexpr uint32_t kBehind = 7;            // OP_BEHIND's instructions

struct Report { std::vector<uint64_t> stamp; };

bool launch(vx_kernel_h k, const Prog& P, const Shape& s, uint32_t smem, uint32_t warps, uint32_t blocks, Report* rep) {
  Buf ops(P.ops.size() * sizeof(op_t)), prog(P.prog.size() * 4), c(P.c.size() * 4 + 64), out(P.out_words * 4 + 64),
      img(P.img.size() + 64), stamp(blocks * warps * kStamps * 8), scratch((uint64_t)blocks * warps * 65536);
  ops.write(P.ops);
  prog.write(P.prog);
  c.write(P.c);
  img.write(P.img);
  std::vector<uint32_t> o32(out.size / 4, 0xdeadbeefu);
  out.write(o32);
  kernel_arg_t arg;
  std::memset(&arg, 0, sizeof(arg));
  arg.ops = ops.addr; arg.prog = prog.addr; arg.c = c.addr; arg.out = out.addr; arg.img = img.addr;
  arg.stamp = stamp.addr; arg.scratch = scratch.addr;
  arg.pair = s.pair; arg.n = s.n; arg.tnsp_a = s.a_mn; arg.tnsp_b = s.b_mn; arg.warps = warps;
  CHECK(vc::func_set_attribute(dev, k, vc::func_attribute::max_dynamic_shared_memory_size, (int)smem));
  vc::launch_config_t cfg;
  cfg.grid = vc::dim3(blocks, 1, 1);
  cfg.block = vc::dim3(warps * 32, 1, 1);
  cfg.dyn_smem = smem;
  vx_event_h ev = nullptr;
  CHECK(vc::launch_kernel_ex(q, k, cfg, arg, &ev));
  CHECK(vx_event_wait_value(ev, 1, VX_TIMEOUT_INFINITE));
  vx_event_release(ev);
  out.read(o32);
  rep->stamp.assign(blocks * warps * kStamps, 0);
  stamp.read(rep->stamp);
  uint64_t bad = 0, checked = 0;
  for (const Expect& e : P.expect)
    for (size_t i = 0; i < e.v.size(); ++i) {
      ++checked;
      if (o32[e.out + i] != e.v[i] && bad++ < 10)
        std::printf("  WRONG block %u group %u warp %u output %u reg %zu lane %zu: %08x, expected %08x\n",
                    e.block, e.group, e.w, e.seg, i / 32, i % 32, o32[e.out + i], e.v[i]);
    }
  std::printf("  %llu registers checked, %llu wrong\n", (unsigned long long)checked, (unsigned long long)bad);
  return bad == 0 && (checked != 0 || P.expect.empty());
}

void seal(Prog& P, const Lists& L) {
  for (const auto& l : L) {
    P.prog.push_back((uint32_t)P.ops.size());
    P.ops.insert(P.ops.end(), l.begin(), l.end());
    P.ops.push_back(op(OP_END));
  }
}

void print(const Lists& L) {
  static const char* names[OP_COUNT] = {"end", "init", "out", "mma", "burst", "mixed", "groups", "edge", "wait0", "wait1", "spin", "bar", "fblk", "fglb",
                                        "proxy", "copy", "mbinit", "tma", "mbwait", "stamp", "lsh", "lgl", "ssh", "ash",
                                        "tmaloop", "bstore", "sflood", "lflood", "calc", "behind", "formats"};
  for (size_t w = 0; w < L.size(); ++w) {
    std::printf("  w%zu:", w);
    for (const op_t& x : L[w]) {
      std::printf(" %s", names[x.code]);
      if (x.n)
        std::printf("(%u)", x.n);
      if (x.code == OP_BAR || x.code == OP_MBWAIT)
        std::printf("[%u,%u]", x.p0, x.p1);
    }
    std::printf("\n");
  }
  std::fflush(stdout);
}

int major(const char* s) { return !std::strcmp(s, "mn"); }

void parse(int argc, char** argv) {
  static const char* names[PAIR_COUNT] = {"f16f32", "f16f16", "bf16f32", "e4m3f32", "e5m2f32"};
  int c;
  while ((c = getopt(argc, argv, "m:x:t:n:a:b:w:g:B:S:i:r:s:c:L:v")) != -1) {
    switch (c) {
    case 'm': o.mode = optarg; break;
    case 'x': o.stress = optarg; break;
    case 't':
      for (int i = 0; i < (int)PAIR_COUNT; ++i)
        if (!std::strcmp(optarg, names[i])) o.pair = i;
      break;
    case 'n': o.n = std::atoi(optarg); break;
    case 'a': o.a_mn = major(optarg); break;
    case 'b': o.b_mn = major(optarg); break;
    case 'w': o.warps = std::atoi(optarg); break;
    case 'g': o.groups = std::atoi(optarg); break;
    case 'B': o.blocks = std::atoi(optarg); break;
    case 'S': o.smem = std::strtoul(optarg, nullptr, 0); break;
    case 'i': o.first = std::atoi(optarg); break;
    case 'v': o.verbose = true; break;
    case 'r': o.launches = std::atoi(optarg); break;
    case 's': o.seed = std::strtoull(optarg, nullptr, 0); break;
    case 'c': o.steps = std::atoi(optarg); break;
    case 'L': o.limit = std::atoi(optarg); break;   // stress: longest access; rate: cycles per wgmma
    default: std::exit(1);
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  parse(argc, argv);
  CHECK(vx_device_open(0, &dev));
  uint64_t lmem = 0, nw = 0, nt = 0;
  CHECK(vx_device_query(dev, VX_CAPS_SMEM_PER_BLOCK_OPTIN, &lmem));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  const uint32_t G = o.groups, W = o.warps;
  if (nt != 32 || W > nw || W < 4 * G || G < 1 || G > 6) {
    std::printf("Error: shape\nFAILED!\n");
    return 1;
  }
  if (o.mode == "groups" && G != 1) {
    std::printf("Error: groups times one warpgroup\nFAILED!\n");
    return 1;
  }
  if (o.mode == "turns" && G != 2 && G != 4) {
    std::printf("Error: turns needs 2 or 4 warpgroups\nFAILED!\n");
    return 1;
  }
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  qi.priority = VX_QUEUE_PRIORITY_NORMAL;
  CHECK(vx_queue_create(dev, &qi, &q));
  vx_module_h mod = nullptr;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  vx_kernel_h k = nullptr;
  CHECK(vx_module_get_kernel(mod, "wgmma_chk", &k));

  const uint32_t smem = o.smem ? o.smem : (uint32_t)lmem;
  bool ok = true;
  uint64_t longest = 0;
  double worst = 0;
  for (uint32_t it = o.first; it < o.first + o.launches; ++it) {
    Rng g{o.seed * 1000003 + it};
    Shape s;
    s.pair = o.pair >= 0 ? o.pair : g.below(PAIR_COUNT);
    s.packed = s.pair == PAIR_F16F16;
    s.e = esize(s.pair);
    s.n = o.n > 0 ? o.n : (16u << g.below(3)) * (s.packed ? 2 : 1);
    s.nrc = s.packed ? s.n / 4 : s.n / 2;
    const uint32_t mj = g.below(4);
    s.a_mn = s.e == 2 && (o.a_mn >= 0 ? o.a_mn : (mj & 1));
    s.b_mn = s.e == 2 && (o.b_mn >= 0 ? o.b_mn : (mj >> 1));

    // Shared memory of a block: control words, a 1 KB row area for the other
    // warps and their bulk copies, one region per warpgroup; the last region ends
    // with the block's window.
    const uint32_t areas = o.mode == "formats" ? kInputs * G : G;   // one per input type
    const uint32_t extra = 1024 + (o.mode == "mix" ? W : W > 4 * G ? W - 4 * G : 0) * 2048;
    const uint32_t size = std::min(24576u, (smem - extra) / areas / 2048 * 2048);
    const uint32_t org = smem - areas * size;
    Prog P;
    uint32_t skew[4] = {};
    int layout = -1;
    static const char* names[PAIR_COUNT] = {"f16f32", "f16f16", "bf16f32", "e4m3f32", "e5m2f32"};
    std::printf("launch %u: %s, %s n%u A %s B %s, %u blocks of %u warps, %u warpgroups, %u-byte regions from %#x\n", it,
                o.mode.c_str(), names[s.pair], s.n, s.a_mn ? "mn" : "k", s.b_mn ? "mn" : "k", o.blocks, W, G, size, org);
    if (size < 8192) {
      std::printf("Error: shared memory too small\nFAILED!\n");
      return 1;
    }
    for (uint32_t bl = 0; bl < o.blocks; ++bl) {
      Lists L(W);
      for (uint32_t gi = 0; o.mode == "formats" && gi < G; ++gi) {
        static const uint32_t type[kInputs] = {PAIR_F16F16, PAIR_BF16F32, PAIR_E4M3F32, PAIR_E5M2F32};
        Shape shape[kInputs];
        std::vector<Group> t;
        t.reserve(kInputs);
        for (uint32_t i = 0; i < kInputs; ++i) {
          const uint32_t e = esize(type[i]), n = i ? 64 : 128;
          shape[i] = Shape{type[i], n, e == 2 && g.pct(50), e == 2 && g.pct(50), e, n / (i ? 2 : 4), i == 0};
          t.push_back(Group{P, g, shape[i], L, bl, gi, 4 * gi, Region{(org + (kInputs * gi + i) * size) & kMask, size},
                            16 * (kInputs * gi + i), {}, {}});
          t[i].force_cls = 5;
          t[i].begin();
        }
        Formats f{P, g, L, bl, gi, {&t[0], &t[1], &t[2], &t[3]}, {}};
        for (uint32_t i = 0; i < 4; ++i) {              // as they come: two warpgroups, skews, registers read at once
          uint32_t delay[4];
          for (uint32_t& d : delay)
            d = i == 0 ? 0 : random_delay(g);
          f.add((it + gi + i) % kChainCount, 1 + g.below(2), (i & 1) | (g.pct(40) ? 2 : 0), i, delay);
        }
        for (uint32_t i = 0; G == 1 && i < 3; ++i) {    // the rate: the code warm, then 6 and 2 turns
          static const uint32_t turns[3] = {1, 6, 2};
          t[0].bar();
          t[0].all(op(OP_SPIN, 50));
          f.add(it % kChainCount, turns[i], ((it / kChainCount) & 1) | 2 | (2 * i + 1) << 2, 4 + i, nullptr);
        }
      }
      for (uint32_t gi = 0; o.mode != "formats" && gi < G; ++gi) {
        Group grp{P, g, s, L, bl, gi, 4 * gi, Region{(org + gi * size) & kMask, size}, 16 * gi, {}, {}};
        const op_t meet = op(OP_BAR, W, 7);
        if (o.mode == "rand" || o.mode == "cross") {
          random_steps(grp, g, o.steps, o.mode == "cross");
        } else if (o.mode == "hot") {
          hot_steps(grp, g, o.steps);
        } else if (o.mode == "behind") {
          grp.begin();
          grp.init();
          for (uint32_t i = 0; i < 2 * kBehind; ++i) {   // the first round warms the code
            const uint32_t kind = i % kBehind;
            if (kind && s.nrc <= 8 * ((kind - 1) % 3))   // a block this wgmma does not have
              continue;
            grp.bar();
            op_t x = grp.mma(OP_BEHIND, 0, 0, 0);
            x.p0 = x.p1 = kind;
            grp.all(x);
            grp.all(op(OP_WAIT0));
          }
          grp.init();
          grp.all(grp.mma(OP_MMA, 0, 0, 0));
          grp.model(0);
          grp.out();
        } else if (o.mode == "exit") {
          if ((bl + it) % 2) {
            random_steps(grp, g, o.steps, false);
          } else {
            grp.begin();
            grp.init();
            for (uint32_t w = 0; w < 4; ++w) {
              if (g.pct(50))
                L[4 * gi + w].push_back(op(OP_SPIN, g.below(2000)));
              // 8 wgmmas: a warp may have 8 committed groups open (vx_tensor.h)
              L[4 * gi + w].push_back(grp.mma(OP_BURST, 1, 0, 1));
            }
          }
        } else if (o.mode == "stress") {
          grp.begin();
          grp.cls = 0;
          grp.fill(true, false);
          grp.init();
          grp.all(meet);
          grp.all(op(OP_STAMP, 0, 0));
          grp.all(grp.mma(OP_BURST, o.steps, 0, 1));
          grp.all(op(OP_WAIT0));
          grp.all(op(OP_STAMP, 0, 1));
          for (uint32_t i = 0; i < 4 * o.steps; ++i) {
            grp.model(0);
            grp.model(1);
          }
          grp.out();
        } else if (o.mode == "rate") {
          layout = it % 4;
          grp.force_layout = layout;
          grp.begin();
          grp.cls = 0;
          grp.fill(true, false);
          for (uint32_t w = 0; w < 4; ++w)
            skew[w] = it < 4 ? 0 : g.below(it % 3 == 0 ? 20 : it % 3 == 1 ? 120 : 700);
          const uint32_t n[3] = {1, 5, 2};
          for (int part = 0; part < 3; ++part) {
            grp.init();
            grp.bar();
            for (uint32_t w = 0; w < 4; ++w) {
              L[4 * gi + w].push_back(op(OP_SPIN, 50 + skew[w]));
              op_t burst = grp.mma(OP_BURST, n[part], 0, 1);
              burst.p0 = 2 * part + 1;
              L[4 * gi + w].push_back(burst);
            }
            for (uint32_t i = 0; i < 4 * n[part]; ++i) {
              grp.model(0);
              grp.model(1);
            }
            grp.out();
          }
        } else if (o.mode == "late") {
          grp.begin();
          grp.init();
          grp.bar();
          for (uint32_t i = 0; i < 4; ++i) {
            L[4 * gi + (it + i) % 4].push_back(op(OP_SPIN, 3000));
            for (uint32_t j = 0; j < o.steps; ++j) {
              grp.all(grp.mma(OP_MMA, 0, (i + j) & 1, (i + j) & 1));
              grp.model((i + j) & 1);
            }
            grp.bar();
          }
          grp.out();
        } else if (o.mode == "mix") {
          static const char* kinds[] = {"lsh", "lgl", "ssh", "ash", "tma", "bst", "sfl", "lfl", "fblk", "fglb", "proxy", "wait0"};
          auto add = [&](uint32_t w, const std::string& kind) {
            const uint32_t mine = 1024 + w * 2048, mb = 512 + 8 * w, n = 2 * (1 + g.below(kind == "lsh" || kind == "lfl" ? 40 : 8));
            auto& l = L[w];
            if (kind == "lsh") l.push_back(op(OP_LSH, n, mine, mb, 2));
            else if (kind == "lgl") l.push_back(op(OP_LGL, n, mine, mb, 2, g.below(512)));
            else if (kind == "ssh") l.push_back(op(OP_SSH, n, mine, mb, 2));
            else if (kind == "ash") l.push_back(op(OP_ASH, n, mine, mb, 2));
            else if (kind == "tma") l.push_back(op(OP_TMALOOP, n, mine, mb, 2));
            else if (kind == "bst") l.push_back(op(OP_BSTORE, n, mine, mb, 2));
            else if (kind == "sfl") l.push_back(op(OP_SFLOOD, n, mine, mb, 2));
            else if (kind == "lfl") l.push_back(op(OP_LFLOOD, n, mine, mb, 2));
            else if (kind == "fblk") l.push_back(op(OP_FBLK));
            else if (kind == "fglb") l.push_back(op(OP_FGLB));
            else if (kind == "proxy") l.push_back(op(OP_PROXY));
            else if (kind == "wait0") l.push_back(op(OP_WAIT0));
            else CHECK(VX_ERR_INVALID_VALUE);
          };
          const size_t comma = o.stress.find(',');
          const std::string after = o.stress.substr(0, comma), before = comma == std::string::npos ? after : o.stress.substr(comma + 1);
          auto kind = [&](const std::string& fixed) { return fixed == "idle" ? std::string(kinds[g.below(12)]) : fixed; };
          grp.begin();
          for (uint32_t w = 4 * gi; w < 4 * gi + 4; ++w)
            L[w].push_back(op(OP_MBINIT, 0, 512 + 8 * w));
          grp.init();
          for (uint32_t i = 0; i < o.steps; ++i) {
            const uint32_t late = g.below(4), many = 1 + g.below(4);
            for (uint32_t w = 0; w < 4; ++w) {
              const uint32_t me = 4 * gi + w;
              if (w == late) {
                L[me].push_back(op(OP_SPIN, 200 + g.below(1500)));
                for (uint32_t j = 0; j < many; ++j)
                  add(me, kind(before));
              }
              L[me].push_back(grp.mma(OP_MMA, 0, i & 1, i & 1));
              if (w != late)
                for (uint32_t j = 0; j < many; ++j)
                  add(me, kind(after));
            }
            grp.model(i & 1);
          }
          grp.out();
        } else if (o.mode == "turns") {
          // Two groups of a pair meet in one barrier of their late warps. No more
          // than 8 steps: a warp may have 8 committed groups open (vx_tensor.h).
          const uint32_t late = (it + gi) % 4, me = 4 * gi + late, last = std::min(o.steps, 8u) - 1;
          const op_t pass = op(OP_BAR, 2, gi < 2 ? 0 : 7);
          grp.begin();
          grp.init();
          grp.bar();
          for (uint32_t i = 0; i <= last; ++i) {
            for (uint32_t w = 0; w < 4; ++w) {
              const bool turn = 4 * gi + w == me;
              if (turn && (i > 0 || (gi & 1)))
                L[me].push_back(pass);
              L[4 * gi + w].push_back(grp.mma(OP_MMA, 0, i & 1, i & 1));
              if (turn && (i < last || !(gi & 1))) {
                L[me].push_back(op(OP_WAIT0));
                L[me].push_back(pass);
              }
            }
            grp.model(i & 1);
          }
          grp.out();
        } else if (o.mode == "lead") {
          const uint32_t late = it % 4, n = 64;
          const op_t wall = op(OP_BAR, 4, 1 + gi);
          grp.begin();
          grp.init();
          grp.bar();
          for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t ahead = w == late ? 0 : w == 0 ? 6 : n;
            for (uint32_t i = 0; i <= n; ++i) {
              if (i == ahead)
                L[4 * gi + w].push_back(wall);
              if (i < n)
                L[4 * gi + w].push_back(grp.mma(OP_MMA, 0, i & 1, i & 1));
            }
          }
          for (uint32_t i = 0; i < n; ++i)
            grp.model(i & 1);
          grp.out();
        } else if (o.mode == "mixed") {
          grp.begin();
          grp.init();
          for (uint32_t i = 0; i < o.steps; ++i) {
            grp.bar();
            op_t x = grp.mma(OP_MIXED, 0, 0, 1);
            x.p1 = i % 4;
            x.p2 = 1 + gi;
            grp.model(0);
            for (uint32_t w = 0; w < 4; ++w) {
              const std::vector<uint32_t> v = grp.frag(w);
              x.p0 = P.out_words;
              L[4 * gi + w].push_back(x);
              P.expect.push_back({P.out_words, w, bl, gi, grp.seg, {v.begin() + v.size() / 2, v.end()}});
              P.out_words += v.size() / 2;
            }
            ++grp.seg;
            grp.model(1, 2);
          }
          grp.out();
        } else if (o.mode == "groups") {
          grp.begin();
          grp.init();
          grp.bar();
          // Twice, the times are those of the second run: the first one brings the code
          // into the instruction caches, or a miss would be timed as a late release.
          for (uint32_t run = 0; run < 2; ++run)
            for (uint32_t w = 0; w < 4; ++w)
              L[4 * gi + w].push_back(grp.mma(OP_GROUPS, 50 + ((w + it) % 4) * o.steps, 0, 1));
          for (uint32_t i = 0; i < 48; ++i)
            grp.model(i & 1);
          grp.out();
        } else if (o.mode == "edge") {
          grp.begin();
          grp.init();
          grp.all(grp.mma(OP_EDGE, o.steps, 0, 0));
          for (uint32_t i = 0; i < o.steps; ++i)
            grp.model(0);
          grp.out();
        } else if (o.mode == "unequal") {
          grp.begin();
          grp.init();
          for (uint32_t w = 0; w < 4; ++w)
            L[4 * gi + w].push_back(grp.mma(OP_MMA, 0, w == 2, 0));
          grp.model(0);
          grp.out();
        } else if (o.mode == "hold") {
          // Warp 3 of warpgroup 0 issues its wgmma only after warpgroup 1's is complete.
          grp.begin();
          grp.init();
          grp.all(meet);
          if (gi == 0) {
            L[3].push_back(op(OP_BAR, 2, 6));
          } else if (gi == 1) {
            grp.all(op(OP_SPIN, 3000));
          }
          grp.all(grp.mma(OP_MMA, 0, 0, 0));
          grp.model(0);
          if (gi == 1) {
            L[4].push_back(op(OP_WAIT0));
            L[4].push_back(op(OP_BAR, 2, 6));
          }
          grp.out();
        }
      }
      if (o.mode == "hot")
        for (uint32_t w = 4 * G; w < W; ++w)
          for (uint32_t i = 0; i < o.steps; ++i)
            calc(P, L, s, bl, w, 20 + g.below(30), (uint32_t)g.next());
      if (o.mode == "stress") {
        const std::map<std::string, uint32_t> kinds = {{"lsh", OP_LSH}, {"lgl", OP_LGL}, {"ssh", OP_SSH}, {"ash", OP_ASH},
                                                       {"tma", OP_TMALOOP}, {"bst", OP_BSTORE}, {"sfl", OP_SFLOOD}, {"lfl", OP_LFLOOD}};
        // -x a,b,...: the kinds in turn over the other warps.
        std::vector<uint32_t> ks;
        std::string t = o.stress + ",";
        for (size_t i = 0, j; (j = t.find(',', i)) != std::string::npos; i = j + 1) {
          auto f = kinds.find(t.substr(i, j - i));
          ks.push_back(f == kinds.end() ? 0 : f->second);
        }
        for (uint32_t w = 4 * G; w < W; ++w) {
          const uint32_t code = ks[(w - 4 * G) % ks.size()];
          const uint32_t mine = 1024 + (w - 4 * G) * 2048, mb = 512 + 8 * w;
          L[w].push_back(op(OP_MBINIT, 0, mb));
          L[w].push_back(op(OP_BAR, W, 7));
          L[w].push_back(op(OP_SPIN, 400));
          L[w].push_back(op(OP_STAMP, 0, 0));
          const uint32_t n = code == OP_TMALOOP || code == OP_BSTORE ? 40 : code == OP_LGL ? 100 : 400;
          if (code)
            L[w].push_back(op(code, n, mine, mb, 2));
          L[w].push_back(op(OP_STAMP, 0, 1));
        }
      }
      if (o.verbose)
        print(L);
      seal(P, L);
    }
    Report rep;
    ok &= launch(k, P, s, smem, W, o.blocks, &rep);
    auto st = [&](uint32_t w, uint32_t i) { return rep.stamp[w * kStamps + i]; };
    if (o.mode == "stress") {
      for (uint32_t w = 0; w < W; ++w) {
        const uint64_t span = st(w, 1) - st(w, 0);
        if (w < 4 * G)
          std::printf("  warp %2u: %6.1f cycles per wgmma over %llu cycles\n", w, (double)span / (8 * o.steps), (unsigned long long)span);
        else
          std::printf("  warp %2u: %llu accesses in %llu cycles, the longest %llu\n", w, (unsigned long long)st(w, 3),
                      (unsigned long long)span, (unsigned long long)st(w, 2));
        if (w >= 4 * G)
          longest = std::max(longest, st(w, 2));
      }
    } else if (o.mode == "groups") {
      // The last wgmmas complete one operation apart: 2 k-steps x 4 micro-ops per
      // group of 8 columns, or the rows it reads if they take longer.
      const uint32_t each = std::max(s.n, 16 + s.n / 4), slack = 12;
      for (uint32_t w = 0; w < 4; ++w) {
        std::printf("  warp %u: wait_group 7 to 0 return after", w);
        for (uint32_t i = 1; i < 8; ++i) {
          const uint64_t dt = st(w, i) - st(w, i - 1);
          const bool good = i < 5 || (dt + slack >= each && dt <= each + slack);
          ok &= good;
          std::printf(" %llu%s", (unsigned long long)dt, good ? "" : " (wrong)");
        }
        std::printf(" cycles more, %u from wait_group 2 on\n", each);
      }
    } else if (o.mode == "behind") {
      for (uint32_t w = 0; w < 4 * G; ++w) {
        std::printf("  BEHIND warp %u: other %llu, reads", w, (unsigned long long)st(w, 0));
        for (uint32_t i = 1; i < kBehind; ++i) {
          const uint32_t block = (i - 1) % 3;
          if (i == 4)
            std::printf(", writes");
          if (s.nrc <= 8 * block)
            continue;
          std::printf(" %llu", (unsigned long long)st(w, i));
          if (st(w, i) < 8) {
            std::printf(" (too early)");
            ok = false;
          }
        }
        std::printf("\n");
      }
    } else if (o.mode == "formats" && G == 1) {
      auto last = [&](uint32_t i) { return (double)std::max({st(0, i), st(1, i), st(2, i), st(3, i)}); };
      const double r = ((last(3) - last(2)) - (last(5) - last(4))) / 4.0;
      // Three or four instructions per wgmma, at best one of a warp every 9 cycles.
      const uint32_t which = it % kChainCount, per = 3 + ((it / kChainCount) & 1), front = 9 * per * kLinks;
      const uint32_t tensor = Formats::cycles(which);
      std::printf("  RATE chain %u, %u instructions per wgmma: %.1f cycles, the tensor unit needs %u, the front end %u\n", which, per, r,
                  tensor, front);
      if (o.limit && tensor > front && r > 1.1 * tensor) {
        std::printf("  over the limit of %.1f\n", 1.1 * tensor);
        ok = false;
      }
    } else if (o.mode == "rate") {
      // A wgmma starts when all four warps have issued it: a chain runs from the
      // last warp's start to the last warp's end.
      auto last = [&](uint32_t i) { return (double)std::max({st(0, i), st(1, i), st(2, i), st(3, i)}); };
      const double r = ((last(3) - last(2)) - (last(5) - last(4))) / 24.0;
      worst = std::max(worst, r);
      std::printf("  RATE swizzle %d skews %u %u %u %u: %.2f cycles per wgmma\n", layout, skew[0], skew[1], skew[2], skew[3], r);
      if (o.limit && r > o.limit) {
        std::printf("  over the limit of %u\n", o.limit);
        ok = false;
      }
    }
    std::fflush(stdout);
  }
  if (o.mode == "stress" && o.limit) {
    std::printf("longest access %llu, limit %u\n", (unsigned long long)longest, o.limit);
    ok &= longest <= o.limit;
  }
  std::printf("reference: %llu sums exact, %llu within the window's error, %llu with infinities or NaN, %llu wrong\n",
              (unsigned long long)n_exact, (unsigned long long)n_window, (unsigned long long)n_special, (unsigned long long)n_ref_bad);
  ok &= n_ref_bad == 0;
  vx_kernel_release(k);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_release(dev);
  std::printf(ok ? "PASSED!\n" : "FAILED!\n");
  return ok ? 0 : 1;
}
