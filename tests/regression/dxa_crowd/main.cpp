// Copies of every kind from both SMs of a TPC at once: bulk loads whose source and destination
// miss the 128-byte rows in every way, boxes that lie partly or wholly outside their tensor, named
// by a descriptor slot or by one of more tensor maps than the engine caches,
// prefetches, stores; with -c also multicast copies and copies into the other SM, from global
// memory and from shared memory. The jobs are drawn from a seed. What every byte of both shared memories
// and of the stores' global memory must be, hit or not, is worked out here from the PTX rules,
// byte by byte, without the headers the two models share.
// A device it cannot run on prints SKIPPED when the run was launched without options, and
// fails otherwise.
#include <vortex2.h>
#include <dxa.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <unistd.h>
#include "common.h"

namespace dh = vortex::dxa;

#define CHECK(expr)                                                                     \
  do {                                                                                  \
    vx_result_t _r = (vx_result_t)(expr);                                               \
    if (_r != VX_SUCCESS) {                                                             \
      std::printf("*** %s:%d: %s failed: %s\n", __FILE__, __LINE__, #expr,             \
                  vx_result_string(_r));                                                \
      std::exit(-1);                                                                    \
    }                                                                                   \
  } while (0)

static const uint32_t BLOCKS = 2, TENSORS = SLOTS + MAPS, SRC_BYTES = 256 * 1024, ST_SRC = 4096;

struct tensor_t {
  uint32_t rank, elem, swizzle;  // swizzle: 0, 32, 64 or 128
  uint32_t size[3], stride[2], box[3], base;
  bool nan;
  uint32_t bytes() const { return elem * box[0] * box[1] * box[2]; }
};

static std::mt19937 rng;
static uint32_t rnd(uint32_t lo, uint32_t hi) { return lo + rng() % (hi - lo + 1); }

static uint32_t bulk_size() {
  switch (rnd(0, 9)) {
  case 0: case 1: return 16 * rnd(1, 3);
  case 2: case 3: case 4: case 5: return 16 * rnd(1, 24);
  case 6: case 7: return 16 * rnd(24, 70);
  case 8: return 128 * rnd(1, 8);
  default: return 16 * rnd(70, 130);
  }
}

// Where the byte for offset `at` of a block's shared memory lands: within a row, the 16-byte
// chunks are exchanged by the number of the row, counted from the start of the block.
static uint32_t swizzled(uint32_t at, uint32_t swizzle) {
  const uint32_t row = at / 128, chunk = (at % 128) / 16, chunks = swizzle / 16;
  return row * 128 + (chunks ? chunk ^ (row % chunks) : chunk) * 16 + at % 16;
}

int main(int argc, char** argv) {
  const bool requested = argc > 1;
  uint32_t seed = 1;
  crowd_arg_t arg = {};
  arg.warps = 8;
  arg.rounds = 8;
  arg.jobs = 14;
  arg.region = 8192;
  int c;
  while ((c = getopt(argc, argv, "w:r:j:s:c")) != -1) {
    switch (c) {
    case 'w': arg.warps = atoi(optarg); break;
    case 'r': arg.rounds = atoi(optarg); break;
    case 'j': arg.jobs = atoi(optarg); break;
    case 's': seed = atoi(optarg); break;
    case 'c': arg.cluster = 1; break;
    default:
      std::printf("usage: %s [-w warps per SM] [-r rounds] [-j most jobs per warp and round] [-s seed] [-c copies between the SMs]\n", argv[0]);
      return -1;
    }
  }
  rng.seed(seed);

  vx_device_h dev;
  vx_queue_h q;
  vx_queue_info_t qi = {};
  qi.struct_size = sizeof(qi);
  CHECK(vx_device_open(0, &dev));
  CHECK(vx_queue_create(dev, &qi, &q));
  uint64_t nt = 0, nw = 0, nc = 0, lmem = 0, isa = 0;
  CHECK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CHECK(vx_device_query(dev, VX_CAPS_NUM_CORES, &nc));
  CHECK(vx_device_query(dev, VX_CAPS_LOCAL_MEM_SIZE, &lmem));
  CHECK(vx_device_query(dev, VX_CAPS_ISA_FLAGS, &isa));
  const uint32_t W = arg.warps, R = arg.rounds, J = arg.jobs;
  const uint32_t src_off = 128;  // after the mbarriers: per warp the sources of its stores and copies
  arg.region_off = src_off + W * ST_SRC;
  arg.round_off = arg.region_off + W * arg.region;
  arg.job_off = arg.round_off + W * R * sizeof(round_t);
  arg.lm_bytes = (arg.job_off + W * R * J * (uint32_t)sizeof(job_t) + 127) & ~127u;
  const uint64_t need = VX_ISA_EXT_DLMEM | VX_ISA_STD_A | VX_ISA_EXT_DXA;
  const char* skip = nullptr;
  if ((isa & need) != need)
    skip = "the device needs DLMEM, the A extension and the DXA";
  else if (nt != LANES || nc < BLOCKS)
    skip = "the device needs 32-thread warps and 2 SMs";
  else if (!requested && (W > nw || arg.lm_bytes > lmem))
    skip = "the device has too few warps or too little local memory";
  if (skip) {
    std::printf("%s: %s\n", requested ? "Error" : "SKIPPED", skip);
    vx_queue_release(q);
    vx_device_release(dev);
    std::printf(requested ? "FAILED!\n" : "PASSED!\n");
    return requested ? 1 : 0;
  }
  if (W < 1 || W > MAX_WARPS || W > nw || J < 4 || R < 1 || arg.lm_bytes > lmem) {
    std::printf("*** bad arguments or device: %u B of local memory needed\n", arg.lm_bytes);
    return -1;
  }

  // The global memory the copies read, and the tensors in it.
  std::vector<uint8_t> gsrc(SRC_BYTES);
  for (auto& x : gsrc) x = (uint8_t)rng();
  std::vector<tensor_t> ten(TENSORS);
  static const uint32_t swz[SLOTS] = {0, 0, 0, 0, 128, 64, 32, 128, 0, 0, 0, 0};
  for (uint32_t s = 0; s < SLOTS; ++s) {
    tensor_t& t = ten[s];
    t.elem = 1u << (s % 4);
    t.rank = 1 + s % 3;
    t.swizzle = swz[s];
    const uint32_t inner = t.swizzle ? t.swizzle : rnd(8, 330);
    t.box[0] = std::max(1u, (t.swizzle ? inner : rnd(1, inner)) / t.elem);
    t.box[1] = t.rank > 1 ? rnd(2, 6) : 1;
    t.box[2] = t.rank > 2 ? rnd(2, 3) : 1;
    for (uint32_t d = 0; d < 3; ++d)
      t.size[d] = d < t.rank ? t.box[d] + rnd(0, 2 * t.box[d]) : 1;
    t.stride[0] = (t.size[0] + rnd(0, 9)) * t.elem;
    t.stride[1] = t.stride[0] * (t.size[1] + rnd(0, 2));
    t.base = rnd(0, 2000) * 8;
    t.nan = (t.elem == 2 || t.elem == 4) && (s & 1 || s == 10);
  }

  // A map wants rows, strides and the base in multiples of 16 bytes.
  for (uint32_t s = SLOTS; s < TENSORS; ++s) {
    tensor_t& t = ten[s];
    t.elem = 1u << (s % 4);
    t.rank = 1 + s % 3;
    t.swizzle = s % 5 == 0 ? 128 : s % 5 == 1 ? 32 : 0;
    t.box[0] = (t.swizzle ? t.swizzle : 16 * rnd(1, 16)) / t.elem;
    t.box[1] = t.rank > 1 ? rnd(2, 6) : 1;
    t.box[2] = t.rank > 2 ? rnd(2, 3) : 1;
    for (uint32_t d = 0; d < 3; ++d)
      t.size[d] = d < t.rank ? t.box[d] + rnd(0, 2 * t.box[d]) : 1;
    t.stride[0] = (t.size[0] * t.elem + 15) / 16 * 16 + 16 * rnd(0, 3);
    t.stride[1] = t.stride[0] * (t.size[1] + rnd(0, 2));
    t.base = rnd(0, 2000) * 16;
    t.nan = (t.elem == 2 || t.elem == 4) && s & 4;
  }

  vx_buffer_h sbuf, gbuf, ibuf, dbuf, pbuf, fbuf, ebuf, mbuf;
  uint64_t saddr = 0, gaddr = 0;
  CHECK(vx_buffer_create(dev, SRC_BYTES, VX_MEM_READ, &sbuf));
  CHECK(vx_buffer_address(sbuf, &saddr));
  const uint32_t st_bytes = 1024 * 1024;
  CHECK(vx_buffer_create(dev, st_bytes, VX_MEM_READ_WRITE, &gbuf));
  CHECK(vx_buffer_address(gbuf, &gaddr));

  for (uint32_t s = 0; s < SLOTS; ++s) {
    const tensor_t& t = ten[s];
    const uint64_t base = saddr + t.base;
    switch (t.rank) {
    case 1: CHECK(dh::program_1d(dev, s, base, t.size[0], t.box[0], t.elem)); break;
    case 2: CHECK(dh::program_2d(dev, s, base, t.size[0], t.size[1], t.stride[0], t.box[0], t.box[1], t.elem)); break;
    default: CHECK(dh::program_3d(dev, s, base, t.size[0], t.size[1], t.size[2], t.stride[0], t.stride[1],
                                  t.box[0], t.box[1], t.box[2], t.elem)); break;
    }
    const uint32_t mode = t.swizzle == 128 ? 3 : t.swizzle == 64 ? 2 : t.swizzle == 32 ? 1 : 0;
    CHECK(dh::set_tensor_options(dev, s, t.rank, t.elem, (dh::Swizzle)mode, (dh::Interleave)0, t.nan, nullptr));
  }

  std::vector<vx_tensor_map_t> maps(MAPS);
  for (uint32_t i = 0; i < MAPS; ++i) {
    const tensor_t& t = ten[SLOTS + i];
    static const dh::TensorMapDataType types[] = {dh::TensorMapDataType::UInt8, dh::TensorMapDataType::Float16,
                                                  dh::TensorMapDataType::Float32, dh::TensorMapDataType::UInt64};
    const uint64_t dim[3] = {t.size[0], t.size[1], t.size[2]}, stride[2] = {t.stride[0], t.stride[1]};
    const uint32_t ones[3] = {1, 1, 1};
    alignas(64) vx_tensor_map_t m;
    CHECK(dh::encode_tiled(&m, types[(SLOTS + i) % 4], t.rank, saddr + t.base, dim, stride, t.box, ones,
                           dh::TensorMapInterleave::None,
                           t.swizzle == 128 ? dh::TensorMapSwizzle::B128 : t.swizzle ? dh::TensorMapSwizzle::B32
                                                                                     : dh::TensorMapSwizzle::None,
                           dh::TensorMapL2Promotion::None,
                           t.nan ? dh::TensorMapFloatOOBfill::NanRequestZeroFma : dh::TensorMapFloatOOBfill::None));
    std::memcpy(&maps[i], &m, sizeof(m));
  }

  // The jobs, and beside them the memories as they must be.
  const uint32_t lm_bytes = arg.lm_bytes, region = arg.region;
  std::vector<uint8_t> image(BLOCKS * lm_bytes), gdst(st_bytes);
  for (auto& x : image) x = (uint8_t)rng();
  for (auto& x : gdst) x = (uint8_t)rng();
  std::vector<uint8_t> gwant = gdst;
  uint32_t st_next = 0;
  auto rounds_of = [&](uint32_t b, uint32_t w) {
    return reinterpret_cast<round_t*>(&image[b * lm_bytes + arg.round_off]) + w * R; };
  auto jobs_of = [&](uint32_t b, uint32_t w, uint32_t r) {
    return reinterpret_cast<job_t*>(&image[b * lm_bytes + arg.job_off]) + (w * R + r) * J; };
  for (uint32_t b = 0; b < BLOCKS; ++b)
    std::memset(&image[b * lm_bytes], 0, src_off);  // the mbarriers

  std::vector<uint8_t> want(BLOCKS * W * R * region);
  std::vector<uint8_t> now(BLOCKS * W * region);
  std::vector<uint32_t> probe_at(BLOCKS * W * R * LANES);
  for (uint32_t b = 0; b < BLOCKS; ++b)
    for (uint32_t w = 0; w < W; ++w)
      std::memcpy(&now[(b * W + w) * region], &image[b * lm_bytes + arg.region_off + w * region], region);
  uint32_t count[7] = {}, multicast = 0, remote = 0, outside = 0, oob_first = 0, mapped = 0;

  for (uint32_t w = 0; w < W; ++w) {
    for (uint32_t r = 0; r < R; ++r) {
      std::vector<job_t> list[BLOCKS];
      std::vector<std::pair<uint32_t, uint32_t>> landed[BLOCKS];  // start and bytes
      uint32_t tx[BLOCKS] = {}, cursor[BLOCKS] = {}, tries = 0;
      while (tries++ < BLOCKS * J) {
        const uint32_t b = tries % BLOCKS, other = b ^ 1;
        if (list[b].size() == J)
          continue;
        job_t j = {};
        j.rank = ~0u;
        const uint32_t pick = list[b].empty() ? 0 : rnd(0, 99);
        j.kind = pick < 45 ? K_BLOAD : pick < 73 ? K_TLOAD : pick < 78 ? K_BPREFETCH : pick < 81 ? K_TPREFETCH
               : pick >= 86 ? K_STORE : arg.cluster ? K_COPY : K_BLOAD;
        const uint32_t own_src = src_off + w * ST_SRC;
        if (j.kind == K_STORE) {
          // One SM's stores are long while the other's are short, in turns.
          j.size = ((r ^ b) & 1) ? 16 * rnd(1, 4) : 16 * rnd(30, 140);
          j.dst = own_src + 16 * rnd(0, (ST_SRC - j.size) / 16);
          st_next += 16 * rnd(0, 9);
          if (st_next + j.size > st_bytes)
            continue;
          j.gaddr = gaddr + st_next;
          std::memcpy(&gwant[st_next], &image[b * lm_bytes + j.dst], j.size);
          st_next += j.size;
        } else if (j.kind == K_BPREFETCH) {
          j.size = 16 * rnd(1, 60);
          j.gaddr = saddr + 16 * rnd(0, (SRC_BYTES - j.size) / 16);
        } else {
          const tensor_t* t = nullptr;
          if (j.kind == K_TLOAD || j.kind == K_TPREFETCH) {
            do {
              j.slot = rnd(0, TENSORS - 1);
              t = &ten[j.slot];
            } while (j.kind == K_TPREFETCH && t->rank != 3);
            for (uint32_t d = 0; d < t->rank; ++d)
              j.c[d] = (int32_t)rnd(0, t->size[d] + t->box[d] + 1) - (int32_t)t->box[d];
            if (rnd(0, 3) == 0) {  // inside
              for (uint32_t d = 0; d < t->rank; ++d)
                j.c[d] = (int32_t)rnd(0, t->size[d] - t->box[d]);
            }
            j.size = t->bytes();
          } else {
            j.size = bulk_size();
            if (j.kind == K_COPY)
              j.size = std::min(j.size, 1024u);
          }
          if (j.kind != K_TPREFETCH) {
            uint32_t to = 1u << b;
            if (arg.cluster && !list[b].empty()) {
              const uint32_t way = rnd(0, 9);
              if (j.kind == K_COPY) {  // allowed into another block only
                j.rank = other;
                to = 1u << other;
              } else if (way < 3) {
                j.mask = to = way == 0 ? 1u << other : 3;
              } else if (way < 5) {
                j.rank = rnd(0, 3) ? other : b;
                to = 1u << j.rank;
              }
            }
            uint32_t at = 0;
            for (uint32_t x = 0; x < BLOCKS; ++x)
              if (to >> x & 1) at = std::max(at, cursor[x]);
            at += 16 * (rnd(0, 2) ? rnd(0, 7) : 0);
            if (t && t->swizzle)
              at = (at + 127) & ~127u;
            const uint32_t room = t && t->swizzle ? (j.size + 127) & ~127u : (j.size + 15) & ~15u;
            if (at + room > region)
              continue;
            j.dst = arg.region_off + w * region + at;
            std::vector<uint8_t> data(j.size);
            if (t) {
              uint32_t out = 0, n = 0;
              for (uint32_t z = 0; z < t->box[2]; ++z)
                for (uint32_t y = 0; y < t->box[1]; ++y)
                  for (uint32_t x = 0; x < t->box[0]; ++x)
                    for (uint32_t e = 0; e < t->elem; ++e, ++n) {
                      const int64_t p[3] = {j.c[0] + (int64_t)x, j.c[1] + (int64_t)y, j.c[2] + (int64_t)z};
                      bool in = true;
                      for (uint32_t d = 0; d < 3; ++d) in &= p[d] >= 0 && p[d] < (int64_t)t->size[d];
                      if (in)
                        data[n] = gsrc[t->base + p[0] * t->elem + p[1] * t->stride[0] + p[2] * t->stride[1] + e];
                      else
                        data[n] = !t->nan ? 0 : e == t->elem - 1 ? 0x7F : 0xFF;
                      out += !in;
                      oob_first += n == 0 && !in;
                    }
              outside += out != 0;
            } else if (j.kind == K_COPY) {
              j.src = own_src + 16 * rnd(0, (ST_SRC - j.size) / 16);
              std::memcpy(data.data(), &image[b * lm_bytes + j.src], j.size);
            } else {
              const uint32_t o = 16 * rnd(0, (SRC_BYTES - j.size) / 16);
              j.gaddr = saddr + o;
              std::memcpy(data.data(), &gsrc[o], j.size);
            }
            for (uint32_t x = 0; x < BLOCKS; ++x) {
              if (!(to >> x & 1))
                continue;
              uint8_t* mem = &now[(x * W + w) * region];
              for (uint32_t i = 0; i < j.size; ++i)
                mem[swizzled(j.dst + i, t ? t->swizzle : 0) - (j.dst - at)] = data[i];
              cursor[x] = at + room;
              tx[x] += j.size;
              landed[x].push_back({at, room});
            }
            multicast += j.mask != 0;
            remote += j.rank != ~0u;
          }
        }
        mapped += j.slot >= SLOTS;
        ++count[j.kind];
        list[b].push_back(j);
      }
      for (uint32_t b = 0; b < BLOCKS; ++b) {
        round_t& rr = rounds_of(b, w)[r];
        std::memset(&rr, 0, sizeof(rr));
        std::vector<job_t> order = list[b];
        std::shuffle(order.begin(), order.end(), rng);
        rr.tx = tx[b];
        rr.jobs = (uint32_t)order.size();
        std::memset(jobs_of(b, w, r), 0, J * sizeof(job_t));
        std::copy(order.begin(), order.end(), jobs_of(b, w, r));
        // Words of the last row of the copies that land here, the last word first.
        for (uint32_t l = 0; l < LANES; ++l) {
          const auto& p = landed[b][l % landed[b].size()];
          const uint32_t back = 4 * (l / (uint32_t)landed[b].size()) + 1;
          const uint32_t at = (p.first + p.second - std::min(back, p.second)) & ~3u;
          rr.probe[l] = arg.region_off + w * region + at;
          probe_at[((b * W + w) * R + r) * LANES + l] = at;
        }
        std::memcpy(&want[((b * W + w) * R + r) * region], &now[(b * W + w) * region], region);
      }
    }
  }
  std::printf("jobs: load %u, tensor %u (%u partly outside, %u outside at the start), by a map %u, prefetch %u + %u, copy %u, store %u; %u multicast, %u by the window\n",
              count[K_BLOAD], count[K_TLOAD], outside, oob_first, mapped, count[K_BPREFETCH], count[K_TPREFETCH], count[K_COPY],
              count[K_STORE], multicast, remote);

  const uint32_t threads = BLOCKS * W * LANES;
  std::vector<uint8_t> dump(want.size()), last(image.size()), gout(st_bytes);
  std::vector<uint32_t> probed(probe_at.size()), err(threads, ~0u);
  CHECK(vx_buffer_create(dev, image.size(), VX_MEM_READ, &ibuf));
  CHECK(vx_buffer_create(dev, dump.size(), VX_MEM_READ_WRITE, &dbuf));
  CHECK(vx_buffer_create(dev, probed.size() * 4, VX_MEM_READ_WRITE, &pbuf));
  CHECK(vx_buffer_create(dev, last.size(), VX_MEM_READ_WRITE, &fbuf));
  CHECK(vx_buffer_create(dev, threads * 4, VX_MEM_READ_WRITE, &ebuf));
  CHECK(vx_buffer_create(dev, MAPS * sizeof(vx_tensor_map_t), VX_MEM_READ, &mbuf));
  CHECK(vx_buffer_address(mbuf, &arg.maps_addr));
  CHECK(vx_buffer_address(ibuf, &arg.image_addr));
  CHECK(vx_buffer_address(dbuf, &arg.dump_addr));
  CHECK(vx_buffer_address(pbuf, &arg.probe_addr));
  CHECK(vx_buffer_address(fbuf, &arg.final_addr));
  CHECK(vx_buffer_address(ebuf, &arg.err_addr));
  CHECK(vx_enqueue_write(q, sbuf, 0, gsrc.data(), gsrc.size(), 0, nullptr, nullptr));
  CHECK(vx_enqueue_write(q, mbuf, 0, maps.data(), MAPS * sizeof(vx_tensor_map_t), 0, nullptr, nullptr));
  CHECK(vx_enqueue_write(q, gbuf, 0, gdst.data(), gdst.size(), 0, nullptr, nullptr));
  CHECK(vx_enqueue_write(q, ibuf, 0, image.data(), image.size(), 0, nullptr, nullptr));

  vx_module_h mod;
  vx_kernel_h kernel;
  CHECK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CHECK(vx_module_get_kernel(mod, "crowd_k", &kernel));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = kernel;
  li.args_host = &arg;
  li.args_size = sizeof(arg);
  li.ndim = 1;
  li.grid_dim[0] = BLOCKS;
  li.grid_dim[1] = li.grid_dim[2] = 1;
  li.block_dim[0] = W * LANES;
  li.block_dim[1] = li.block_dim[2] = 1;
  li.lmem_size = lm_bytes;
  li.cluster_dim[0] = BLOCKS;
  li.cluster_dim[1] = li.cluster_dim[2] = 1;
  li.cluster_policy = VX_CLUSTER_POLICY_SPREAD;
  vx_event_h ev = nullptr;
  CHECK(vx_enqueue_launch(q, &li, 0, nullptr, &ev));
  struct { void* to; vx_buffer_h from; uint64_t bytes; } back[] = {
    {dump.data(), dbuf, dump.size()}, {probed.data(), pbuf, probed.size() * 4}, {last.data(), fbuf, last.size()},
    {gout.data(), gbuf, gout.size()}, {err.data(), ebuf, threads * 4ull}};
  for (auto& x : back) {
    vx_event_h done = nullptr;
    CHECK(vx_enqueue_read(q, x.to, x.from, 0, x.bytes, 1, &ev, &done));
    CHECK(vx_event_wait_value(done, 1, VX_TIMEOUT_INFINITE));
    vx_event_release(done);
  }
  vx_event_release(ev);

  uint32_t errors = 0;
  auto wrong = [&](const char* what, uint32_t b, uint32_t w, uint32_t r, uint32_t at, uint32_t got, uint32_t exp) {
    if (errors++ < 20)
      std::printf("*** %s: SM %u warp %u round %u, at %u: %x, must be %x\n", what, b, w, r, at, got, exp);
  };
  for (uint32_t t = 0; t < threads; ++t)
    if (err[t])
      wrong(err[t] & ERR_WAIT ? "a phase never ended" : "a store was not there after its group's end",
            t / (W * LANES), t / LANES % W, 0, t % LANES, err[t], 0);
  for (uint32_t b = 0; b < BLOCKS; ++b) {
    for (uint32_t w = 0; w < W; ++w) {
      for (uint32_t r = 0; r < R; ++r) {
        const uint32_t n = (b * W + w) * R + r;
        const uint8_t* exp = &want[(size_t)n * region];
        for (uint32_t l = 0; l < LANES; ++l) {
          uint32_t v;
          std::memcpy(&v, exp + probe_at[n * LANES + l], 4);
          if (probed[n * LANES + l] != v)
            wrong("read at the end of the phase", b, w, r, probe_at[n * LANES + l], probed[n * LANES + l], v);
        }
        for (uint32_t i = 0; i < region; ++i)
          if (dump[(size_t)n * region + i] != exp[i])
            wrong("shared memory", b, w, r, i, dump[(size_t)n * region + i], exp[i]);
      }
      std::memcpy(&image[b * lm_bytes + arg.region_off + w * region], &now[(b * W + w) * region], region);
    }
    for (uint32_t i = src_off; i < lm_bytes; ++i)
      if (last[b * lm_bytes + i] != image[b * lm_bytes + i])
        wrong("shared memory at the end", b, 0, R, i, last[b * lm_bytes + i], image[b * lm_bytes + i]);
  }
  for (uint32_t i = 0; i < st_bytes; ++i)
    if (gout[i] != gwant[i])
      wrong("stored to global memory", 0, 0, 0, i, gout[i], gwant[i]);

  for (auto x : {sbuf, gbuf, ibuf, dbuf, pbuf, fbuf, ebuf, mbuf})
    vx_buffer_release(x);
  vx_kernel_release(kernel);
  vx_module_release(mod);
  vx_queue_release(q);
  vx_device_dump_perf(dev, stdout);
  vx_device_release(dev);
  if (errors) {
    std::printf("%u wrong\nFAILED!\n", errors);
    return 1;
  }
  std::printf("PASSED!\n");
  return 0;
}
