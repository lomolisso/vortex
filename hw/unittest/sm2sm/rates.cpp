// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Rates of the golden SM-to-SM network (sw/common/sm2sm_ref.h) under traffic
// that never pauses. One line per case: data flits per SM and cycle, all SMs and
// the slowest one, over 30,000 cycles.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include "sm2sm_ref.h"
#include "vx_hash.h"

struct Msg {
  uint32_t src = 0, len = 0, kind = 0, count = 0;
  uint64_t id = 0, born = 0;
};
using Net = sm2sm_ref::NetRef<Msg>;

enum Kind { COPY, STORE, READ, ACK, DATA };

int main(int argc, char** argv) {
  sm2sm_ref::NetCfg cfg;
  std::string op = "copy", to = "perm", len = "4", lines = "random";
  uint32_t seed = 1, window = 64, coalesce = 1, reserve = 32, hash = 1;
  uint64_t warm = 3000, span = 30000;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto e = a.find('=');
    if (e == std::string::npos) { std::printf("key=value, not %s\n", argv[i]); return 2; }
    std::string k = a.substr(0, e), v = a.substr(e + 1);
    uint32_t x = std::strtoul(v.c_str(), nullptr, 0);
    if (k == "topology") cfg.topology = (v == "flat") ? sm2sm_ref::FLAT : sm2sm_ref::PLANES;
    else if (k == "cpcs") cfg.cpcs = x;
    else if (k == "up") cfg.uplinks = x;
    else if (k == "planes") cfg.planes = x;
    else if (k == "r0") cfg.reads[0] = x;
    else if (k == "r1") cfg.reads[1] = x;
    else if (k == "r2") cfg.reads[2] = x;
    else if (k == "d0") cfg.depth[0] = x;
    else if (k == "d1") cfg.depth[1] = x;
    else if (k == "d2") cfg.depth[2] = x;
    else if (k == "end") cfg.end_depth = x;
    else if (k == "wait") cfg.wait = x;
    else if (k == "stages") cfg.stages.fill(x);
    else if (k == "op") op = v;
    else if (k == "to") to = v;
    else if (k == "len") len = v;
    else if (k == "lines") lines = v;
    else if (k == "seed") seed = x;
    else if (k == "window") window = x;
    else if (k == "hash") hash = x;
    else if (k == "coalesce") coalesce = x;
    else { std::printf("unknown %s\n", argv[i]); return 2; }
  }
  if ((cfg.uplinks & (cfg.uplinks - 1)) != 0) { std::printf("refused: uplinks no power of two\n"); return 2; }
  if (auto e = cfg.refused()) { std::printf("refused: %s\n", e); return 2; }

  const uint32_t n = cfg.ends(), per = cfg.cpc_sms();
  std::mt19937_64 rng(seed);
  std::vector<uint32_t> perm(n);
  for (uint32_t i = 0; i < n; ++i) perm[i] = i;
  if (to == "perm") {
    bool ok;
    do {
      std::shuffle(perm.begin(), perm.end(), rng);
      ok = true;
      for (uint32_t i = 0; i < n; ++i) ok = ok && perm[i] / per != i / per;
    } while (!ok);
  } else if (to == "shift") {
    for (uint32_t i = 0; i < n; ++i) perm[i] = (i + per) % n;
  }

  struct Sm {
    std::deque<Net::F> out[2];
    std::deque<uint32_t> path[2];
    uint64_t line = 0, next = 0, data = 0;
    uint32_t open = 0;                    // reads
    std::vector<uint32_t> owed, still;    // stores to acknowledge, per source; epochs without one
  };
  std::vector<Sm> sm(n);
  for (auto& s : sm) { s.owed.assign(n, 0); s.still.assign(n, 0); s.line = (lines == "same") ? 0 : rng() >> 30; }
  Net net(cfg);
  Net::In in(n);
  uint64_t lat_sum = 0, lat_n = 0;

  auto put = [&](uint32_t s, uint32_t cls, uint32_t dst, uint32_t path, uint32_t flits, Msg m) {
    m.src = s; m.len = flits;
    for (uint32_t k = 0; k < flits; ++k) {
      Net::F f; f.data = m; f.dst = dst; f.head = (k == 0); f.tail = (k + 1 == flits);
      sm[s].out[cls].push_back(f);
      sm[s].path[cls].push_back(path);
    }
  };

  auto path = [&](uint64_t line, uint32_t dst) { return vx_hash_sm2sm_path(line, dst, cfg.uplinks, hash); };

  const bool one = (to == "one");         // a single packet, for its latency
  for (uint64_t t = 0; t < warm + span; ++t) {
    if (t == warm) for (auto& s : sm) s.data = 0;
    for (uint32_t i = 0; i < n; ++i) {
      auto& s = sm[i];
      if (one && (i != 0 || s.next != 0)) continue;
      if (to == "hot" && i == 0) continue;
      while (s.out[0].size() < 8 && !(op == "read" && s.open >= window) && !(one && s.next != 0)) {
        uint64_t line = (lines == "random") ? rng() >> 20 : s.line++;
        uint32_t dst = perm[i];
        if (to == "random") { do dst = rng() % n; while (dst == i); }
        if (to == "hot") dst = 0;
        if (one) dst = n - 1;
        uint32_t f = (len == "mix") ? 1 + rng() % 5 : std::atoi(len.c_str());
        Msg m; m.id = s.next++; m.born = t; m.count = f;
        m.kind = (op == "read") ? READ : (op == "store") ? STORE : COPY;
        s.open += (op == "read");
        put(i, 0, dst, path(line, dst), (op == "read") ? 1 : f, m);
      }
    }
    for (uint32_t i = 0; i < n; ++i) {
      in.valid[i] = 0;
      for (uint32_t c = 0; c < 2; ++c) {
        if (sm[i].out[c].empty()) continue;
        in.valid[i] |= 1u << c;
        in.flit[i][c] = sm[i].out[c].front();
        in.path[i][c] = sm[i].path[c].front();
      }
      in.out_ready[i] = 2 | uint32_t(sm[i].out[1].size() + 4 <= reserve);
    }
    auto& o = net.tick(in);
    for (uint32_t i = 0; i < n; ++i) {
      auto& s = sm[i];
      for (uint32_t c = 0; c < 2; ++c) {
        if ((o.valid[i] >> c) & (in.out_ready[i] >> c) & 1) {
          auto& f = o.flit[i][c];
          if (f.data.kind == COPY || f.data.kind == STORE || f.data.kind == DATA) ++s.data;
          if (f.tail) {
            lat_sum += t - f.data.born; ++lat_n;
            if (f.data.kind == READ) {
              Msg m; m.kind = DATA; m.id = f.data.id; m.born = f.data.born;
              put(i, 1, f.data.src, path(f.data.id, f.data.src), f.data.count, m);
            } else if (f.data.kind == STORE) {
              ++s.owed[f.data.src]; s.still[f.data.src] = 0;
              if (s.owed[f.data.src] >= coalesce) {
                Msg m; m.kind = ACK; m.count = s.owed[f.data.src]; m.born = t;
                put(i, 1, f.data.src, path(i, f.data.src), 1, m);
                s.owed[f.data.src] = 0;
              }
            } else if (f.data.kind == DATA) {
              --s.open;
            }
          }
        }
      }
    }
    for (uint32_t i = 0; i < n; ++i) {
      for (uint32_t c = 0; c < 2; ++c) {
        if ((o.in_ready[i] >> c) & 1) { sm[i].out[c].pop_front(); sm[i].path[c].pop_front(); }
      }
    }
    if (one && lat_n != 0) break;
  }

  std::string what;
  for (int i = 1; i < argc; ++i) { what += argv[i]; what += ' '; }
  if (one) {
    std::printf("%-90s cycles %llu\n", what.c_str(), (unsigned long long)lat_sum);
    return lat_n == 1 ? 0 : 1;
  }
  uint64_t sum = 0, low = ~0ull;
  uint32_t takers = 0;
  for (uint32_t i = 0; i < n; ++i) {
    if (to == "hot" && i != 0) continue;
    sum += sm[i].data; low = std::min(low, sm[i].data); ++takers;
  }
  std::printf("%-90s rate %.3f slowest %.3f latency %.1f\n", what.c_str(), double(sum) / takers / span, double(low) / span,
              lat_n ? double(lat_sum) / lat_n : 0.0);
  return sum ? 0 : 1;
}
