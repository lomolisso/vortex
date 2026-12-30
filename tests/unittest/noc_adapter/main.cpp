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

// The fence of a requester with several memory ports, each with its own link:
// it may reach the L2 only after every request that the adapters had taken
// before it, on any port. Random traffic, gaps and L2 stalls; also checked:
// each port's requests arrive once, unchanged and in order.

#include "mem/noc_adapter.h"

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>

using namespace vortex;

static uint32_t checks, errors;

static void check(bool ok, const char* what, uint32_t port) {
  ++checks;
  if (!ok && ++errors <= 20)
    std::printf("ERROR: port %u: %s\n", port, what);
}

// What each port sent, and how much of it the adapters took and the L2 saw.
struct Ports {
  struct Sent {
    MemReq req;
    std::vector<uint64_t> before;   // requests of each port taken in earlier cycles
  };
  struct Port {
    std::deque<Sent> moving;
    uint64_t taken = 0, taken_at = 0, delivered = 0;
  };
  std::vector<Port> port;
  uint32_t fences = 0;              // compared with requests of another port

  explicit Ports(uint32_t n) : port(n) {}

  void take(uint32_t p) {
    const uint64_t now = SimPlatform::instance().cycles();
    auto& own = port.at(p);
    auto& r = own.moving.at(own.taken - own.delivered);
    for (auto& q : port)
      r.before.push_back(q.taken - (q.taken != 0 && q.taken_at == now));
    ++own.taken;
    own.taken_at = now;
  }

  void deliver(uint32_t p, const MemReq& got) {
    auto& own = port.at(p);
    if (own.delivered == own.taken) {
      check(false, "a request that nobody sent", p);
      return;
    }
    const auto want = own.moving.front();
    own.moving.pop_front();
    check(got.op == want.req.op && got.flags == want.req.flags && got.addr / NOC_HALF == want.req.addr / NOC_HALF
       && got.uuid == want.req.uuid && got.byteen == want.req.byteen, "another request than the one sent", p);
    if (want.req.flags.fence || want.req.op == MemOp::FLUSH) {
      for (uint32_t q = 0; q < port.size(); ++q) {
        check(port.at(q).delivered >= want.before.at(q), "a fence ahead of an earlier request", p);
        fences += (q != p) && want.before.at(q) != 0;
      }
    }
    ++own.delivered;
  }

  uint64_t delivered() const {
    uint64_t n = 0;
    for (auto& p : port)
      n += p.delivered;
    return n;
  }
};

class Source : public SimObject<Source> {
public:
  std::vector<SimChannel<MemReq>> Out;

  Source(const SimContext& ctx, const char* name, Ports& ports, uint32_t count)
    : SimObject<Source>(ctx, name)
    , Out(ports.port.size(), SimChannel<MemReq>(this))
    , ports_(ports)
    , left_(ports.port.size(), count)
    , rng_(11) {}

  uint32_t rate = 8;                // how often of 8 cycles a port sends

protected:
  void on_tick() {
    for (uint32_t p = 0; p < Out.size(); ++p) {
      if (left_.at(p) == 0 || Out.at(p).full() || rng_() % 8 >= rate)
        continue;
      auto req = this->request();
      Out.at(p).send(req, 0);
      ports_.port.at(p).moving.push_back({req, {}});
      --left_.at(p);
    }
  }

private:
  MemReq request() {
    MemReq req(MemOp::LD, 0x10000000 + uint64_t(rng_() % 0x10000) * NOC_HALF);
    req.uuid = ++uuid_;
    const uint32_t kind = rng_() % 16;
    if (kind == 0) {
      req.flags.fence = 1;
    } else if (kind == 1) {
      req.op = MemOp::FLUSH;
    } else if (kind >= 6) {
      // Whole, or a byte of every word: two flits or three.
      req.op = MemOp::ST;
      req.byteen = ~0ull >> (64 - NOC_HALF);
      if (kind >= 11)
        req.byteen &= 0x1111111111111111ull;
      req.data = make_mem_block();
    }
    return req;
  }

  Ports& ports_;
  std::vector<uint32_t> left_;
  std::mt19937 rng_;
  uint64_t uuid_ = 0;

  friend class SimObject<Source>;
};

class Sink : public SimObject<Sink> {
public:
  std::vector<SimChannel<MemReq>> In;

  Sink(const SimContext& ctx, const char* name, Ports& ports)
    : SimObject<Sink>(ctx, name)
    , In(ports.port.size(), SimChannel<MemReq>(this))
    , ports_(ports)
    , rng_(7) {}

  uint32_t rate = 8;                // how often of 8 cycles the L2 takes a port's request

protected:
  void on_tick() {
    for (uint32_t p = 0; p < In.size(); ++p) {
      if (In.at(p).empty() || rng_() % 8 >= rate)
        continue;
      ports_.deliver(p, In.at(p).peek());
      In.at(p).pop();
    }
  }

private:
  Ports& ports_;
  std::mt19937 rng_;

  friend class SimObject<Sink>;
};

int main() {
  auto& platform = SimPlatform::instance();
  const uint32_t rates[][2] = {{8, 8}, {8, 2}, {3, 8}, {5, 5}};
  constexpr uint32_t COUNT = 4000;
  // The platform keeps every object, so what they use stays too.
  std::deque<Ports> all;
  std::deque<NocMemPath> paths;
  for (uint32_t n : {2u, 4u}) {
    for (auto& r : rates) {
      auto& ports = all.emplace_back(n);
      auto src = Source::Create("source", ports, COUNT);
      auto& path = paths.emplace_back("path" + std::to_string(paths.size()), std::vector<NocPort>(n, NocPort{0, VX_CFG_SOCKET_SIZE}));
      auto sink = Sink::Create("sink", ports);
      src->rate  = r[0];
      sink->rate = r[1];
      for (uint32_t p = 0; p < n; ++p) {
        path.req_in(p).pop_callback([&ports, p]() { ports.take(p); });
        src->Out.at(p).bind(&path.req_in(p));
        path.req_out(p).bind(&sink->In.at(p));
      }
      platform.reset();
      uint64_t seen = 0;
      for (uint32_t idle = 0; seen < uint64_t(n) * COUNT && idle < 2000; ++idle) {
        platform.tick();
        if (ports.delivered() != seen) {
          seen = ports.delivered();
          idle = 0;
        }
      }
      check(seen == uint64_t(n) * COUNT, "requests that never arrive", 0);
      check(ports.fences > 100, "too few fences to compare", 0);
      std::printf("noc_adapter (SimX): %u ports, sent %u/8, taken %u/8: %u fences against requests of another port\n",
                  n, r[0], r[1], ports.fences);
    }
  }
  std::printf("noc_adapter (SimX): %u checks, %u errors\n", checks, errors);
  return errors ? 1 : 0;
}
