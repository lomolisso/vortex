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

// SimX twin of hw/unittest/noc_link: LinkTx and LinkRx through the same
// configurations and stimulus, every cycle compared with the golden. The ends
// are ticked once in one execution domain and once in two.

#include "mem/noc_link.h"
#include "link_cases.h"

#include <cstdlib>
#include <memory>

using namespace vortex;
using namespace link_cases;

using Pkt = std::vector<Ref::Flit>;

// The producer: created before the link, so its flits are on time, and in the
// first domain, which the serial scan ticks before the sink's.
class Source : public SimObject<Source> {
public:
  std::vector<SimChannel<LinkFlit<Pkt>>> Out;

  Source(const SimContext& ctx, const char* name, const Case& c, Report& rep, uint32_t seed)
    : SimObject<Source>(ctx, name)
    , Out(c.cfg.classes, SimChannel<LinkFlit<Pkt>>(this))
    , run(c, seed, rep) {}

  Run run;
  Ref::In in;
  bool more  = true;
  bool empty = false;
  LinkTx<Pkt>* tx = nullptr;

protected:
  void on_reset() {}
  void on_tick() {
    empty = tx->quiet();
    uint32_t held = 0;
    for (uint32_t c = 0; c < Out.size(); ++c)
      held |= uint32_t(Out.at(c).full()) << c;
    more = run.next(in);
    if (!more)
      return;
    for (uint32_t c = 0; c < Out.size(); ++c) {
      if (((in.valid & ~held) >> c) & 1) {
        // One-flit pointers with the packet's marks; the link reads only these.
        const auto& f = in.flit[c];
        if (f.head)
          seq_[c] = 0;
        LinkFlit<Pkt> l;
        l.pkt = std::make_shared<Pkt>(1, f);
        l.seq = seq_[c]++;
        l.len = f.tail ? l.seq + 1 : l.seq + 2;
        Out.at(c).send(l, 0);
      }
    }
  }

private:
  uint32_t seq_[MAX_CLASSES] = {};
  friend class SimObject<Source>;
};

class Sink : public SimObject<Sink> {
public:
  std::vector<SimChannel<LinkFlit<Pkt>>> In;

  Sink(const SimContext& ctx, const char* name, const Case& c, const Ref::In* in)
    : SimObject<Sink>(ctx, name)
    , in_(in) {
    In.reserve(c.cfg.classes);
    for (uint32_t k = 0; k < c.cfg.classes; ++k)
      In.emplace_back(this, c.cfg.credits[k]);
  }

  Ref::Out out;

protected:
  void on_reset() {}
  void on_tick() {
    out.valid = 0;
    for (uint32_t c = 0; c < In.size(); ++c) {
      if (In.at(c).empty())
        continue;
      const auto& f = In.at(c).peek();
      out.valid |= 1u << c;
      out.flit[c] = {f.pkt->at(0).data, f.head(), f.tail()};
      if ((in_->out_ready >> c) & 1)
        In.at(c).pop();
    }
  }

private:
  const Ref::In* in_;
  friend class SimObject<Sink>;
};

int main() {
  auto& platform = SimPlatform::instance();
  Report rep;
  hand_checks(rep);
  uint32_t other = platform.alloc_domain();
  auto list = cases();
  for (uint32_t split = 0; split < 2; ++split) {
    std::printf("noc_link (SimX): %zu configurations, %s\n", list.size(), split ? "ends in two domains" : "one domain");
    for (uint32_t i = 0; i < list.size(); ++i) {
      const auto& c = list[i];
      uint32_t rx_domain = split ? other : 0;
      auto src = Source::Create("source", c, rep, 1 + i + 100 * split);
      Link<Pkt> link("link", c.cfg, 0, rx_domain);
      src->tx = link.tx.get();
      Sink::Ptr sink;
      {
        SimPlatform::DomainScope scope(rx_domain);
        sink = Sink::Create("sink", c, &src->in);
      }
      for (uint32_t k = 0; k < c.cfg.classes; ++k) {
        src->Out.at(k).bind(&link.tx->In.at(k));
        link.rx->Out.at(k).bind(&sink->In.at(k));
      }
      platform.reset();
      while (true) {
        platform.tick();
        if (!src->more)
          break;
        auto out = sink->out;
        out.empty = src->empty;
        out.in_ready = 0;
        for (uint32_t k = 0; k < c.cfg.classes; ++k)
          out.in_ready |= uint32_t(((src->in.valid >> k) & 1) && link.tx->In.at(k).empty()) << k;
        src->run.observe(out);
      }
    }
  }
  std::printf("noc_link (SimX): %u checks, %u errors\n", rep.checks, rep.errors);
  return rep.errors ? 1 : 0;
}
