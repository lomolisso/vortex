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

// SimX twin of hw/unittest/noc_xbar: the switches in the shape of xbar_shape.h under
// the same traffic, every cycle compared with the golden. All of it is ticked
// once in one execution domain and once in one per CPC and per MP.

#include "mem/noc_xbar.h"
#include "xbar_cases.h"

using namespace vortex;
using namespace xbar_cases;

struct Pkt {
  std::vector<uint64_t> tags;   // of its flits
};

// Created before the network, so that its flits are on time.
class Source : public SimObject<Source> {
public:
  std::vector<SimChannel<LinkFlit<Pkt>>> Out;
  const Net::In* in = nullptr;

  Source(const SimContext& ctx, const char* name, uint32_t nodes)
    : SimObject<Source>(ctx, name)
    , Out(nodes, SimChannel<LinkFlit<Pkt>>(this)) {}

protected:
  void on_reset() {}
  void on_tick() {
    for (uint32_t i = 0; i < Out.size(); ++i) {
      if (!in->valid[i] || Out.at(i).full())
        continue;
      uint64_t t = in->flit[i].data;
      auto p = std::make_shared<Pkt>();
      p->tags = {t};
      Out.at(i).send(LinkFlit<Pkt>{p, tag::idx(t), tag::len(t)}, 0);
    }
  }
  friend class SimObject<Source>;
};

class Sink : public SimObject<Sink> {
public:
  std::vector<SimChannel<LinkFlit<Pkt>>> In;
  const Net::In* in = nullptr;
  Net::Out* out = nullptr;

  Sink(const SimContext& ctx, const char* name, uint32_t nodes, uint32_t depth)
    : SimObject<Sink>(ctx, name)
    , In(nodes, SimChannel<LinkFlit<Pkt>>(this, depth)) {}

protected:
  void on_reset() {}
  void on_tick() {
    for (uint32_t i = 0; i < In.size(); ++i) {
      out->valid[i] = !In.at(i).empty();
      if (!out->valid[i])
        continue;
      auto& f = In.at(i).peek();
      out->flit[i].data = f.pkt->tags[0];
      out->flit[i].head = f.head();
      out->flit[i].tail = f.tail();
      if (in->out_ready[i])
        In.at(i).pop();
    }
  }
  friend class SimObject<Sink>;
};

// Domains of the CPCs, with their SMs, and of the MPs, with their slices.
struct Domains {
  std::vector<uint32_t> cpc, mp;
};

class SimxDut : public Dut {
public:
  explicit SimxDut(const Domains& d)
    : req_("req", shape_.req(), d.cpc, d.mp)
    , rsp_("rsp", shape_.rsp(), d.mp, d.cpc) {
    for (uint32_t m = 0; m < shape_.mps; ++m)
      noc_join_places(*rsp_.rows[0][m], *req_.rows[1][m]);
  }

  void reset() override { SimPlatform::instance().reset(); }

  void cycle(const In& in, Out& out) override {
    req_.before(in.req, out.req);
    rsp_.before(in.rsp, out.rsp);
    SimPlatform::instance().tick();
    req_.after(in.req, out.req);
    rsp_.after(in.rsp, out.rsp);
  }

  bool idle() override { return req_.idle() && rsp_.idle(); }

  void meter(Meter& m) override {
    for (uint32_t h = 0; h < 3; ++h) {
      req_.meter(h, m.req[h]);
      rsp_.meter(h, m.rsp[h]);
    }
  }

private:
  struct Direction {
    using Switch = NocSwitch<Pkt>;
    NetCfg cfg;
    // One source and one sink per switch, in its domain.
    std::vector<Source::Ptr> sources;
    std::vector<LinkTx<Pkt>::Ptr> tx;
    std::vector<Switch::Ptr> rows[2];
    std::vector<LinkRx<Pkt>::Ptr> rx;
    std::vector<Sink::Ptr> sinks;
    std::vector<Net::In> src_in, dst_in;
    std::vector<Net::Out> dst_out;

    Direction(const std::string& name, const NetCfg& c, const std::vector<uint32_t>& near, const std::vector<uint32_t>& far)
      : cfg(c), src_in(c.row[0].units), dst_in(c.row[1].units), dst_out(c.row[1].units) {
      auto dst = [](const Pkt& p) { return tag::dst(p.tags[0]); };
      auto need = [](const Pkt& p) { return tag::need(p.tags[0]); };
      auto place = [](const Pkt& p) { return (tag::who(p.tags[0]) / XB_CPC_SMS) << 1 | (tag::need(p.tags[0]) == NEED_PUSH); };
      auto set = [](const Pkt& p) -> uint64_t { return tag::set(p.tags[0]); };
      for (uint32_t u = 0; u < cfg.row[0].units; ++u) {
        SimPlatform::DomainScope scope(near.at(u));
        const uint32_t ends = cfg.row[0].ends;
        std::string n = name + "0-" + std::to_string(u);
        sources.push_back(Source::Create((n + "-source").c_str(), ends));
        rows[0].push_back(Switch::Create(n.c_str(), cfg, 0, dst, need, place, set, u));
        for (uint32_t i = 0; i < ends; ++i) {
          tx.push_back(LinkTx<Pkt>::Create((n + "-tx" + std::to_string(i)).c_str(), cfg.link(0)));
          sources[u]->Out.at(i).bind(&tx.back()->In.at(0));
          noc_join_source(*tx.back(), *rows[0][u], i);
        }
      }
      for (uint32_t u = 0; u < cfg.row[1].units; ++u) {
        SimPlatform::DomainScope scope(far.at(u));
        const uint32_t ends = cfg.row[1].ends;
        std::string n = name + "1-" + std::to_string(u);
        rows[1].push_back(Switch::Create(n.c_str(), cfg, 1, dst, need, place, set, u));
        for (uint32_t i = 0; i < ends; ++i) {
          rx.push_back(LinkRx<Pkt>::Create((n + "-rx" + std::to_string(i)).c_str(), cfg.link(2)));
          noc_join_dest(*rows[1][u], i, *rx.back());
        }
        // After the receivers, so that it sees a flit in its arrival cycle.
        sinks.push_back(Sink::Create((n + "-sink").c_str(), ends, cfg.link(2).credits[0]));
        for (uint32_t i = 0; i < ends; ++i)
          rx[u * ends + i]->Out.at(0).bind(&sinks[u]->In.at(i));
      }
      noc_join<Pkt>(cfg, rows[0], rows[1]);
    }

    bool idle() const {
      for (auto& row : rows) {
        for (auto& s : row) {
          if (!s->idle())
            return false;
        }
      }
      return true;
    }

    void before(const Net::In& in, Net::Out& out) {
      const uint32_t near = cfg.row[0].ends, far = cfg.row[1].ends;
      for (uint32_t u = 0; u < sources.size(); ++u) {
        src_in[u].valid.assign(in.valid.begin() + u * near, in.valid.begin() + (u + 1) * near);
        src_in[u].flit.assign(in.flit.begin() + u * near, in.flit.begin() + (u + 1) * near);
        sources[u]->in = &src_in[u];
      }
      for (uint32_t u = 0; u < sinks.size(); ++u) {
        dst_in[u].out_ready.assign(in.out_ready.begin() + u * far, in.out_ready.begin() + (u + 1) * far);
        dst_out[u].valid.resize(far);
        dst_out[u].flit.resize(far);
        sinks[u]->in = &dst_in[u];
        sinks[u]->out = &dst_out[u];
      }
      out.in_ready.assign(cfg.srcs(), 0);
      out.valid.resize(cfg.dsts());
      out.flit.resize(cfg.dsts());
    }
    void after(const Net::In& in, Net::Out& out) {
      const uint32_t far = cfg.row[1].ends;
      for (uint32_t i = 0; i < cfg.srcs(); ++i)
        out.in_ready[i] = in.valid[i] && tx[i]->In.at(0).empty();
      for (uint32_t i = 0; i < cfg.dsts(); ++i) {
        out.valid[i] = dst_out[i / far].valid[i % far];
        out.flit[i] = dst_out[i / far].flit[i % far];
      }
    }

    void meter(uint32_t hop, std::vector<uint64_t>& m) const {
      const uint32_t beats = (hop == 1 || XB_ENDS_TOO) ? XB_SER / XB_CLK_MUL : 1;
      m.resize(cfg.links(hop));
      for (uint32_t i = 0; i < m.size(); ++i) {
        auto& row = rows[hop == 2 ? 1 : 0];
        const uint32_t per = (hop == 0) ? cfg.row[0].ends : (hop == 1) ? cfg.unit(0).outputs : cfg.row[1].ends;
        m[i] = beats * ((hop == 0) ? row[i / per]->in_flits(i % per) : row[i / per]->out_flits(i % per));
      }
    }
  };

  Shape shape_;
  Direction req_, rsp_;
};

int main(int argc, char** argv) {
  const char* only = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--only=", 7) == 0)
      only = argv[i] + 7;
  }
  auto& platform = SimPlatform::instance();
  std::printf("SimX, one domain\n");
  int rc;
  {
    SimxDut dut({std::vector<uint32_t>(XB_CPCS, 0), std::vector<uint32_t>(XB_MPS, 0)});
    rc = run_all(dut, only);
  }
  platform.finalize();
  std::printf("SimX, every CPC and every MP in a domain of its own\n");
  Domains d;
  for (uint32_t i = 0; i < XB_CPCS; ++i) d.cpc.push_back(i ? platform.alloc_domain() : 0);
  for (uint32_t i = 0; i < XB_MPS; ++i) d.mp.push_back(platform.alloc_domain());
  SimxDut dut(d);
  return run_all(dut, only) | rc;
}
