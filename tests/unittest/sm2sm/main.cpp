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

// SimX twin of hw/unittest/sm2sm: the three level objects in their places with the
// SMs' link ends, through the same stimulus, every cycle against the golden.

#include "mem/sm2sm.h"
#include "sm2sm_cases.h"

#include <memory>

using namespace vortex;
using namespace sm2sm_cases;

struct Pkt : Sm2SmPkt {
  Net::F flit;
};
using Tx = LinkTx<Sm2SmPkt>;
using Rx = LinkRx<Sm2SmPkt>;

// Created before the SMs' sending ends, so its flits are on time.
class Source : public SimObject<Source> {
public:
  std::vector<std::vector<SimChannel<LinkFlit<Sm2SmPkt>>>> Out;    // per SM and class
  const Net::In* in = nullptr;
  const Offers* offers = nullptr;

  Source(const SimContext& ctx, const char* name, uint32_t n)
    : SimObject<Source>(ctx, name), seq_(n) {
    Out.reserve(n);
    for (uint32_t i = 0; i < n; ++i)
      Out.emplace_back(CLASSES, SimChannel<LinkFlit<Sm2SmPkt>>(this));
  }

protected:
  void on_reset() {}
  void on_tick() {
    for (uint32_t i = 0; i < Out.size(); ++i) {
      for (uint32_t c = 0; c < CLASSES; ++c) {
        if (((in->valid[i] >> c) & 1) == 0 || Out[i][c].full())
          continue;
        // One-flit packets with the marks of the real one; a link reads only these.
        auto& o = (*offers)[i][c];
        auto p  = std::make_shared<Pkt>();
        p->dst  = o.sm;
        p->key  = o.line;
        p->flit = o.flit;
        auto& seq = seq_[i][c];
        if (o.flit.head)
          seq = 0;
        LinkFlit<Sm2SmPkt> f;
        f.pkt = p;
        f.seq = seq++;
        f.len = o.flit.tail ? seq : seq + 1;
        Out[i][c].send(f, 0);
      }
    }
  }

private:
  std::vector<std::array<uint32_t, CLASSES>> seq_;
  friend class SimObject<Source>;
};

// Created after the SMs' receiving ends.
class Sink : public SimObject<Sink> {
public:
  std::vector<std::vector<SimChannel<LinkFlit<Sm2SmPkt>>>> In;     // per SM and class
  const Net::In* in = nullptr;
  Net::Out out;

  Sink(const SimContext& ctx, const char* name, uint32_t n, uint32_t depth)
    : SimObject<Sink>(ctx, name) {
    In.reserve(n);
    for (uint32_t i = 0; i < n; ++i)
      In.emplace_back(CLASSES, SimChannel<LinkFlit<Sm2SmPkt>>(this, depth));
    out.in_ready.resize(n);
    out.valid.resize(n);
    out.flit.resize(n);
  }

protected:
  void on_reset() {}
  void on_tick() {
    for (uint32_t i = 0; i < In.size(); ++i) {
      out.valid[i] = 0;
      for (uint32_t c = 0; c < CLASSES; ++c) {
        if (In[i][c].empty())
          continue;
        auto f = In[i][c].peek();
        out.valid[i] |= 1u << c;
        out.flit[i][c] = static_cast<const Pkt*>(f.pkt.get())->flit;
        if ((in->out_ready[i] >> c) & 1)
          In[i][c].pop();
      }
    }
  }

  friend class SimObject<Sink>;
};

class Twin : public Dut {
public:
  Twin() {
    auto cfg = sm2sm_ref::built();
    uint32_t n = cfg.ends();
    src_ = Source::Create("source", n);
    for (uint32_t i = 0; i < n; ++i)
      tx_.push_back(Tx::Create(("tx" + std::to_string(i)).c_str(), cfg.to_net()));
    gpc_ = Sm2SmGpc::Create("gpc", cfg);
    for (uint32_t c = 0; c < cfg.cpcs; ++c) {
      cpc_.push_back(Sm2SmCpc::Create(("cpc" + std::to_string(c)).c_str(), cfg));
      auto& cpc = *cpc_.back();
      for (uint32_t t = 0; t < cfg.tpcs; ++t) {
        tpc_.push_back(Sm2SmTpc::Create(("cpc" + std::to_string(c) + "-tpc" + std::to_string(t)).c_str(), cfg));
        for (uint32_t s = 0; s < cfg.sms; ++s)
          cpc.Dn.join(tpc_.back()->Up, s, t * cfg.sms + s);
      }
      for (uint32_t u = 0; u < cpc.Up.size(); ++u)
        gpc_->Dn.join(cpc.Up, u, c * cpc.Up.size() + u);
    }
    for (uint32_t i = 0; i < n; ++i)
      rx_.push_back(Rx::Create(("rx" + std::to_string(i)).c_str(), cfg.to_sm()));
    sink_ = Sink::Create("sink", n, cfg.end_depth);
    for (uint32_t i = 0; i < n; ++i) {
      tpc_[i / cfg.sms]->Dn.join(*tx_[i], *rx_[i], i % cfg.sms);
      for (uint32_t c = 0; c < CLASSES; ++c) {
        src_->Out[i][c].bind(&tx_[i]->In.at(c));
        rx_[i]->Out.at(c).bind(&sink_->In[i][c]);
      }
    }
    SimPlatform::instance().reset();
  }

  std::array<uint32_t, CLASSES> key_bits() const override { return {{7, 12}}; }

  Net::Out tick(const Net::In& in, const Offers& offers) override {
    src_->in = sink_->in = &in;
    src_->offers = &offers;
    SimPlatform::instance().tick();
    auto out = sink_->out;
    for (uint32_t i = 0; i < tx_.size(); ++i) {
      out.in_ready[i] = 0;
      for (uint32_t c = 0; c < CLASSES; ++c)
        out.in_ready[i] |= uint32_t(((in.valid[i] >> c) & 1) && tx_[i]->In.at(c).empty()) << c;
    }
    return out;
  }

  // Nothing left inside once the bench has drained it.
  bool idle() const {
    for (auto& c : cpc_) if (!c->idle()) return false;
    return gpc_->idle();
  }

private:
  Source::Ptr src_;
  std::vector<Tx::Ptr> tx_;
  Sm2SmGpc::Ptr gpc_;
  std::vector<Sm2SmCpc::Ptr> cpc_;
  std::vector<Sm2SmTpc::Ptr> tpc_;
  std::vector<Rx::Ptr> rx_;
  Sink::Ptr sink_;
};

int main() {
  Report rep;
  Twin dut;
  std::printf("sm2sm (SimX)\n");
  Bench(dut, rep).run();
  rep.check(dut.idle(), "the network is not idle at the end");
  std::printf("sm2sm (SimX): %u checks, %u errors\n", rep.checks, rep.errors);
  return rep.errors ? 1 : 0;
}
