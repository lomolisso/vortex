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

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "constants.h"
#include "types.h"
#include "mem_block_pool.h"
#include "noc_link.h"
#include "packet_ref.h"

namespace vortex {

// The two adapters between today's memory channels and the packets of
// packet_ref.h, back to back over a credited link: MemReq -> packet -> link ->
// packet -> MemReq in front of the L2, and the same way back
// (hw/rtl/noc/VX_mem_to_link.sv, VX_link_to_mem.sv, VX_noc_mem_path.sv).

struct NocReqPkt {
  packet_ref::ReqHdr hdr;
  uint64_t trace = 0;
  packet_ref::Line     data{};
  packet_ref::ByteMask mask;     // sent as a flit of its own if hdr.bytes says so
};

struct NocRspPkt {
  packet_ref::RspHdr hdr;
  uint64_t trace = 0;
  packet_ref::Line data{};
};

// The tags of SimX are its own, wider than the hardware's: they are not cut to
// the tag field, everything else fits its field.
inline packet_ref::Shape noc_shape() {
  constexpr uint32_t group = NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  return {VX_CFG_NUM_PARTITIONS, VX_CFG_NUM_CLUSTERS * group / VX_CFG_NUM_PARTITIONS,
          VX_CFG_NUM_SLICES / VX_CFG_NUM_PARTITIONS, group, VX_CFG_LMEM_LOG_SIZE, 32};
}

constexpr uint32_t NOC_HALF = VX_CFG_MEM_BLOCK_SIZE;
static_assert(VX_CFG_L1_LINE_SIZE == NOC_HALF && packet_ref::LINE_SIZE % NOC_HALF == 0
           && NOC_HALF >= packet_ref::SECTOR_SIZE, "a request of the L2 lies in one packet line and fills whole sectors");
static_assert(log2ceil(VX_CFG_NUM_WARPS) <= packet_ref::WARP_WIDTH
           && log2ceil(VX_CFG_NUM_THREADS) <= packet_ref::THREAD_WIDTH, "a packet names every thread of an SM");

// The cores behind one memory port.
struct NocPort {
  uint32_t core_base = 0;
  uint32_t cores     = 1;

  static packet_ref::Node node(uint32_t cid) {
    auto s = noc_shape();
    return {cid / s.part_sms, packet_ref::SM, cid % s.part_sms};
  }

  // The SM that asks: the hart's, or the port's first where a unit behind the
  // port puts something else into the hart field.
  packet_ref::Node rqst(uint32_t hart_id) const {
    uint32_t cid = hart_id >> (log2ceil(VX_CFG_NUM_WARPS) + log2ceil(VX_CFG_NUM_THREADS));
    return node((cid >= core_base && cid < core_base + cores) ? cid : core_base);
  }
};

// The hardware's atomic codes (VX_gpu_pkg::amo_op_e), by MemOp from AMO_LR on.
constexpr std::array<uint8_t, 10> NOC_AMO_CODES = {0, 1, 3, 2, 6, 5, 4, 7, 8, 9};

inline uint32_t noc_amo_code(MemOp op) {
#ifdef VX_CFG_EXT_FPAMO_ENABLE
  if (memop_is_ptx_amo(op))
    return 0x10 + uint32_t(op) - uint32_t(MemOp::AMO_INC);
#endif
  return NOC_AMO_CODES.at(uint32_t(op) - uint32_t(MemOp::AMO_LR));
}

inline MemOp noc_amo_op(uint32_t code) {
#ifdef VX_CFG_EXT_FPAMO_ENABLE
  if (code >= 0x10)
    return MemOp(uint32_t(MemOp::AMO_INC) + code - 0x10);
#endif
  for (uint32_t i = 0; i < NOC_AMO_CODES.size(); ++i) {
    if (NOC_AMO_CODES[i] == code)
      return MemOp(uint32_t(MemOp::AMO_LR) + i);
  }
  __assert(false, "no such atomic");
  return MemOp::LD;
}

inline packet_ref::EKind noc_amo_kind(MemOp op, bool is_unsigned) {
#ifdef VX_CFG_EXT_FPAMO_ENABLE
  switch (op) {
  case MemOp::AMO_FADD:
  case MemOp::AMO_FADD2:
  case MemOp::AMO_FMIN2:
  case MemOp::AMO_FMAX2:
    return packet_ref::ELEM_FLOAT;
  case MemOp::AMO_FADD_BF:
  case MemOp::AMO_FADD2_BF:
  case MemOp::AMO_FMIN2_BF:
  case MemOp::AMO_FMAX2_BF:
    return packet_ref::ELEM_BFLOAT;
  default:
    break;
  }
#endif
  __unused(op);
  return is_unsigned ? packet_ref::ELEM_UNSIGNED : packet_ref::ELEM_SIGNED;
}

// Requests leave in the order they come. A requester that spreads its lines
// over several ports has several links, and only the L2's inputs put its
// stores in order: its fence leaves alone, once everything it sent before has
// been taken there.
class NocReqSend : public SimObject<NocReqSend> {
public:
  using Pkt  = NocReqPkt;
  using Flit = LinkFlit<Pkt>;

  std::vector<SimChannel<MemReq>> In;
  std::vector<SimChannel<Flit>>   Out;

  // `quiet(p)`: nothing of port p is on its way to the L2.
  NocReqSend(const SimContext& ctx, const char* name, const std::vector<NocPort>& ports,
             std::function<bool(uint32_t)> quiet)
    : SimObject<NocReqSend>(ctx, name)
    , In(ports.size(), SimChannel<MemReq>(this))
    , Out(ports.size(), SimChannel<Flit>(this))
    , ports_(ports)
    , cur_(ports.size())
    , quiet_(std::move(quiet))
    , shape_(noc_shape())
  {}

protected:
  void on_reset() {
    for (auto& c : cur_)
      c = Flit{};
  }

  void on_tick() {
    const uint32_t n = ports_.size();
    bool fence = false, still = true;
    if (n > 1) {
      for (uint32_t p = 0; p < n; ++p) {
        fence = fence || (!In.at(p).empty() && is_fence(In.at(p).peek()));
      }
      if (fence) {
        for (uint32_t p = 0; p < n; ++p) {
          still = still && !cur_.at(p).pkt && Out.at(p).size() == 0 && quiet_(p);
        }
      }
    }
    bool idle = true;
    for (uint32_t p = 0; p < n; ++p) {
      if (In.at(p).empty()) {
        idle = idle && In.at(p).size() == 0;
        continue;
      }
      idle = false;
      auto& cur = cur_.at(p);
      if (Out.at(p).full())
        continue;
      if (!cur.pkt) {
        if (fence && !(still && is_fence(In.at(p).peek())))
          continue;
        cur.pkt = this->packet(In.at(p).peek(), ports_.at(p));
        cur.seq = 0;
        cur.len = packet_ref::req_len(cur.pkt->hdr.op, cur.pkt->hdr.smask, cur.pkt->hdr.bytes);
        DT(3, this->name() << " packet" << p << ": " << In.at(p).peek());
      }
      Out.at(p).send(cur, 0);
      if (cur.tail()) {
        In.at(p).pop();
        cur = Flit{};
      } else {
        ++cur.seq;
      }
    }
    if (idle)
      this->tick_sleep();
  }

private:
  static bool is_fence(const MemReq& req) {
    return req.flags.fence || req.op == MemOp::FLUSH;
  }

  std::shared_ptr<const Pkt> packet(const MemReq& req, const NocPort& port) const {
    auto pkt = std::make_shared<Pkt>();
    auto& h = pkt->hdr;
    const uint32_t half = req.addr % packet_ref::LINE_SIZE / NOC_HALF * NOC_HALF;
    const uint32_t log_threads = log2ceil(VX_CFG_NUM_THREADS);

    MemFlags rest(req.flags);
    rest.io = 0;
    rest.fence = 0;
    rest.amo_unsigned = 0;
    __assert(rest.none(), "a flag that the L2 does not know");
    __assert(req.flags.io == (!is_fence(req) && get_addr_type(req.addr) == AddrType::IO), "the I/O property must follow from the address");

    h.addr = req.addr / packet_ref::LINE_SIZE;
    __assert((h.addr >> packet_ref::ADDR_WIDTH) == 0, "an address beyond the packets'");
    h.home = packet_ref::addr_map(shape_, h.addr);
    h.rqst = port.rqst(req.hart_id);
    h.ret  = NocPort::node(port.core_base);
    h.dst  = packet_ref::route(h.rqst, h.home, false).dst;
    h.tag  = req.tag;
    h.aux.warp   = (req.hart_id >> log_threads) % VX_CFG_NUM_WARPS;
    h.aux.thread = req.hart_id % VX_CFG_NUM_THREADS;
    pkt->trace = req.uuid;

    const uint32_t whole = ((1u << (NOC_HALF / packet_ref::SECTOR_SIZE)) - 1) << (half / packet_ref::SECTOR_SIZE);
    if (is_fence(req)) {
      h.op    = req.flags.fence ? packet_ref::FENCE : packet_ref::FLUSH;
      h.scope = packet_ref::SCOPE_GPU;
      h.smask = whole;
      return pkt;
    }
    if (req.op == MemOp::LD) {
      h.op    = packet_ref::RD;
      h.smask = whole;
      return pkt;
    }

    for (uint32_t b = 0; b < NOC_HALF; ++b) {
      pkt->mask[half + b] = (req.byteen >> b) & 1;
      if (req.data)
        pkt->data.at(half + b) = req.data->at(b);
    }
    auto code = packet_ref::code_bytes(pkt->mask);
    h.smask = code.smask;
    h.bytes = code.bytes;
    h.aux.first = code.first;
    h.aux.last  = code.last;
    if (req.op == MemOp::ST) {
      h.op = packet_ref::WR;
      return pkt;
    }

    __assert(memop_is_atomic(req.op), "a request that no packet carries");
    const uint32_t size = (pkt->mask.count() >= 8) ? 8 : 4;
    h.op = packet_ref::AT_RET;
    h.aux.aop   = noc_amo_code(req.op);
    h.aux.esize = log2ceil(size) - 1;
    h.aux.ekind = noc_amo_kind(req.op, req.flags.amo_unsigned);
#ifndef VX_CFG_H100_SM_ENABLE
    // The H100 SM path already sends the comparand this way.
    if (req.op == MemOp::AMO_CAS) {
      const uint32_t at = uint32_t(req.addr % packet_ref::LINE_SIZE) ^ (packet_ref::SECTOR_SIZE / 2);
      for (uint32_t b = 0; b < size; ++b)
        pkt->data.at(at + b) = uint8_t(req.amo_cmp >> (8 * b));
    }
#endif
    return pkt;
  }

  std::vector<NocPort> ports_;
  std::vector<Flit>    cur_;     // the next flit of an unfinished packet
  std::function<bool(uint32_t)> quiet_;
  packet_ref::Shape    shape_;

  friend class SimObject<NocReqSend>;
};

// What the reply of a request needs, under the tag the L2 returns; the
// hardware widens the bus tag by it.
class NocOpen {
public:
  struct Entry {
    packet_ref::Node ret;
    uint32_t tag   = 0;
    uint32_t smask = 0;
  };

  uint32_t add(const packet_ref::ReqHdr& h) {
    if (free_.empty()) {
      free_.push_back(entries_.size());
      entries_.emplace_back();
    }
    uint32_t i = free_.back();
    free_.pop_back();
    entries_.at(i) = {h.ret, h.tag, h.smask};
    return i;
  }

  Entry take(uint32_t i) {
    free_.push_back(i);
    return entries_.at(i);
  }

  void clear() {
    entries_.clear();
    free_.clear();
  }

private:
  std::vector<Entry>    entries_;
  std::vector<uint32_t> free_;
};

class NocReqRecv : public SimObject<NocReqRecv> {
public:
  using Pkt = NocReqPkt;

  SimChannel<LinkFlit<Pkt>> In;
  SimChannel<MemReq> Out;

  NocReqRecv(const SimContext& ctx, const char* name, uint32_t credits, std::shared_ptr<NocOpen> open)
    : SimObject<NocReqRecv>(ctx, name)
    , In(this, credits)
    , Out(this)
    , open_(std::move(open))
    , shape_(noc_shape())
  {}

protected:
  void on_reset() {
    open_->clear();
  }

  void on_tick() {
    if (In.empty()) {
      if (In.size() == 0)
        this->tick_sleep();
      return;
    }
    auto& flit = In.peek();
    if (flit.tail()) {
      if (Out.full())
        return;
      auto req = this->request(*flit.pkt);
      DT(3, this->name() << " request: " << req);
      Out.send(req, 0);
    }
    In.pop();
  }

private:
  MemReq request(const Pkt& pkt) {
    auto& h = pkt.hdr;
    const uint32_t per  = NOC_HALF / packet_ref::SECTOR_SIZE;
    const uint32_t half = packet_ref::kth_sector(h.smask, 0) / per * per;
    __assert((h.smask & ~(((1u << per) - 1) << half)) == 0, "a packet wider than the L2's port");

    MemReq req;
    uint64_t addr = h.addr * packet_ref::LINE_SIZE + half * packet_ref::SECTOR_SIZE;
    req.uuid    = pkt.trace;
    req.hart_id = make_hart_id(h.rqst.part * shape_.part_sms + h.rqst.index, h.aux.warp, h.aux.thread);
    // An I/O request goes around the cache, which a fence must not do wherever it points.
    const bool fence = (h.op == packet_ref::FENCE || h.op == packet_ref::FLUSH);
    req.flags.io = !fence && get_addr_type(addr) == AddrType::IO;

    const bool atomic = (h.op == packet_ref::AT || h.op == packet_ref::AT_RET);
    switch (h.op) {
    case packet_ref::RD:     req.op = MemOp::LD; break;
    case packet_ref::FENCE:  req.op = MemOp::LD; req.flags.fence = 1; break;
    case packet_ref::FLUSH:  req.op = MemOp::FLUSH; break;
    case packet_ref::WR:     req.op = MemOp::ST; break;
    case packet_ref::AT_RET: req.op = noc_amo_op(h.aux.aop); break;
    default: __assert(false, "a request that the L2 does not know");
    }
    if (h.op != packet_ref::WR)
      req.tag = open_->add(h);
    if (packet_ref::has_payload(h.op)) {
      auto mask = packet_ref::has_mask_flit(h.op, h.bytes) ? pkt.mask
                : packet_ref::byte_mask(h.smask, h.bytes, h.aux.first, h.aux.last);
      req.data = make_mem_block();
      for (uint32_t b = 0; b < NOC_HALF; ++b) {
        req.byteen |= uint64_t(mask[half * packet_ref::SECTOR_SIZE + b]) << b;
        req.data->at(b) = pkt.data.at(half * packet_ref::SECTOR_SIZE + b);
      }
      uint32_t first = 0;
      while (first < NOC_HALF && !((req.byteen >> first) & 1))
        ++first;
      if (atomic) {
        const uint32_t size = 2u << h.aux.esize;
        first = first / size * size;
        req.flags.amo_unsigned = (h.aux.ekind == packet_ref::ELEM_UNSIGNED);
#ifndef VX_CFG_H100_SM_ENABLE
        if (req.op == MemOp::AMO_CAS) {
          for (uint32_t b = 0; b < size; ++b)
            req.amo_cmp |= uint64_t(req.data->at((first ^ (packet_ref::SECTOR_SIZE / 2)) + b)) << (8 * b);
        }
#endif
      }
      addr += first % NOC_HALF;
    }
    req.addr = addr;
    return req;
  }

  std::shared_ptr<NocOpen> open_;
  packet_ref::Shape shape_;

  friend class SimObject<NocReqRecv>;
};

class NocRspSend : public SimObject<NocRspSend> {
public:
  using Pkt = NocRspPkt;

  SimChannel<MemRsp> In;
  SimChannel<LinkFlit<Pkt>> Out;

  NocRspSend(const SimContext& ctx, const char* name, std::shared_ptr<NocOpen> open)
    : SimObject<NocRspSend>(ctx, name)
    , In(this)
    , Out(this)
    , open_(std::move(open))
  {}

protected:
  void on_tick() {
    if (In.empty()) {
      if (In.size() == 0)
        this->tick_sleep();
      return;
    }
    if (Out.full())
      return;
    auto& rsp = In.peek();
    auto  e   = open_->take(rsp.tag);
    auto  pkt = std::make_shared<Pkt>();
    pkt->hdr.op    = packet_ref::DATA;
    pkt->hdr.dst   = e.ret;
    pkt->hdr.tag   = e.tag;
    pkt->hdr.smask = e.smask;
    pkt->trace     = rsp.uuid;
    __assert(rsp.data, "an answer of the L2 carries data");
    for (uint32_t b = 0; b < packet_ref::LINE_SIZE; ++b) {
      if ((e.smask >> (b / packet_ref::SECTOR_SIZE)) & 1)
        pkt->data.at(b) = rsp.data->at(b % NOC_HALF);
    }
    Out.send(LinkFlit<Pkt>{pkt, 0, 1}, 0);
    In.pop();
  }

private:
  std::shared_ptr<NocOpen> open_;

  friend class SimObject<NocRspSend>;
};

class NocRspRecv : public SimObject<NocRspRecv> {
public:
  using Pkt = NocRspPkt;

  SimChannel<LinkFlit<Pkt>> In;
  SimChannel<MemRsp> Out;

  NocRspRecv(const SimContext& ctx, const char* name, uint32_t credits, const NocPort& port)
    : SimObject<NocRspRecv>(ctx, name)
    , In(this, credits)
    , Out(this)
    , self_(NocPort::node(port.core_base))
  {}

protected:
  void on_tick() {
    if (In.empty()) {
      if (In.size() == 0)
        this->tick_sleep();
      return;
    }
    if (Out.full())
      return;
    auto& pkt = *In.peek().pkt;
    __assert(pkt.hdr.dst == self_, "a reply at the wrong SM");
    const uint32_t per  = NOC_HALF / packet_ref::SECTOR_SIZE;
    const uint32_t half = packet_ref::kth_sector(pkt.hdr.smask, 0) / per * NOC_HALF;
    auto block = make_mem_block();
    for (uint32_t b = 0; b < NOC_HALF; ++b)
      block->at(b) = pkt.data.at(half + b);
    // A reply names no hart: the tag finds the requester, as in the hardware.
    Out.send(MemRsp(pkt.hdr.tag, 0, pkt.trace, block), 0);
    In.pop();
  }

private:
  packet_ref::Node self_;

  friend class SimObject<NocRspRecv>;
};

// The memory ports of one requester through both adapters and their links.
// Create the request half before the L2 and the reply half after it, so that
// each adds only its link's cycles.
class NocMemPath {
public:
  NocMemPath(const std::string& name, const std::vector<NocPort>& ports)
    : name_(name)
    , ports_(ports)
    , req_cfg_(link_cfg(packet_ref::REQ_MAX_LEN))
    , rsp_cfg_(link_cfg(1))
  {
    send_ = NocReqSend::Create((name + "-req-send").c_str(), ports, [this](uint32_t p) {
      return req_.at(p).tx->quiet() && recv_.at(p)->Out.size() == 0;
    });
    const uint32_t domain = SimPlatform::instance().build_domain();
    for (uint32_t p = 0; p < ports.size(); ++p) {
      auto id = std::to_string(p);
      open_.push_back(std::make_shared<NocOpen>());
      req_.emplace_back(name + "-req" + id, req_cfg_, domain, domain);
      recv_.push_back(NocReqRecv::Create((name + "-req-recv" + id).c_str(), req_cfg_.credits[0], open_.at(p)));
      send_->Out.at(p).bind(&req_.at(p).tx->In.at(0));
      req_.at(p).rx->Out.at(0).bind(&recv_.at(p)->In);
    }
  }

  NocMemPath(const NocMemPath&) = delete;
  NocMemPath& operator=(const NocMemPath&) = delete;

  void create_reply() {
    const uint32_t domain = SimPlatform::instance().build_domain();
    for (uint32_t p = 0; p < ports_.size(); ++p) {
      auto id = std::to_string(p);
      rsp_send_.push_back(NocRspSend::Create((name_ + "-rsp-send" + id).c_str(), open_.at(p)));
      rsp_.emplace_back(name_ + "-rsp" + id, rsp_cfg_, domain, domain);
      rsp_recv_.push_back(NocRspRecv::Create((name_ + "-rsp-recv" + id).c_str(), rsp_cfg_.credits[0], ports_.at(p)));
      rsp_send_.at(p)->Out.bind(&rsp_.at(p).tx->In.at(0));
      rsp_.at(p).rx->Out.at(0).bind(&rsp_recv_.at(p)->In);
    }
  }

  // The SM's side and the L2's side of port p.
  SimChannel<MemReq>& req_in(uint32_t p)  { return send_->In.at(p); }
  SimChannel<MemReq>& req_out(uint32_t p) { return recv_.at(p)->Out; }
  SimChannel<MemRsp>& rsp_in(uint32_t p)  { return rsp_send_.at(p)->In; }
  SimChannel<MemRsp>& rsp_out(uint32_t p) { return rsp_recv_.at(p)->Out; }

private:
  static LinkCfg link_cfg(uint32_t max_len) {
    LinkCfg cfg;
    cfg.classes = 1;
    cfg.ser     = VX_CFG_NOC_LINK_SER;
    cfg.clk_div = VX_CFG_NOC_LINK_CLK_DIV;
    cfg.clk_mul = VX_CFG_NOC_LINK_CLK_MUL;
    cfg.stages  = VX_CFG_NOC_LINK_STAGES;
    cfg.max_len[0] = max_len;
    cfg.credits[0] = cfg.full_rate_credits(max_len);
    return cfg;
  }

  std::string name_;
  std::vector<NocPort> ports_;
  LinkCfg req_cfg_;
  LinkCfg rsp_cfg_;
  std::vector<std::shared_ptr<NocOpen>> open_;
  NocReqSend::Ptr send_;
  std::vector<Link<NocReqPkt>>  req_;
  std::vector<NocReqRecv::Ptr>  recv_;
  std::vector<NocRspSend::Ptr>  rsp_send_;
  std::vector<Link<NocRspPkt>>  rsp_;
  std::vector<NocRspRecv::Ptr>  rsp_recv_;
};

} // namespace vortex
