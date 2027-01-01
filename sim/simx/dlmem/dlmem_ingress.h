// Copyright © 2019-2026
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

#include <cstdint>
#include <deque>
#include <memory>
#include <vector>
#include "types.h"
#include "dlmem_types.h"
#include "dsm_release_ref.h"

namespace vortex {

// VX_dlmem_ingress: serves remote requests on the core's local memory. A
// request is accepted only into a free slot, which holds its response space
// until the response enters the response network, so the local memory never
// waits on the network. A store that has committed is only counted, per sender
// and release phase (VX_dlmem_acks); the counts return now and then.
//
// This object must tick before the source of NetReqIn, a single register that is
// refilled in the cycle it empties, and before the sink of NetRspOut.
class DlmemIngress : public SimObject<DlmemIngress> {
public:
  using Ptr = std::shared_ptr<DlmemIngress>;

  struct Config {
    uint32_t num_slots;
    uint32_t num_sms;     // that may send requests here
    uint64_t lmem_base;   // MemReq.addr of local-memory byte 0
  };

  SimChannel<DlmemReqPkt> NetReqIn;
  SimChannel<MemReq>      LmemReqOut;   // the OUT_BUF=3 request buffer
  SimChannel<MemRsp>      LmemRspIn;    // never refused
  SimChannel<DlmemRspPkt> NetRspOut;
#ifdef VX_CFG_EXT_DXA_ENABLE
  // A line of a peer's bulk copy or a word of an st.async, as the blocks of one row write; the next line
  // waits until the local memory has taken this one. Its complete_tx follows
  // on LmemReqOut. Must tick before the local memory.
  static constexpr uint32_t DMA_BLOCKS = packet_ref::LINE_SIZE / VX_CFG_MEM_BLOCK_SIZE;
  std::vector<SimChannel<MemReq>> LmemDmaOut;
  // The core's CTA slot admissions and frees, for the occupancy check of the engines' packets.
  SimChannel<CtaSlotEvt> SlotIn;
#endif

  DlmemIngress(const SimContext& ctx, const char* name, const Config& config);

  bool empty() const;

  uint32_t busy_slots() const;

protected:
  void on_reset();
  void on_tick();

private:
  struct Slot {
    bool busy = false;
    bool done = false;     // the local memory has performed it
    uint64_t line = 0;
    uint32_t src = 0;
    uint32_t tag = 0;
    bool ack = false;      // a store: counted once it has committed
    std::shared_ptr<mem_block_t> data;
    uint64_t uuid = 0;
    // Its mbarrier alone tells of the access: complete_tx of `bytes` at
    // mbar_addr follows the commit.
    bool     mbar = false;
    uint64_t mbar_addr = 0;
    uint32_t bytes = 0;
    bool     cx_sent = false;
  };

  Config config_;
  std::vector<Slot> slots_;
  std::deque<uint32_t> done_;   // completion FIFO of slot indices
  dsm_ref::AcksRef acks_;
#ifdef VX_CFG_EXT_DXA_ENABLE
  // Takes the packet at the head if it can; false leaves it there.
  bool accept_line(const DlmemReqPkt& pkt);
  void check_slot(const DlmemReqPkt& pkt) const;

  bool dma_empty() const;
  void complete_lines();

  std::vector<bool> slot_valid_;

  // Bytes to complete on one mbarrier.
  struct Complete {
    uint64_t addr  = 0;
    uint32_t bytes = 0;    // 0: none
    uint64_t uuid  = 0;
  };
  Complete line_cx_;       // of the line on its way into the array
  Complete done_cx_;       // of the lines before it, waiting for LmemReqOut
#endif
  bool cx_valid() const;
  MemReq complete_tx(uint64_t addr, uint32_t bytes, uint32_t tag, uint64_t uuid) const;

  friend class SimObject<DlmemIngress>;
};

} // namespace vortex
