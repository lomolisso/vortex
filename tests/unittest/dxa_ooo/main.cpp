// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

#include "core.h"
#include "dxa_core.h"
#include "mem_block_pool.h"
#include "processor.h"
#include "simobject.h"
#include <VX_types.h>

using namespace vortex;

namespace {

[[noreturn]] void fail(const char *message) {
  std::cerr << "FAILED: " << message << std::endl;
  std::exit(1);
}

void tick(uint32_t cycles = 1) {
  for (uint32_t i = 0; i < cycles; ++i)
    SimPlatform::instance().tick();
}

// The engine asks for a whole line, a request per memory block, and writes a whole row
// of the shared memory at once, a write per memory block on a port of its own.
constexpr uint32_t BLOCK       = VX_CFG_MEM_BLOCK_SIZE;
constexpr uint32_t LINE        = VX_CFG_DCACHE_LINE_SIZE;
constexpr uint32_t LINE_BLOCKS = LINE / BLOCK;
static_assert(LINE == DxaCore::LMEM_ROW_SIZE, "a line fills one row");

// The writes waiting at the heads of the SM's shared-memory ports.
std::vector<MemReq> take_row(DxaCore *dxa) {
  std::vector<MemReq> row;
  for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
    auto &output = dxa->lmem_req_out.at(p);
    if (!output.empty()) {
      row.push_back(output.peek());
      output.pop();
    }
  }
  return row;
}

bool lmem_quiet(DxaCore *dxa) {
  for (uint32_t p = 0; p < DxaCore::LMEM_PORTS_PER_CORE; ++p) {
    if (!dxa->lmem_req_out.at(p).empty())
      return false;
  }
  return true;
}

std::vector<MemReq> wait_for_row(DxaCore *dxa, uint32_t limit = 100) {
  for (uint32_t i = 0; i < limit; ++i) {
    tick();
    auto row = take_row(dxa);
    if (!row.empty())
      return row;
  }
  fail("timed out waiting for LMEM write");
}

std::vector<MemReq> take_reads(DxaCore *dxa, uint32_t count) {
  std::vector<MemReq> reads;
  for (uint32_t i = 0; i < 100; ++i) {
    tick();
    auto &output = dxa->gmem_req_out.at(0);
    while (!output.empty()) {
      reads.push_back(output.peek());
      output.pop();
    }
  }
  if (reads.size() != count)
    fail("unexpected number of GMEM reads");
  return reads;
}

void send_block(DxaCore *dxa, const MemReq &request, uint8_t value) {
  auto data = make_mem_block();
  std::fill(data->begin(), data->end(), value);
  dxa->gmem_rsp_in.at(0).send(MemRsp(request.tag, 0, 1, data));
}

void send_line(DxaCore *dxa, const std::vector<MemReq> &reads, uint32_t line, uint8_t value) {
  for (uint32_t b = 0; b < LINE_BLOCKS; ++b)
    send_block(dxa, reads.at(line * LINE_BLOCKS + b), value);
}

// One whole row, in one cycle; a completion only on its last write.
void check_row(const std::vector<MemReq> &row, uint64_t expected_addr,
               uint8_t expected_data, bool expected_notify) {
  if (row.size() != LINE_BLOCKS)
    fail("a line's writes did not come in one cycle");
  for (uint32_t b = 0; b < LINE_BLOCKS; ++b) {
    const MemReq &write = row.at(b);
    if (write.addr != expected_addr + b * BLOCK)
      fail("response wrote an unexpected LMEM address");
    if (write.byteen != ~uint64_t(0) >> (64 - BLOCK) || !write.data)
      fail("response did not write the whole block");
    for (uint32_t k = 0; k < BLOCK; ++k) {
      if (write.data->at(k) != expected_data)
        fail("response wrote unexpected data");
    }
    if (write.flags.dxa_notify_done != (expected_notify && b + 1 == LINE_BLOCKS))
      fail("response carried an unexpected completion flag");
  }
}

// A barrier multicast replays each beat to the receivers of its warp mask in
// increasing bit order: bit j writes at the issuer's address + j * smem_stride
// and releases barrier + j, whatever bits are clear below it.
void check_sparse_mask(DxaCore *dxa, Core *core, uint32_t mask) {
  constexpr uint32_t slot = 1;
  constexpr uint32_t line_size = LINE;
  constexpr uint32_t stride = 4 * line_size;
  constexpr uint32_t gmem_base = 64 * line_size;
  constexpr uint32_t smem_base = 2 * line_size;
  constexpr uint32_t raw_bar = (3u << 8) | 0x10u;
  constexpr uint32_t dcr = VX_DCR_DXA_DESC_BASE + slot * VX_DCR_DXA_DESC_STRIDE;
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_LO_OFF, gmem_base);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_HI_OFF, 0);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_SIZE0_OFF, line_size);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_META_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_ESTRIDE0_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_TILESIZE01_OFF, line_size);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_SMEM_STRIDE_OFF, stride);

  DxaReq req{};
  req.core = core;
  req.uuid = 2;
  req.desc_slot = slot;
  req.bar_id = raw_bar;
  req.cta_mask = mask;
  req.smem_addr = smem_base;
  req.win_room = 1u << VX_CFG_LMEM_LOG_SIZE; // the block's bytes from smem_addr on, which the unit supplies
  dxa->dxa_req_in.at(0).send(req);

  const auto reads = take_reads(dxa, LINE_BLOCKS);
  if (reads.at(0).addr != gmem_base)
    fail("sparse mask: expected one GMEM read of the line");
  send_line(dxa, reads, 0, 0x5a);

  std::vector<uint32_t> bits;
  for (uint32_t j = 0; j < 32; ++j) {
    if ((mask >> j) & 1)
      bits.push_back(j);
  }
  for (uint32_t bit : bits) {
    const auto row = wait_for_row(dxa);
    check_row(row, smem_base + uint64_t(bit) * stride, 0x5a, true);
    if (row.back().flags.dxa_notify_bar_id != raw_bar + bit)
      fail("sparse mask: a receiver's release is not barrier + bit");
  }
  tick(8);
  if (!lmem_quiet(dxa))
    fail("sparse mask: a write past the last receiver");
}

} // namespace

int main() {
  Processor processor;
  auto *core = processor.get_first_core();
  auto dxa = DxaCore::Create("dxa_ooo_test", nullptr);

  SimPlatform::instance().reset();

  constexpr uint32_t slot = 0;
  constexpr uint32_t line_size = LINE;
  constexpr uint32_t transfer_size = 3 * line_size;
  constexpr uint32_t gmem_base = 16 * line_size;
  constexpr uint32_t smem_base = 8 * line_size;
  constexpr uint32_t dcr = VX_DCR_DXA_DESC_BASE + slot * VX_DCR_DXA_DESC_STRIDE;
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_LO_OFF, gmem_base);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_BASE_HI_OFF, 0);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_SIZE0_OFF, transfer_size);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_META_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_ESTRIDE0_OFF, 1);
  dxa->dcr_write(dcr + VX_DCR_DXA_DESC_TILESIZE01_OFF, transfer_size);

  DxaReq req{};
  req.core = core;
  req.uuid = 1;
  req.desc_slot = slot;
  req.cta_mask = 1;
  req.smem_addr = smem_base;
  req.win_room = 1u << VX_CFG_LMEM_LOG_SIZE; // the block's bytes from smem_addr on, which the unit supplies
  dxa->dxa_req_in.at(0).send(req);

  const auto reads = take_reads(dxa.get(), 3 * LINE_BLOCKS);
  for (uint32_t i = 0; i < reads.size(); ++i) {
    if (reads.at(i).addr != gmem_base + i * BLOCK)
      fail("unexpected GMEM request addresses");
  }

  // C is the last work item. Even if it returns first, its completion write
  // must remain deferred while A and B are outstanding.
  send_line(dxa.get(), reads, 2, 0xcc);
  tick(8);
  if (!lmem_quiet(dxa.get()))
    fail("last response drained before older outstanding requests");

  // B is written once all of it has arrived. It is not the last work item, so
  // it must bypass A.
  for (uint32_t b = 0; b < LINE_BLOCKS; ++b) {
    tick(8);
    if (!lmem_quiet(dxa.get()))
      fail("a line drained before all of it had arrived");
    send_block(dxa.get(), reads.at(LINE_BLOCKS + b), 0xbb);
  }
  check_row(wait_for_row(dxa.get()), smem_base + line_size, 0xbb, false);

  // Once A completes, the previously deferred C response must drain last.
  send_line(dxa.get(), reads, 0, 0xaa);
  check_row(wait_for_row(dxa.get()), smem_base, 0xaa, false);
  check_row(wait_for_row(dxa.get()), smem_base + 2 * line_size, 0xcc, true);

  tick(8);
  check_sparse_mask(dxa.get(), core, 0x5);
  check_sparse_mask(dxa.get(), core, 0xa);
  check_sparse_mask(dxa.get(), core, 0xf);

  std::cout << "PASSED" << std::endl;
  return 0;
}
