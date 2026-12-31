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

#include "types.h"
#include "tcu_fetch.h"

namespace vortex {

// The operand fetch of WGMMA as a simulation object: the fetch engine and its
// read port on the SM's array. It ticks before the TcuUnit that asks it.
class TcuTbuf : public SimObject<TcuTbuf> {
public:
  using Ptr = std::shared_ptr<TcuTbuf>;

  SimChannel<SmSramRowRd>  row_req_out;
  SimChannel<SmSramRowRsp> row_rsp_in;

  TcuTbuf(const SimContext& ctx, const char* name);
  virtual ~TcuTbuf();

  TcuFetch& fetch() { return fetch_; }

  // A tensor micro-op of warp wid leaves issue; its block takes it.
  void issued(uint32_t wid) { ++in_flight_.at(wid); }
  void taken(uint32_t wid)  { --in_flight_.at(wid); }

  // Rows read since the last reset.
  uint64_t reads() const { return fetch_.reads(); }

protected:
  void on_reset();
  void on_tick();

private:
  TcuFetch fetch_;
  std::array<uint32_t, VX_CFG_NUM_WARPS> in_flight_{};

  friend class SimObject<TcuTbuf>;
};

} // namespace vortex
