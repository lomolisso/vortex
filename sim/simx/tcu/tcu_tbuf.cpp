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

#include "tcu_tbuf.h"

using namespace vortex;

TcuTbuf::TcuTbuf(const SimContext& ctx, const char* name)
  : SimObject<TcuTbuf>(ctx, name)
  , row_req_out(this)
  // Replies are never refused: one per cycle, a buffer slot waits for each.
  , row_rsp_in(this, SmSram::SM_SRAM_BANK_STAGES + SmSram::SM_SRAM_RSP_STAGES + 1)
{}

TcuTbuf::~TcuTbuf() {}

void TcuTbuf::on_reset() {
  fetch_.reset();
  in_flight_.fill(0);
}

void TcuTbuf::on_tick() {
  TcuFetch::Warps coming;
  for (uint32_t w = 0; w < VX_CFG_NUM_WARPS; ++w)
    coming.set(w, in_flight_.at(w) != 0);
  fetch_.set_coming(coming);
  fetch_.tick(row_req_out, row_rsp_in, SimPlatform::instance().cycles());
}
