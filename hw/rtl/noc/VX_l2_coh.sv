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

`include "VX_define.vh"

// Coherence policy of a home slice. With one copy of each line ("home only")
// there is nothing to invalidate. A policy that sends NOC_COPY_INV must
//   - send it in the reply class, behind earlier fills to the same slice;
//   - get NOC_COPY_ACK back in a class of its own, which waits for nothing;
//   - reserve the entry for that acknowledgement before it sends;
//   - hold fence_ready until every invalidate caused by earlier writes at this
//     home is acknowledged.
module VX_l2_coh import VX_noc_pkg::*; (
    input  wire                      clk,
    input  wire                      reset,

    // a write or atomic that takes effect at this home
    input  wire                      write_valid,
    input  wire [NOC_ADDR_WIDTH-1:0] write_addr,
    input  noc_node_t                write_rqst,
    output wire                      write_ready,

    // copies to be dropped
    output wire                      inv_valid,
    output wire [NOC_ADDR_WIDTH-1:0] inv_addr,
    output noc_node_t                inv_dst,
    input  wire                      inv_ready,

    input  wire                      ack_valid,
    input  wire [NOC_TAG_WIDTH-1:0]  ack_tag,

    // a fence or invalidate may be acknowledged
    output wire                      fence_ready
);
    `UNUSED_VAR ({clk, reset, write_valid, write_addr, write_rqst, inv_ready, ack_tag})
    `RUNTIME_ASSERT(!ack_valid, ("a copy was dropped that nobody asked for"))

    assign write_ready = 1'b1;
    assign inv_valid   = 1'b0;
    assign inv_addr    = '0;
    assign inv_dst     = '0;
    assign fence_ready = 1'b1;

endmodule
