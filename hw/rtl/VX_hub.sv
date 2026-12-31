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

// The way of the L2 slices to system memory and I/O, one per chip: one lane per
// slice and direction. Nothing uses the lanes yet; I/O goes with the memory
// traffic, and a request here is an error.
module VX_hub #(
    parameter NUM_LANES = `VX_CFG_NUM_SLICES,
    parameter REQ_DATAW = 1,
    parameter RSP_DATAW = 1
) (
    input  wire                 clk,
    input  wire                 reset,

    input  wire [NUM_LANES-1:0] req_valid,
    input  wire [NUM_LANES-1:0] req_head,
    input  wire [NUM_LANES-1:0] req_tail,
    input  wire [NUM_LANES-1:0][REQ_DATAW-1:0] req_data,
    output wire [NUM_LANES-1:0] req_ready,

    output wire [NUM_LANES-1:0] rsp_valid,
    output wire [NUM_LANES-1:0][RSP_DATAW-1:0] rsp_data,
    input  wire [NUM_LANES-1:0] rsp_ready
);
    `HIER_ROW (("HIER VX_hub 0 in Vortex 0: %0d lanes", NUM_LANES))

    assign req_ready = '0;
    assign rsp_valid = '0;
    assign rsp_data  = '0;
    `UNUSED_VAR (req_head)
    `UNUSED_VAR (req_tail)
    `UNUSED_VAR (req_data)
    `UNUSED_VAR (rsp_ready)

    `UNUSED_VAR ({clk, reset, req_valid})
    `RUNTIME_ASSERT(~(| req_valid), ("%t: *** hub: a request, and no path to take it", $time))

endmodule
