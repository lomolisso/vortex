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

// The wires between the memory partitions and the hub.
module VX_hub_lanes import VX_hub_pkg::*; #(
    parameter NUM_LANES = `VX_CFG_NUM_SLICES
) (
    input  wire                       clk,
    input  wire                       reset,

    input  req_lane_t [NUM_LANES-1:0] near_req,
    output wire [NUM_LANES-1:0]       near_req_credit,
    output rsp_lane_t [NUM_LANES-1:0] near_rsp,
    input  wire [NUM_LANES-1:0]       near_rsp_credit,

    output req_lane_t [NUM_LANES-1:0] far_req,
    input  wire [NUM_LANES-1:0]       far_req_credit,
    input  rsp_lane_t [NUM_LANES-1:0] far_rsp,
    output wire [NUM_LANES-1:0]       far_rsp_credit
);
    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_lanes
        VX_link_wires #(
            .DATAW  (2 + REQ_BEATW),
            .STAGES (`VX_CFG_NOC_HUB_STAGES)
        ) req_wires (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (near_req[i].valid),
            .in_data    ({near_req[i].head, near_req[i].tail, near_req[i].data}),
            .out_valid  (far_req[i].valid),
            .out_data   ({far_req[i].head, far_req[i].tail, far_req[i].data}),
            .in_credit  (far_req_credit[i]),
            .out_credit (near_req_credit[i])
        );
        VX_link_wires #(
            .DATAW  (RSP_BEATW),
            .STAGES (`VX_CFG_NOC_HUB_STAGES)
        ) rsp_wires (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (far_rsp[i].valid),
            .in_data    (far_rsp[i].data),
            .out_valid  (near_rsp[i].valid),
            .out_data   (near_rsp[i].data),
            .in_credit  (near_rsp_credit[i]),
            .out_credit (far_rsp_credit[i])
        );
    end

endmodule
