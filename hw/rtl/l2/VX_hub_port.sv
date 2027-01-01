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

// A slice's end of its lanes to the hub, in its memory partition.
module VX_hub_port import VX_l2_pkg::*, VX_hub_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input  wire         clk,
    input  wire         reset,

    input  wire         req_valid,
    input  wire         req_head,
    input  wire         req_tail,
    input  l2_mem_req_t req_data,
    output wire         req_ready,

    output wire         rsp_valid,
    output l2_mem_rsp_t rsp_data,
    input  wire         rsp_ready,

    output req_lane_t   lane_req,
    input  wire         lane_req_credit,
    input  rsp_lane_t   lane_rsp,
    output wire         lane_rsp_credit
);
    VX_link_tx #(
        .INSTANCE_ID (`SFORMATF(("%s-hub-req", INSTANCE_ID))),
        .DATAW       (REQ_DATAW),
        .SER         (`VX_CFG_NOC_HUB_SER),
        .CREDITS     (16'(REQ_CREDITS)),
        .MAX_LEN     (16'(BLOCKS))
    ) req_tx (
        .clk         (clk),
        .reset       (reset),
        .in_valid    (req_valid),
        .in_head     (req_head),
        .in_tail     (req_tail),
        .in_data     (req_data),
        .in_ready    (req_ready),
        `UNUSED_PIN  (empty),
        .link_valid  (lane_req.valid),
        `UNUSED_PIN  (link_class),
        .link_head   (lane_req.head),
        .link_tail   (lane_req.tail),
        .link_data   (lane_req.data),
        .link_credit (lane_req_credit)
    );

    VX_link_rx #(
        .INSTANCE_ID (`SFORMATF(("%s-hub-rsp", INSTANCE_ID))),
        .DATAW       (RSP_DATAW),
        .SER         (`VX_CFG_NOC_HUB_SER),
        .CREDITS     (16'(RSP_CREDITS))
    ) rsp_rx (
        .clk         (clk),
        .reset       (reset),
        .link_valid  (lane_rsp.valid),
        .link_class  ('0),
        .link_head   (lane_rsp.valid),
        .link_tail   (lane_rsp.valid),
        .link_data   (lane_rsp.data),
        .link_credit (lane_rsp_credit),
        .out_valid   (rsp_valid),
        `UNUSED_PIN  (out_head),
        `UNUSED_PIN  (out_tail),
        .out_data    (rsp_data),
        .out_ready   (rsp_ready)
    );

endmodule
