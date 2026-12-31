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

// The switches of one memory partition as the GPU has them, for synthesis.
module VX_noc_mp_top import VX_gpu_pkg::*, VX_noc_pkg::*, VX_noc_lane_pkg::*; (
    input  wire clk,
    input  wire reset,
    input  wire [MP_LANES-1:0] lane_req_valid,
    input  wire [MP_LANES-1:0] lane_req_head,
    input  wire [MP_LANES-1:0] lane_req_tail,
    input  wire [MP_LANES-1:0][REQ_BEATW-1:0] lane_req_data,
    output wire [MP_LANES-1:0][REQ_CREDITW-1:0] lane_req_credit,
    output wire [MP_LANES-1:0] lane_rsp_valid,
    output wire [MP_LANES-1:0] lane_rsp_head,
    output wire [MP_LANES-1:0] lane_rsp_tail,
    output wire [MP_LANES-1:0][RSP_BEATW-1:0] lane_rsp_data,
    input  wire [MP_LANES-1:0] lane_rsp_credit,
    output wire [SLICES_PER_MP-1:0] slice_req_valid,
    output wire [SLICES_PER_MP-1:0] slice_req_head,
    output wire [SLICES_PER_MP-1:0] slice_req_tail,
    output wire [SLICES_PER_MP-1:0][REQ_DATAW-1:0] slice_req_data,
    input  wire [SLICES_PER_MP-1:0] slice_req_ready,
    input  wire [SLICES_PER_MP-1:0] slice_rsp_valid,
    input  wire [SLICES_PER_MP-1:0] slice_rsp_head,
    input  wire [SLICES_PER_MP-1:0] slice_rsp_tail,
    input  wire [SLICES_PER_MP-1:0][RSP_DATAW-1:0] slice_rsp_data,
    output wire [SLICES_PER_MP-1:0] slice_rsp_ready,
    output wire busy
);
    VX_mp_noc #(
        .REQ_DATAW    (REQ_DATAW),
        .REQ_DST_LSB  (REQ_DST_LSB),
        .REQ_MAX_LEN  (NOC_REQ_MAX_LEN),
        .RSP_DATAW    (RSP_DATAW),
        .RSP_DST_LSB  (RSP_DST_LSB),
        .RSP_MAX_LEN  (RSP_MAX_LEN),
        .NUM_CPCS     (NUM_CPCS),
        .CPCS_PER_GPC (CPCS_PER_GPC),
        .TPCS_PER_CPC (TPCS_PER_CPC),
        .SMS_PER_TPC  (SMS_PER_TPC),
        .NUM_MPS      (NUM_MPS),
        .MP_SLICES    (SLICES_PER_MP),
        .LANES        (LANES),
        .CPC_SRAM     (`VX_CFG_NOC_CPC_QUEUE_SRAM),
        .MP_DEPTH     (`VX_CFG_NOC_MP_QUEUE),
        .MP_SRAM      (`VX_CFG_NOC_MP_QUEUE_SRAM),
        .RPL_DEPTH    (`VX_CFG_NOC_REPLY_QUEUE),
        .EGR_DEPTH    (`VX_CFG_NOC_EGRESS_QUEUE),
        .STAGES_END   (`VX_CFG_NOC_STAGES_SLICE),
        .STAGES_LANE  (`VX_CFG_NOC_STAGES_LANE),
        .SER          (`VX_CFG_NOC_LINK_SER),
        .CLK_DIV      (`VX_CFG_NOC_LINK_CLK_DIV),
        .CLK_MUL      (`VX_CFG_NOC_LINK_CLK_MUL)
    ) switches (
        .clk (clk),
        .reset (reset),
        .lane_req_valid (lane_req_valid),
        .lane_req_head (lane_req_head),
        .lane_req_tail (lane_req_tail),
        .lane_req_data (lane_req_data),
        .lane_req_credit (lane_req_credit),
        .lane_rsp_valid (lane_rsp_valid),
        .lane_rsp_head (lane_rsp_head),
        .lane_rsp_tail (lane_rsp_tail),
        .lane_rsp_data (lane_rsp_data),
        .lane_rsp_credit (lane_rsp_credit),
        .slice_req_valid (slice_req_valid),
        .slice_req_head (slice_req_head),
        .slice_req_tail (slice_req_tail),
        .slice_req_data (slice_req_data),
        .slice_req_ready (slice_req_ready),
        .slice_rsp_valid (slice_rsp_valid),
        .slice_rsp_head (slice_rsp_head),
        .slice_rsp_tail (slice_rsp_tail),
        .slice_rsp_data (slice_rsp_data),
        .slice_rsp_ready (slice_rsp_ready),
        `UNUSED_PIN (req_beat),
        `UNUSED_PIN (rsp_beat),
        .busy (busy)
    );

endmodule
