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
    noc_req_flit_t [MP_LANES-1:0]      arr_req;
    noc_rsp_flit_t [SLICES_PER_MP-1:0] left_rsp;
    wire [MP_LANES-1:0][1:0]           need;
    wire [SLICES_PER_MP-1:0][`LOG2UP(NOC_PART_SMS)-1:0] left_sm;
    wire [SLICES_PER_MP-1:0]           left_push;
    for (genvar l = 0; l < MP_LANES; ++l) begin : g_need
        assign need[l] = noc_need(arr_req[l].hdr.op, arr_req[l].hdr.ackw);
        `UNUSED_VAR (arr_req[l])
    end
    for (genvar i = 0; i < SLICES_PER_MP; ++i) begin : g_left
        assign left_sm[i]   = `LOG2UP(NOC_PART_SMS)'(noc_issuer(left_rsp[i].hdr));
        assign left_push[i] = (left_rsp[i].hdr.op == NOC_PUSH);
        `UNUSED_VAR (left_rsp[i])
    end

    noc_rsp_flit_t [SLICES_PER_MP-1:0] arr_rsp;
    wire [SLICES_PER_MP-1:0][NOC_GROUP_SIZE-1:0] arr_rsp_set;
    for (genvar i = 0; i < SLICES_PER_MP; ++i) begin : g_set
        assign arr_rsp_set[i] = noc_push_set(arr_rsp[i].hdr);
        `UNUSED_VAR (arr_rsp[i])
    end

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
        .RPL_SRAM     (`VX_CFG_NOC_REPLY_QUEUE_SRAM),
        .RPL_PLACES   (`VX_CFG_NOC_REPLY_PLACES),
        .MULTICAST    (`VX_CFG_NOC_MULTICAST),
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
        `UNUSED_PIN (arr_req_valid),
        .arr_req_data (arr_req),
        .arr_req_need (need),
        `UNUSED_PIN (left_rsp_valid),
        .left_rsp_data (left_rsp),
        .left_rsp_sm (left_sm),
        .left_rsp_push (left_push),
        `UNUSED_PIN (arr_rsp_valid),
        .arr_rsp_data (arr_rsp),
        .arr_rsp_set (arr_rsp_set),
        `UNUSED_PIN (req_beat),
        `UNUSED_PIN (rsp_beat),
        .busy (busy)
    );

endmodule
