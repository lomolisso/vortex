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

// The switches of one CPC as the GPU has them, for synthesis.
module VX_noc_cpc_top import VX_gpu_pkg::*, VX_noc_pkg::*, VX_noc_lane_pkg::*; (
    input  wire clk,
    input  wire reset,
    input  wire [TPCS_PER_CPC * SMS_PER_TPC-1:0] sm_req_valid,
    input  wire [TPCS_PER_CPC * SMS_PER_TPC-1:0] sm_req_head,
    input  wire [TPCS_PER_CPC * SMS_PER_TPC-1:0] sm_req_tail,
    input  wire [TPCS_PER_CPC * SMS_PER_TPC-1:0][REQ_DATAW-1:0] sm_req_data,
    output wire [TPCS_PER_CPC * SMS_PER_TPC-1:0] sm_req_ready,
    output wire [TPCS_PER_CPC * SMS_PER_TPC-1:0] sm_rsp_valid,
    output wire [TPCS_PER_CPC * SMS_PER_TPC-1:0] sm_rsp_head,
    output wire [TPCS_PER_CPC * SMS_PER_TPC-1:0] sm_rsp_tail,
    output wire [TPCS_PER_CPC * SMS_PER_TPC-1:0][RSP_DATAW-1:0] sm_rsp_data,
    input  wire [TPCS_PER_CPC * SMS_PER_TPC-1:0] sm_rsp_ready,
    output wire [CPC_LANES-1:0] lane_req_valid,
    output wire [CPC_LANES-1:0] lane_req_head,
    output wire [CPC_LANES-1:0] lane_req_tail,
    output wire [CPC_LANES-1:0][REQ_BEATW-1:0] lane_req_data,
    input  wire [CPC_LANES-1:0][REQ_CREDITW-1:0] lane_req_credit,
    input  wire [CPC_LANES-1:0] lane_rsp_valid,
    input  wire [CPC_LANES-1:0] lane_rsp_head,
    input  wire [CPC_LANES-1:0] lane_rsp_tail,
    input  wire [CPC_LANES-1:0][RSP_BEATW-1:0] lane_rsp_data,
    output wire [CPC_LANES-1:0] lane_rsp_credit,
    output wire busy
);
    noc_rsp_flit_t [CPC_LANES-1:0] arr_rsp;
    wire [CPC_LANES-1:0][NOC_GROUP_SIZE-1:0] arr_rsp_set;
    for (genvar l = 0; l < CPC_LANES; ++l) begin : g_set
        assign arr_rsp_set[l] = noc_push_set(arr_rsp[l].hdr);
        `UNUSED_VAR (arr_rsp[l])
    end

    VX_cpc_noc #(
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
        .CPC_DEPTH    (`VX_CFG_NOC_CPC_QUEUE),
        .CPC_SRAM     (`VX_CFG_NOC_CPC_QUEUE_SRAM),
        .MP_DEPTH     (`VX_CFG_NOC_MP_QUEUE),
        .RPL_SRAM     (`VX_CFG_NOC_REPLY_QUEUE_SRAM),
        .SLICE_QUEUES (`VX_CFG_NOC_SLICE_QUEUES),
        .EGR_DEPTH    (`VX_CFG_NOC_EGRESS_QUEUE),
        .EGR_BLOCKS   (`VX_CFG_NOC_EGRESS_BLOCKS),
        .MULTICAST    (`VX_CFG_NOC_MULTICAST),
        .STAGES_END   (`VX_CFG_NOC_STAGES_SM),
        .STAGES_LANE  (`VX_CFG_NOC_STAGES_LANE),
        .SER          (`VX_CFG_NOC_LINK_SER),
        .CLK_DIV      (`VX_CFG_NOC_LINK_CLK_DIV),
        .CLK_MUL      (`VX_CFG_NOC_LINK_CLK_MUL)
    ) switches (
        .clk (clk),
        .reset (reset),
        .sm_req_valid (sm_req_valid),
        .sm_req_head (sm_req_head),
        .sm_req_tail (sm_req_tail),
        .sm_req_data (sm_req_data),
        .sm_req_ready (sm_req_ready),
        .sm_rsp_valid (sm_rsp_valid),
        .sm_rsp_head (sm_rsp_head),
        .sm_rsp_tail (sm_rsp_tail),
        .sm_rsp_data (sm_rsp_data),
        .sm_rsp_ready (sm_rsp_ready),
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
        `UNUSED_PIN (arr_rsp_valid),
        .arr_rsp_data (arr_rsp),
        .arr_rsp_set (arr_rsp_set),
        `UNUSED_PIN (req_beat),
        `UNUSED_PIN (rsp_beat),
        .busy (busy)
    );

endmodule
