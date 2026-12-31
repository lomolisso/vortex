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

// The switches of a partition's CPCs and memory partitions and the lanes between
// them. SM ports are numbered CPC by CPC; the C++ side knows which SM of the
// partition sits where. A flit is 128 bits that it chooses and checks whole, the
// destination from bit 8 on.
module VX_noc_xbar_chk_top #(
    localparam C  = `CK_GPCS * `CK_CPCS,
    localparam S  = `CK_TPCS * `CK_SMS,
    localparam M  = `CK_MPS,
    localparam E  = `CK_SLICES,
    localparam K  = `CK_LANES,
    localparam NS = C * S,
    localparam NL = M * E
) (
    input  wire                 clk,
    input  wire                 reset,
    input  wire [NS-1:0]        qi_valid,
    input  wire [NS-1:0]        qi_head,
    input  wire [NS-1:0]        qi_tail,
    input  wire [NS-1:0][127:0] qi_data,
    output wire [NS-1:0]        qi_ready,
    output wire [NL-1:0]        qo_valid,
    output wire [NL-1:0]        qo_head,
    output wire [NL-1:0]        qo_tail,
    output wire [NL-1:0][127:0] qo_data,
    input  wire [NL-1:0]        qo_ready,
    input  wire [NL-1:0]        pi_valid,
    input  wire [NL-1:0]        pi_head,
    input  wire [NL-1:0]        pi_tail,
    input  wire [NL-1:0][127:0] pi_data,
    output wire [NL-1:0]        pi_ready,
    output wire [NS-1:0]        po_valid,
    output wire [NS-1:0]        po_head,
    output wire [NS-1:0]        po_tail,
    output wire [NS-1:0][127:0] po_data,
    input  wire [NS-1:0]        po_ready,
    // Each request lane at its CPC: 31 a beat, 30 a credit back, 29 last flit, 15:8
    // slice, 7:0 SM. Whole flits only on lanes of one flit per cycle.
    output wire [C*M*K-1:0][31:0] lane_seen,
    output wire                 busy
);
    localparam W = `CDIV(128, `CK_SER) * `CK_MUL;
    localparam CW = 1 + `LOG2UP(E);     // a request credit: bit 0, above it the slice

    wire [C-1:0][M*K-1:0] cq_valid, cq_head, cq_tail;
    wire [C-1:0][M*K-1:0][CW-1:0] cq_credit;
    wire [C-1:0][M*K-1:0][W-1:0] cq_data;
    wire [C-1:0][M*K-1:0] cp_valid, cp_head, cp_tail, cp_credit;
    wire [C-1:0][M*K-1:0][W-1:0] cp_data;
    wire [M-1:0][C*K-1:0] mq_valid, mq_head, mq_tail;
    wire [M-1:0][C*K-1:0][CW-1:0] mq_credit;
    wire [M-1:0][C*K-1:0][W-1:0] mq_data;
    wire [M-1:0][C*K-1:0] mp_valid, mp_head, mp_tail, mp_credit;
    wire [M-1:0][C*K-1:0][W-1:0] mp_data;
    for (genvar c = 0; c < C; ++c) begin : g_seen
        for (genvar l = 0; l < M * K; ++l) begin : g_lane
            assign lane_seen[c * M * K + l] = {cq_valid[c][l], cq_credit[c][l][0], cq_tail[c][l], 13'd0, cq_data[c][l][15:0]};
        end
    end
    wire [C-1:0] cpc_busy;
    wire [M-1:0] mp_busy;
    assign busy = (| cpc_busy) || (| mp_busy);

    for (genvar c = 0; c < C; ++c) begin : g_cpc
        VX_cpc_noc #(
            .INSTANCE_ID  ("chk_cpc"),
            .REQ_DATAW    (128),
            .REQ_DST_LSB  (8),
            .REQ_MAX_LEN  (5),
            .RSP_DATAW    (128),
            .RSP_DST_LSB  (8),
            .RSP_MAX_LEN  (1),
            .NUM_CPCS     (C),
            .CPCS_PER_GPC (`CK_CPCS),
            .TPCS_PER_CPC (`CK_TPCS),
            .SMS_PER_TPC  (`CK_SMS),
            .NUM_MPS      (M),
            .MP_SLICES    (E),
            .LANES        (K),
            .CPC_SRAM     (`CK_CPC_SRAM),
            .MP_DEPTH     (`CK_MP_DEPTH),
            .EGR_DEPTH    (`CK_EGR_DEPTH),
            .STAGES_LANE  (`CK_ST),
            .SER          (`CK_SER),
            .CLK_DIV      (`CK_DIV),
            .CLK_MUL      (`CK_MUL),
            .CPC_DEPTH    (`CK_CPC_DEPTH),
            .SLICE_QUEUES (`CK_SQ),
            .EGR_BLOCKS   (`CK_BLOCKS),
            .STAGES_END   (`CK_ST_SM)
        ) cpc (
            .clk              (clk),
            .reset            (reset),
            .sm_req_valid     (qi_valid[c*S +: S]),
            .sm_req_head      (qi_head[c*S +: S]),
            .sm_req_tail      (qi_tail[c*S +: S]),
            .sm_req_data      (qi_data[c*S +: S]),
            .sm_req_ready     (qi_ready[c*S +: S]),
            .sm_rsp_valid     (po_valid[c*S +: S]),
            .sm_rsp_head      (po_head[c*S +: S]),
            .sm_rsp_tail      (po_tail[c*S +: S]),
            .sm_rsp_data      (po_data[c*S +: S]),
            .sm_rsp_ready     (po_ready[c*S +: S]),
            .lane_req_valid   (cq_valid[c]),
            .lane_req_head    (cq_head[c]),
            .lane_req_tail    (cq_tail[c]),
            .lane_req_data    (cq_data[c]),
            .lane_req_credit  (cq_credit[c]),
            .lane_rsp_valid   (cp_valid[c]),
            .lane_rsp_head    (cp_head[c]),
            .lane_rsp_tail    (cp_tail[c]),
            .lane_rsp_data    (cp_data[c]),
            .lane_rsp_credit  (cp_credit[c]),
            `UNUSED_PIN (arr_rsp_valid),
            `UNUSED_PIN (arr_rsp_data),
            .arr_rsp_set      ('0),
            .busy             (cpc_busy[c]),
            `UNUSED_PIN (req_beat),
            `UNUSED_PIN (rsp_beat)
        );
    end

    for (genvar m = 0; m < M; ++m) begin : g_mp
        VX_mp_noc #(
            .INSTANCE_ID  ("chk_mp"),
            .REQ_DATAW    (128),
            .REQ_DST_LSB  (8),
            .REQ_MAX_LEN  (5),
            .RSP_DATAW    (128),
            .RSP_DST_LSB  (8),
            .RSP_MAX_LEN  (1),
            .NUM_CPCS     (C),
            .CPCS_PER_GPC (`CK_CPCS),
            .TPCS_PER_CPC (`CK_TPCS),
            .SMS_PER_TPC  (`CK_SMS),
            .NUM_MPS      (M),
            .MP_SLICES    (E),
            .LANES        (K),
            .CPC_SRAM     (`CK_CPC_SRAM),
            .MP_DEPTH     (`CK_MP_DEPTH),
            .EGR_DEPTH    (`CK_EGR_DEPTH),
            .STAGES_LANE  (`CK_ST),
            .SER          (`CK_SER),
            .CLK_DIV      (`CK_DIV),
            .CLK_MUL      (`CK_MUL),
            .MP_SRAM      (`CK_MP_SRAM),
            .RPL_DEPTH    (`CK_RPL_DEPTH),
            .STAGES_END   (`CK_ST_SL)
        ) mp (
            .clk              (clk),
            .reset            (reset),
            .lane_req_valid   (mq_valid[m]),
            .lane_req_head    (mq_head[m]),
            .lane_req_tail    (mq_tail[m]),
            .lane_req_data    (mq_data[m]),
            .lane_req_credit  (mq_credit[m]),
            .lane_rsp_valid   (mp_valid[m]),
            .lane_rsp_head    (mp_head[m]),
            .lane_rsp_tail    (mp_tail[m]),
            .lane_rsp_data    (mp_data[m]),
            .lane_rsp_credit  (mp_credit[m]),
            .slice_req_valid  (qo_valid[m*E +: E]),
            .slice_req_head   (qo_head[m*E +: E]),
            .slice_req_tail   (qo_tail[m*E +: E]),
            .slice_req_data   (qo_data[m*E +: E]),
            .slice_req_ready  (qo_ready[m*E +: E]),
            .slice_rsp_valid  (pi_valid[m*E +: E]),
            .slice_rsp_head   (pi_head[m*E +: E]),
            .slice_rsp_tail   (pi_tail[m*E +: E]),
            .slice_rsp_data   (pi_data[m*E +: E]),
            .slice_rsp_ready  (pi_ready[m*E +: E]),
            `UNUSED_PIN (arr_req_valid),
            `UNUSED_PIN (arr_req_data),
            .arr_req_need     ('0),
            `UNUSED_PIN (left_rsp_valid),
            `UNUSED_PIN (left_rsp_data),
            .left_rsp_sm      ('0),
            .left_rsp_push    ('0),
            `UNUSED_PIN (arr_rsp_valid),
            `UNUSED_PIN (arr_rsp_data),
            .arr_rsp_set      ('0),
            .busy             (mp_busy[m]),
            `UNUSED_PIN (req_beat),
            `UNUSED_PIN (rsp_beat)
        );
    end

    VX_noc_lanes #(
        .NUM_CPCS  (C),
        .NUM_MPS   (M),
        .LANES     (K),
        .STAGES    (`CK_ST),
        .REQ_BEATW (W),
        .RSP_BEATW (W),
        .REQ_CREDITW (CW),
        .CLK_DIV   (`CK_DIV),
        .CLK_MUL   (`CK_MUL)
    ) lanes (
        .clk              (clk),
        .reset            (reset),
        .cpc_req_valid    (cq_valid),
        .cpc_req_head     (cq_head),
        .cpc_req_tail     (cq_tail),
        .cpc_req_data     (cq_data),
        .cpc_req_credit   (cq_credit),
        .mp_req_valid     (mq_valid),
        .mp_req_head      (mq_head),
        .mp_req_tail      (mq_tail),
        .mp_req_data      (mq_data),
        .mp_req_credit    (mq_credit),
        .cpc_rsp_valid    (cp_valid),
        .cpc_rsp_head     (cp_head),
        .cpc_rsp_tail     (cp_tail),
        .cpc_rsp_data     (cp_data),
        .cpc_rsp_credit   (cp_credit),
        .mp_rsp_valid     (mp_valid),
        .mp_rsp_head      (mp_head),
        .mp_rsp_tail      (mp_tail),
        .mp_rsp_data      (mp_data),
        .mp_rsp_credit    (mp_credit),
        `UNUSED_PIN (req_beat),
        `UNUSED_PIN (rsp_beat)
    );

endmodule
