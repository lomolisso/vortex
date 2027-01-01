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

// The network between the SMs of a GPC, each level's slot in its place, with the
// SMs' ends of the links around it. SMs are numbered {CPC, TPC, SM in TPC}. A
// flit's header and data are a pattern of a 32-bit seed, but for what the network
// reads; out_ok says that all of it arrived.
module VX_sm2sm_top import VX_gpu_pkg::*, VX_noc_pkg::*, VX_sm2sm_pkg::*; #(
    localparam N = SMS_PER_GPC,
    localparam C = SM2SM_CLASSES
) (
    input  wire                     clk,
    input  wire                     reset,

    output wire [31:0]              num_sms,
    output wire [31:0]              smline_width,
    output wire [31:0]              tag_width,

    // A byte per SM, a bit per class.
    input  wire [N-1:0][7:0]        in_valid,
    input  wire [N-1:0][7:0]        in_head,
    input  wire [N-1:0][7:0]        in_tail,
    output wire [N-1:0][7:0]        in_ready,
    input  wire [N-1:0][C-1:0][31:0] in_seed,
    input  wire [N-1:0][C-1:0][31:0] in_sm,     // global index of the target
    input  wire [N-1:0][C-1:0][31:0] in_line,   // a reply's tag

    output wire [N-1:0][7:0]        out_valid,
    output wire [N-1:0][7:0]        out_head,
    output wire [N-1:0][7:0]        out_tail,
    output wire [N-1:0][7:0]        out_ok,
    output wire [N-1:0][C-1:0][31:0] out_seed,
    input  wire [N-1:0][7:0]        out_ready
);
    assign num_sms      = N;
    assign smline_width = NOC_SMLINE_WIDTH;
    assign tag_width    = NOC_TAG_WIDTH;

    function automatic sm2sm_body_t body(input integer cls, input logic [31:0] seed,
                                               input logic [NOC_INDEX_WIDTH-1:0] sm, input logic [SM2SM_KEY_WIDTH-1:0] line);
        logic [SM2SM_BODY_WIDTH-1:0] bits;
        noc_sm_req_hdr_t q;
        noc_sm_rsp_hdr_t r;
        for (integer b = 0; b < SM2SM_BODY_WIDTH; ++b) begin
            bits[b] = seed[b % 32] ^ (^((b / 32) & (32'h9e3779b9 >> (b % 32))));
        end
        body = bits;
        q = body.hdr[SM2SM_HDR_WIDTH-1 -: SM2SM_REQ_HDR_WIDTH];
        r = body.hdr[SM2SM_HDR_WIDTH-1 -: SM2SM_RSP_HDR_WIDTH];
        q.dst.index = sm;
        r.dst.index = sm;
        q.smline    = NOC_SMLINE_WIDTH'(line);
        r.tag       = NOC_TAG_WIDTH'(line);
        body.hdr = (cls == 0) ? (SM2SM_HDR_WIDTH'(q) << (SM2SM_HDR_WIDTH - SM2SM_REQ_HDR_WIDTH))
                              : (SM2SM_HDR_WIDTH'(r) << (SM2SM_HDR_WIDTH - SM2SM_RSP_HDR_WIDTH));
    endfunction

    sm2sm_flit_t [N-1:0]                 sm_up_flit, sm_dn_flit;
    sm2sm_credit_t [N-1:0]               sm_up_credit, sm_dn_credit;
    sm2sm_tpc_flit_t [CPCS_PER_GPC-1:0][SM2SM_CPC_LINKS-1:0]       tpc_up_flit, tpc_dn_flit;
    sm2sm_credit_t [CPCS_PER_GPC-1:0][SM2SM_CPC_LINKS-1:0]     tpc_up_credit, tpc_dn_credit;
    sm2sm_cpc_flit_t [CPCS_PER_GPC-1:0][SM2SM_LINKS_PER_CPC-1:0]   cpc_up_flit, cpc_dn_flit;
    sm2sm_credit_t [CPCS_PER_GPC-1:0][SM2SM_LINKS_PER_CPC-1:0] cpc_up_credit, cpc_dn_credit;

    for (genvar i = 0; i < N; ++i) begin : g_sm
        localparam SM = ((i / SMS_PER_TPC) % TPCS_PER_CPC * CPCS_PER_GPC + i / (SMS_PER_TPC * TPCS_PER_CPC)) * SMS_PER_TPC
                      + i % SMS_PER_TPC;
        `STATIC_ASSERT(32'(sm2sm_port(SM)) == i, ("port of SM %0d", SM))

        sm2sm_body_t [C-1:0] tx_body, rx_body;
        for (genvar c = 0; c < C; ++c) begin : g_class
            localparam KEYW = (c == 0) ? NOC_SMLINE_WIDTH : NOC_TAG_WIDTH;
            wire [SM2SM_KEY_WIDTH-1:0] line = SM2SM_KEY_WIDTH'(KEYW'(sm2sm_key(NOC_CLASS_WIDTH'(c), rx_body[c].hdr)));
            assign tx_body[c]     = body(c, in_seed[i][c], NOC_INDEX_WIDTH'(in_sm[i][c]), SM2SM_KEY_WIDTH'(in_line[i][c]));
            `UNUSED_VAR ({in_sm[i][c], in_line[i][c]})
            assign out_seed[i][c] = rx_body[c].data[31:0];
            assign out_ok[i][c]   = (rx_body[c] == body(c, rx_body[c].data[31:0], NOC_INDEX_WIDTH'(SM), line));
        end
        assign in_ready[i][7:C]  = '0;
        assign out_valid[i][7:C] = '0;
        assign out_head[i][7:C]  = '0;
        assign out_tail[i][7:C]  = '0;
        assign out_ok[i][7:C]    = '0;
        `UNUSED_VAR ({in_valid[i][7:C], in_head[i][7:C], in_tail[i][7:C], out_ready[i][7:C]})

        VX_link_tx #(
            .INSTANCE_ID ($sformatf("sm%0d-tx", SM)),
            .DATAW       (SM2SM_BODY_WIDTH),
            .CLASSES     (C),
            .CREDITS     ({C{16'(SM2SM_DEPTH)}}),
            .MAX_LEN     ({16'(SM2SM_RSP_MAX_LEN), 16'(SM2SM_REQ_MAX_LEN)}),
            .CLASS_WIDTH (NOC_CLASS_WIDTH)
        ) tx (
            .clk         (clk),
            .reset       (reset),
            .in_valid    (in_valid[i][C-1:0]),
            .in_head     (in_head[i][C-1:0]),
            .in_tail     (in_tail[i][C-1:0]),
            .in_data     (tx_body),
            .in_ready    (in_ready[i][C-1:0]),
            `UNUSED_PIN  (empty),
            .link_valid  (sm_up_flit[i].valid),
            .link_class  (sm_up_flit[i].cls),
            .link_head   (sm_up_flit[i].head),
            .link_tail   (sm_up_flit[i].tail),
            .link_data   (sm_up_flit[i].body),
            .link_credit (sm_up_credit[i])
        );

        VX_link_rx #(
            .INSTANCE_ID ($sformatf("sm%0d-rx", SM)),
            .DATAW       (SM2SM_BODY_WIDTH),
            .CLASSES     (C),
            .CREDITS     ({C{16'(SM2SM_DEPTH)}}),
            .CLASS_WIDTH (NOC_CLASS_WIDTH)
        ) rx (
            .clk         (clk),
            .reset       (reset),
            .link_valid  (sm_dn_flit[i].valid),
            .link_class  (sm_dn_flit[i].cls),
            .link_head   (sm_dn_flit[i].head),
            .link_tail   (sm_dn_flit[i].tail),
            .link_data   (sm_dn_flit[i].body),
            .link_credit (sm_dn_credit[i]),
            .out_valid   (out_valid[i][C-1:0]),
            .out_head    (out_head[i][C-1:0]),
            .out_tail    (out_tail[i][C-1:0]),
            .out_data    (rx_body),
            .out_ready   (out_ready[i][C-1:0])
        );
    end

    for (genvar c = 0; c < CPCS_PER_GPC; ++c) begin : g_cpc
        for (genvar t = 0; t < TPCS_PER_CPC; ++t) begin : g_tpc
            localparam FIRST_SM   = (c * TPCS_PER_CPC + t) * SMS_PER_TPC;
            localparam FIRST_LINK = t * SM2SM_LINKS_PER_TPC;
            VX_sm2sm_tpc #(
                .INSTANCE_ID ($sformatf("cpc%0d-tpc%0d", c, t))
            ) tpc (
                .clk          (clk),
                .reset        (reset),
                .dn_up_flit   (sm_up_flit[FIRST_SM +: SMS_PER_TPC]),
                .dn_up_credit (sm_up_credit[FIRST_SM +: SMS_PER_TPC]),
                .dn_dn_flit   (sm_dn_flit[FIRST_SM +: SMS_PER_TPC]),
                .dn_dn_credit (sm_dn_credit[FIRST_SM +: SMS_PER_TPC]),
                .up_up_flit   (tpc_up_flit[c][FIRST_LINK +: SM2SM_LINKS_PER_TPC]),
                .up_up_credit (tpc_up_credit[c][FIRST_LINK +: SM2SM_LINKS_PER_TPC]),
                .up_dn_flit   (tpc_dn_flit[c][FIRST_LINK +: SM2SM_LINKS_PER_TPC]),
                .up_dn_credit (tpc_dn_credit[c][FIRST_LINK +: SM2SM_LINKS_PER_TPC])
            );
        end

        VX_sm2sm_cpc #(
            .INSTANCE_ID ($sformatf("cpc%0d", c))
        ) cpc (
            .clk          (clk),
            .reset        (reset),
            .dn_up_flit   (tpc_up_flit[c]),
            .dn_up_credit (tpc_up_credit[c]),
            .dn_dn_flit   (tpc_dn_flit[c]),
            .dn_dn_credit (tpc_dn_credit[c]),
            .up_up_flit   (cpc_up_flit[c]),
            .up_up_credit (cpc_up_credit[c]),
            .up_dn_flit   (cpc_dn_flit[c]),
            .up_dn_credit (cpc_dn_credit[c])
        );
    end

    VX_sm2sm_gpc #(
        .INSTANCE_ID ("gpc")
    ) gpc (
        .clk          (clk),
        .reset        (reset),
        .dn_up_flit   (cpc_up_flit),
        .dn_up_credit (cpc_up_credit),
        .dn_dn_flit   (cpc_dn_flit),
        .dn_dn_credit (cpc_dn_credit)
    );

endmodule
