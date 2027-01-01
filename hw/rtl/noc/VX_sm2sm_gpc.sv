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

// The slot of the SM-to-SM network in a GPC. Link c * LINKS_PER_CPC + u below leads
// to CPC c. The wire stages between the CPCs and the GPC are in here.
module VX_sm2sm_gpc import VX_gpu_pkg::*, VX_noc_pkg::*, VX_sm2sm_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter D = SM2SM_GPC_LINKS
) (
    input  wire                     clk,
    input  wire                     reset,

    // Links below: from there going up, and to there.
    input  sm2sm_cpc_flit_t [D-1:0] dn_up_flit,
    output sm2sm_credit_t [D-1:0]   dn_up_credit,
    output sm2sm_cpc_flit_t [D-1:0] dn_dn_flit,
    input  sm2sm_credit_t [D-1:0]   dn_dn_credit
);
    localparam CPC_LINKS = SM2SM_LINKS_PER_CPC;

    sm2sm_flit_t [D-1:0]   from_cpc, to_cpc;
    sm2sm_credit_t [D-1:0] from_cpc_credit, to_cpc_credit;

    VX_sm2sm_wires #(
        .N      (D),
        .STAGES (SM2SM_STAGES_CPC)
    ) up_wires (
        .clk        (clk),
        .reset      (reset),
        .in_flit    (dn_up_flit),
        .in_credit  (dn_up_credit),
        .out_flit   (from_cpc),
        .out_credit (from_cpc_credit)
    );

    VX_sm2sm_wires #(
        .N      (D),
        .STAGES (SM2SM_STAGES_CPC)
    ) dn_wires (
        .clk        (clk),
        .reset      (reset),
        .in_flit    (to_cpc),
        .in_credit  (to_cpc_credit),
        .out_flit   (dn_dn_flit),
        .out_credit (dn_dn_credit)
    );

    if (SM2SM_TOPOLOGY == SM2SM_PLANES) begin : g_planes
        // A plane has SMS_PER_TPC links from and to every CPC.
        localparam PLANES = CPC_LINKS / SMS_PER_TPC;
        localparam N      = CPCS_PER_GPC * SMS_PER_TPC;
        localparam OUTW   = `LOG2UP(N);

        for (genvar p = 0; p < PLANES; ++p) begin : g_plane
            sm2sm_flit_t [N-1:0]   in_flit, out_flit;
            sm2sm_credit_t [N-1:0] in_credit, out_credit;
            wire [N-1:0][OUTW-1:0] in_out;

            for (genvar c = 0; c < CPCS_PER_GPC; ++c) begin : g_cpc
                for (genvar s = 0; s < SMS_PER_TPC; ++s) begin : g_link
                    localparam I = c * SMS_PER_TPC + s;
                    localparam L = c * CPC_LINKS + p * SMS_PER_TPC + s;
                    wire noc_node_t dst = sm2sm_dst(in_flit[I].body.hdr);
                    `UNUSED_VAR (dst)
                    assign in_flit[I]         = from_cpc[L];
                    assign from_cpc_credit[L] = in_credit[I];
                    assign in_out[I]          = OUTW'(sm_cpc(32'(dst.index)) * SMS_PER_TPC + sm_parity(32'(dst.index)));
                    assign to_cpc[L]          = out_flit[I];
                    assign out_credit[I]      = to_cpc_credit[L];
                end
            end

            VX_sm2sm_unit #(
                .INSTANCE_ID (`SFORMATF(("%s-plane%0d", INSTANCE_ID, p))),
                .NUM_IN      (N),
                .NUM_OUT     (N)
            ) plane (
                .clk        (clk),
                .reset      (reset),
                .in_flit    (in_flit),
                .in_out     (in_out),
                .in_credit  (in_credit),
                .out_flit   (out_flit),
                .out_credit (out_credit)
            );
        end
    end else if (SM2SM_TOPOLOGY == SM2SM_FLAT) begin : g_flat
        `STATIC_ASSERT(D == SMS_PER_GPC, ("the flat SM-to-SM topology takes one link per SM"))
        wire [D-1:0][SM2SM_PORT_WIDTH-1:0] in_out;
        for (genvar i = 0; i < D; ++i) begin : g_out
            wire noc_node_t dst = sm2sm_dst(from_cpc[i].body.hdr);
            `UNUSED_VAR (dst)
            assign in_out[i] = sm2sm_port(32'(dst.index));
        end

        VX_sm2sm_unit #(
            .INSTANCE_ID (`SFORMATF(("%s-flat", INSTANCE_ID))),
            .NUM_IN      (D),
            .NUM_OUT     (D)
        ) crossbar (
            .clk        (clk),
            .reset      (reset),
            .in_flit    (from_cpc),
            .in_out     (in_out),
            .in_credit  (from_cpc_credit),
            .out_flit   (to_cpc),
            .out_credit (to_cpc_credit)
        );
    end else begin : g_unknown
        `STATIC_ASSERT(0, ("unknown SM-to-SM topology"))
    end
    `UNUSED_SPARAM (INSTANCE_ID)

endmodule
