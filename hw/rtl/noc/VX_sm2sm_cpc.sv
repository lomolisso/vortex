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

// The slot of the SM-to-SM network in a CPC. Link t * LINKS_PER_TPC + l below leads
// to TPC t. The wire stages between the SMs and the CPC are in here.
module VX_sm2sm_cpc import VX_gpu_pkg::*, VX_noc_pkg::*, VX_sm2sm_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter D = SM2SM_CPC_LINKS,
    parameter U = SM2SM_LINKS_PER_CPC
) (
    input  wire                     clk,
    input  wire                     reset,

    // Links below: from there going up, and to there.
    input  sm2sm_tpc_flit_t [D-1:0] dn_up_flit,
    output sm2sm_credit_t [D-1:0]   dn_up_credit,
    output sm2sm_tpc_flit_t [D-1:0] dn_dn_flit,
    input  sm2sm_credit_t [D-1:0]   dn_dn_credit,

    // Links above: to there, and from there going down.
    output sm2sm_cpc_flit_t [U-1:0] up_up_flit,
    input  sm2sm_credit_t [U-1:0]   up_up_credit,
    input  sm2sm_cpc_flit_t [U-1:0] up_dn_flit,
    output sm2sm_credit_t [U-1:0]   up_dn_credit
);
    sm2sm_flit_t [D-1:0]   from_sm, to_sm;
    sm2sm_credit_t [D-1:0] from_sm_credit, to_sm_credit;

    VX_sm2sm_wires #(
        .N      (D),
        .STAGES (SM2SM_STAGES_SM)
    ) up_wires (
        .clk        (clk),
        .reset      (reset),
        .in_flit    (dn_up_flit),
        .in_credit  (dn_up_credit),
        .out_flit   (from_sm),
        .out_credit (from_sm_credit)
    );

    VX_sm2sm_wires #(
        .N      (D),
        .STAGES (SM2SM_STAGES_SM)
    ) dn_wires (
        .clk        (clk),
        .reset      (reset),
        .in_flit    (to_sm),
        .in_credit  (to_sm_credit),
        .out_flit   (dn_dn_flit),
        .out_credit (dn_dn_credit)
    );

    if (SM2SM_TOPOLOGY == SM2SM_PLANES) begin : g_planes
        // Links above: number p * SMS_PER_TPC + s belongs to plane p, and coming
        // down it carries what is for SM s of each TPC.
        localparam PLANES = U / SMS_PER_TPC;
        localparam PATHW  = `LOG2UP(U);
        localparam TPCW   = `LOG2UP(TPCS_PER_CPC);
        `STATIC_ASSERT(PLANES * SMS_PER_TPC == U, ("the uplinks of a CPC must be a multiple of the SMs of a TPC"))

        wire [D-1:0][PATHW-1:0] path;
        for (genvar i = 0; i < D; ++i) begin : g_path
            wire noc_node_t dst = sm2sm_dst(from_sm[i].body.hdr);
            `UNUSED_VAR (dst)
            VX_hash_sm2sm_path #(
                .PATHS        (U),
                .LINE_WIDTH   (SM2SM_KEY_WIDTH),
                .TARGET_WIDTH (SM2SM_PORT_WIDTH)
            ) hash (
                .line   (sm2sm_key(from_sm[i].cls, from_sm[i].body.hdr)),
                .target (sm2sm_port(32'(dst.index))),
                .path   (path[i])
            );
        end

        VX_sm2sm_unit #(
            .INSTANCE_ID (`SFORMATF(("%s-up", INSTANCE_ID))),
            .NUM_IN      (D),
            .NUM_OUT     (U)
        ) uplinks (
            .clk        (clk),
            .reset      (reset),
            .in_flit    (from_sm),
            .in_out     (path),
            .in_credit  (from_sm_credit),
            .out_flit   (up_up_flit),
            .out_credit (up_up_credit)
        );

        for (genvar s = 0; s < SMS_PER_TPC; ++s) begin : g_egress
            sm2sm_flit_t [PLANES-1:0]         from_plane;
            sm2sm_credit_t [PLANES-1:0]       from_plane_credit;
            wire [PLANES-1:0][TPCW-1:0]       tpc;
            sm2sm_flit_t [TPCS_PER_CPC-1:0]   to_tpc;
            sm2sm_credit_t [TPCS_PER_CPC-1:0] to_tpc_credit;

            for (genvar p = 0; p < PLANES; ++p) begin : g_plane
                wire noc_node_t dst = sm2sm_dst(from_plane[p].body.hdr);
                `UNUSED_VAR (dst)
                assign from_plane[p] = up_dn_flit[p * SMS_PER_TPC + s];
                assign up_dn_credit[p * SMS_PER_TPC + s] = from_plane_credit[p];
                assign tpc[p] = TPCW'(sm_tpc_slot(32'(dst.index)));
            end
            for (genvar t = 0; t < TPCS_PER_CPC; ++t) begin : g_tpc
                assign to_sm[t * SMS_PER_TPC + s] = to_tpc[t];
                assign to_tpc_credit[t] = to_sm_credit[t * SMS_PER_TPC + s];
            end

            VX_sm2sm_unit #(
                .INSTANCE_ID (`SFORMATF(("%s-egress%0d", INSTANCE_ID, s))),
                .NUM_IN      (PLANES),
                .NUM_OUT     (TPCS_PER_CPC)
            ) egress (
                .clk        (clk),
                .reset      (reset),
                .in_flit    (from_plane),
                .in_out     (tpc),
                .in_credit  (from_plane_credit),
                .out_flit   (to_tpc),
                .out_credit (to_tpc_credit)
            );
        end
    end else if (SM2SM_TOPOLOGY == SM2SM_FLAT) begin : g_wires
        `STATIC_ASSERT(D == U, ("the flat SM-to-SM topology takes VX_CFG_SM2SM_LINKS_PER_CPC = VX_CFG_SMS_PER_CPC"))
        assign up_up_flit     = from_sm;
        assign from_sm_credit = up_up_credit;
        assign to_sm          = up_dn_flit;
        assign up_dn_credit   = to_sm_credit;
    end else begin : g_unknown
        `STATIC_ASSERT(0, ("unknown SM-to-SM topology"))
    end
    `UNUSED_SPARAM (INSTANCE_ID)

endmodule
