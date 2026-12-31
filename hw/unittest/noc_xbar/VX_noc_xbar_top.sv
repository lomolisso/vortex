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
`include "xbar_shape.vh"

// The switches of a partition's CPCs and MPs and the lanes between them, with C++
// generators in place of SMs and slices. A flit travels as a 64-bit tag spread over
// its whole width: word 0 is the tag, every other word a pattern of it, and the
// destination (the tag's low bits, for an SM its index) overwrites its field. *_ok says that all of a
// flit arrived. XB_REQ_W/XB_RSP_W = 64 carry the tag alone, which is enough for
// timing and order.
module VX_noc_xbar_top #(
    localparam C = `XB_CPCS,
    localparam P = `XB_MPS,
    localparam K = `XB_LANES,
    localparam M = C * `XB_CPC_SMS,
    localparam L = P * `XB_MP_SLICES
) (
    input  wire               clk,
    input  wire               reset,

    input  wire [M-1:0]       req_in_valid,
    input  wire [M-1:0]       req_in_head,
    input  wire [M-1:0]       req_in_tail,
    input  wire [M-1:0][63:0] req_in_tag,
    output wire [M-1:0]       req_in_ready,

    output wire [L-1:0]       req_out_valid,
    output wire [L-1:0]       req_out_head,
    output wire [L-1:0]       req_out_tail,
    output wire [L-1:0][63:0] req_out_tag,
    output wire [L-1:0]       req_out_ok,
    input  wire [L-1:0]       req_out_ready,

    input  wire [L-1:0]       rsp_in_valid,
    input  wire [L-1:0]       rsp_in_head,
    input  wire [L-1:0]       rsp_in_tail,
    input  wire [L-1:0][63:0] rsp_in_tag,
    output wire [L-1:0]       rsp_in_ready,

    output wire [M-1:0]       rsp_out_valid,
    output wire [M-1:0]       rsp_out_head,
    output wire [M-1:0]       rsp_out_tail,
    output wire [M-1:0][63:0] rsp_out_tag,
    output wire [M-1:0]       rsp_out_ok,
    input  wire [M-1:0]       rsp_out_ready,

    // beats since reset, per hop in the direction of travel
    output wire [M-1:0][31:0]     req_sm_beats,
    output wire [C*P*K-1:0][31:0] req_lane_beats,
    output wire [L-1:0][31:0]     req_slice_beats,
    output wire [L-1:0][31:0]     rsp_slice_beats,
    output wire [C*P*K-1:0][31:0] rsp_lane_beats,
    output wire [M-1:0][31:0]     rsp_sm_beats,
    output wire               busy
);
    localparam REQ_LSB = `XB_DST_HIGH ? (`XB_REQ_W - 12) : 0;
    localparam RSP_LSB = `XB_DST_HIGH ? (`XB_RSP_W - 12) : 0;
    localparam REQ_BEATW = `CDIV(`XB_REQ_W, `XB_SER) * `XB_CLK_MUL;
    localparam RSP_BEATW = `CDIV(`XB_RSP_W, `XB_SER) * `XB_CLK_MUL;
    localparam SMW = `LOG2UP(M);
    localparam SPT = `XB_CPC_SMS / `XB_TPCS;
    localparam CPG = C / `XB_GPCS;          // CPCs of a GPC
    localparam GS  = CPG * `XB_CPC_SMS;     // its SMs

    `STATIC_ASSERT((`XB_TPCS == 1) || `XB_DST_HIGH, ("the tag keeps the SM's place, so its index needs a field of its own"))
    `STATIC_ASSERT((`XB_MULTICAST == 0) || (GS <= 16), ("the tag has room for 16 SMs of a GPC"))

    // The index of the SM at a place in the order of the ports, and back within a GPC.
    function automatic logic [SMW-1:0] index_of(input logic [SMW-1:0] at);
        integer cpc, sm;
        cpc = 32'(at) / `XB_CPC_SMS;
        sm  = 32'(at) % `XB_CPC_SMS;
        return SMW'(cpc / CPG * GS + (sm / SPT * CPG + cpc % CPG) * SPT + sm % SPT);
    endfunction

    function automatic integer place_of(input integer index);
        return (index / SPT % CPG) * `XB_CPC_SMS + index / SPT / CPG * SPT + index % SPT;
    endfunction

    wire [M-1:0][`XB_REQ_W-1:0] req_in_data;
    wire [L-1:0][`XB_REQ_W-1:0] req_out_data;
    wire [L-1:0][`XB_RSP_W-1:0] rsp_in_data;
    wire [M-1:0][`XB_RSP_W-1:0] rsp_out_data;

    for (genvar i = 0; i < M; ++i) begin : g_sm
        VX_noc_xbar_spread #(
            .DATAW (`XB_REQ_W), .DST_LSB (REQ_LSB), .DSTW (`LOG2UP(L))
        ) spread (.tag (req_in_tag[i]), .dst (req_in_tag[i][`LOG2UP(L)-1:0]), .data (req_in_data[i]));
        wire [`XB_RSP_W-1:0] again;
        assign rsp_out_tag[i] = rsp_out_data[i][63:0];
        VX_noc_xbar_spread #(
            .DATAW (`XB_RSP_W), .DST_LSB (RSP_LSB), .DSTW (SMW)
        ) check (.tag (rsp_out_tag[i]), .dst (index_of(rsp_out_tag[i][SMW-1:0])), .data (again));
        assign rsp_out_ok[i] = (again == rsp_out_data[i]);
    end
    for (genvar i = 0; i < L; ++i) begin : g_slice
        VX_noc_xbar_spread #(
            .DATAW (`XB_RSP_W), .DST_LSB (RSP_LSB), .DSTW (SMW)
        ) spread (.tag (rsp_in_tag[i]), .dst (index_of(rsp_in_tag[i][SMW-1:0])), .data (rsp_in_data[i]));
        wire [`XB_REQ_W-1:0] again;
        assign req_out_tag[i] = req_out_data[i][63:0];
        VX_noc_xbar_spread #(
            .DATAW (`XB_REQ_W), .DST_LSB (REQ_LSB), .DSTW (`LOG2UP(L))
        ) check (.tag (req_out_tag[i]), .dst (req_out_tag[i][`LOG2UP(L)-1:0]), .data (again));
        assign req_out_ok[i] = (again == req_out_data[i]);
    end

    wire [C-1:0][P*K-1:0] cpc_req_valid, cpc_req_head, cpc_req_tail;
    wire [C-1:0][P*K-1:0][`LOG2UP(`XB_MP_SLICES):0] cpc_req_credit;
    wire [C-1:0][P*K-1:0][REQ_BEATW-1:0] cpc_req_data;
    wire [C-1:0][P*K-1:0] cpc_rsp_valid, cpc_rsp_head, cpc_rsp_tail, cpc_rsp_credit;
    wire [C-1:0][P*K-1:0][RSP_BEATW-1:0] cpc_rsp_data;
    wire [P-1:0][C*K-1:0] mp_req_valid, mp_req_head, mp_req_tail;
    wire [P-1:0][C*K-1:0][`LOG2UP(`XB_MP_SLICES):0] mp_req_credit;
    wire [P-1:0][C*K-1:0][REQ_BEATW-1:0] mp_req_data;
    wire [P-1:0][C*K-1:0] mp_rsp_valid, mp_rsp_head, mp_rsp_tail, mp_rsp_credit;
    wire [P-1:0][C*K-1:0][RSP_BEATW-1:0] mp_rsp_data;
    wire [M-1:0] req_sm_beat, rsp_sm_beat;
    wire [L-1:0] req_slice_beat, rsp_slice_beat;
    wire [C*P*K-1:0] req_lane_beat, rsp_lane_beat;
    wire [C-1:0] cpc_busy;
    wire [P-1:0] mp_busy;

    // The tag says which SMs a reply goes to (bits 63:48), by their places.
    for (genvar c = 0; c < C; ++c) begin : g_cpc
        wire [P*K-1:0][`XB_RSP_W-1:0] arr_data;
        wire [P*K-1:0][GS-1:0]        arr_set;
        for (genvar l = 0; l < P * K; ++l) begin : g_set
            for (genvar k = 0; k < GS; ++k) begin : g_sm
                assign arr_set[l][k] = `XB_MULTICAST ? arr_data[l][48 + place_of(k) % 16] : 1'b0;
            end
            `UNUSED_VAR (arr_data[l])
        end
        VX_cpc_noc #(
            .INSTANCE_ID ($sformatf("cpc%0d", c)),
            .REQ_DATAW    (`XB_REQ_W),
            .REQ_DST_LSB  (REQ_LSB),
            .REQ_MAX_LEN  (`XB_REQ_LEN),
            .RSP_DATAW    (`XB_RSP_W),
            .RSP_DST_LSB  (RSP_LSB),
            .RSP_MAX_LEN  (`XB_RSP_LEN),
            .NUM_CPCS     (C),
            .CPCS_PER_GPC (C / `XB_GPCS),
            .TPCS_PER_CPC (`XB_TPCS),
            .SMS_PER_TPC  (SPT),
            .NUM_MPS      (P),
            .MP_SLICES    (`XB_MP_SLICES),
            .LANES        (K),
            .CPC_DEPTH    (`XB_CPC_DEPTH),
            .CPC_SRAM     (`XB_CPC_SRAM),
            .MP_DEPTH     (`XB_MP_DEPTH),
            .RPL_SRAM     (`XB_RPL_SRAM),
            .SLICE_QUEUES (`XB_SLICE_QUEUES),
            .EGR_DEPTH    (`XB_EGR_DEPTH),
            .EGR_BLOCKS   (`XB_BLOCKS),
            .MULTICAST    (`XB_MULTICAST),
            .CPC_ID       (c % CPG),
            .STAGES_END   (`XB_STAGES_0),
            .STAGES_LANE  (`XB_STAGES_1),
            .SER          (`XB_SER),
            .CLK_DIV      (`XB_CLK_DIV),
            .CLK_MUL      (`XB_CLK_MUL),
            .END_SER      (`XB_ENDS_TOO ? `XB_SER : 1),
            .END_DIV      (`XB_ENDS_TOO ? `XB_CLK_DIV : 1),
            .END_MUL      (`XB_ENDS_TOO ? `XB_CLK_MUL : 1)
        ) cpc (
            .clk   (clk),
            .reset (reset),
            .sm_req_valid     (req_in_valid[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_req_head      (req_in_head[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_req_tail      (req_in_tail[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_req_data      (req_in_data[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_req_ready     (req_in_ready[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_rsp_valid     (rsp_out_valid[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_rsp_head      (rsp_out_head[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_rsp_tail      (rsp_out_tail[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_rsp_data      (rsp_out_data[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .sm_rsp_ready     (rsp_out_ready[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .lane_req_valid   (cpc_req_valid[c]),
            .lane_req_head    (cpc_req_head[c]),
            .lane_req_tail    (cpc_req_tail[c]),
            .lane_req_data    (cpc_req_data[c]),
            .lane_req_credit  (cpc_req_credit[c]),
            .lane_rsp_valid   (cpc_rsp_valid[c]),
            .lane_rsp_head    (cpc_rsp_head[c]),
            .lane_rsp_tail    (cpc_rsp_tail[c]),
            .lane_rsp_data    (cpc_rsp_data[c]),
            .lane_rsp_credit  (cpc_rsp_credit[c]),
            `UNUSED_PIN (arr_rsp_valid),
            .arr_rsp_data     (arr_data),
            .arr_rsp_set      (arr_set),
            .req_beat (req_sm_beat[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .rsp_beat (rsp_sm_beat[c * `XB_CPC_SMS +: `XB_CPC_SMS]),
            .busy     (cpc_busy[c])
        );
    end

    for (genvar m = 0; m < P; ++m) begin : g_mp
        // The tag says what a request needs (bits 23:22) and who asked for a reply (31:24).
        wire [C*K-1:0][`XB_REQ_W-1:0] arr_data;
        wire [C*K-1:0][1:0]           arr_need;
        wire [`XB_MP_SLICES-1:0][`XB_RSP_W-1:0]    left_data;
        wire [`XB_MP_SLICES-1:0][SMW-1:0]          left_sm;
        wire [`XB_MP_SLICES-1:0]                   left_push;
        wire [`XB_MP_SLICES-1:0][`XB_RSP_W-1:0]    arr_rsp;
        wire [`XB_MP_SLICES-1:0][GS-1:0]           arr_set;
        for (genvar l = 0; l < C * K; ++l) begin : g_need
            assign arr_need[l] = arr_data[l][23:22];
            `UNUSED_VAR (arr_data[l])
        end
        for (genvar i = 0; i < `XB_MP_SLICES; ++i) begin : g_left
            assign left_sm[i]   = index_of(left_data[i][24 +: SMW]);
            assign left_push[i] = left_data[i][23];
            for (genvar k = 0; k < GS; ++k) begin : g_sm
                assign arr_set[i][k] = `XB_MULTICAST ? arr_rsp[i][48 + place_of(k) % 16] : 1'b0;
            end
            `UNUSED_VAR ({left_data[i], arr_rsp[i]})
        end
        VX_mp_noc #(
            .INSTANCE_ID ($sformatf("mp%0d", m)),
            .REQ_DATAW    (`XB_REQ_W),
            .REQ_DST_LSB  (REQ_LSB),
            .REQ_MAX_LEN  (`XB_REQ_LEN),
            .RSP_DATAW    (`XB_RSP_W),
            .RSP_DST_LSB  (RSP_LSB),
            .RSP_MAX_LEN  (`XB_RSP_LEN),
            .NUM_CPCS     (C),
            .CPCS_PER_GPC (C / `XB_GPCS),
            .TPCS_PER_CPC (`XB_TPCS),
            .SMS_PER_TPC  (SPT),
            .NUM_MPS      (P),
            .MP_SLICES    (`XB_MP_SLICES),
            .LANES        (K),
            .CPC_SRAM     (`XB_CPC_SRAM),
            .MP_DEPTH     (`XB_MP_DEPTH),
            .MP_SRAM      (`XB_MP_SRAM),
            .RPL_DEPTH    (`XB_RPL_DEPTH),
            .RPL_SRAM     (`XB_RPL_SRAM),
            .RPL_PLACES   (`XB_PLACES),
            .MULTICAST    (`XB_MULTICAST),
            .EGR_DEPTH    (`XB_EGR_DEPTH),
            .STAGES_END   (`XB_STAGES_2),
            .STAGES_LANE  (`XB_STAGES_1),
            .SER          (`XB_SER),
            .CLK_DIV      (`XB_CLK_DIV),
            .CLK_MUL      (`XB_CLK_MUL),
            .END_SER      (`XB_ENDS_TOO ? `XB_SER : 1),
            .END_DIV      (`XB_ENDS_TOO ? `XB_CLK_DIV : 1),
            .END_MUL      (`XB_ENDS_TOO ? `XB_CLK_MUL : 1)
        ) mp (
            .clk   (clk),
            .reset (reset),
            .lane_req_valid   (mp_req_valid[m]),
            .lane_req_head    (mp_req_head[m]),
            .lane_req_tail    (mp_req_tail[m]),
            .lane_req_data    (mp_req_data[m]),
            .lane_req_credit  (mp_req_credit[m]),
            .lane_rsp_valid   (mp_rsp_valid[m]),
            .lane_rsp_head    (mp_rsp_head[m]),
            .lane_rsp_tail    (mp_rsp_tail[m]),
            .lane_rsp_data    (mp_rsp_data[m]),
            .lane_rsp_credit  (mp_rsp_credit[m]),
            .slice_req_valid  (req_out_valid[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_req_head   (req_out_head[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_req_tail   (req_out_tail[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_req_data   (req_out_data[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_req_ready  (req_out_ready[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_rsp_valid  (rsp_in_valid[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_rsp_head   (rsp_in_head[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_rsp_tail   (rsp_in_tail[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_rsp_data   (rsp_in_data[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .slice_rsp_ready  (rsp_in_ready[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .req_beat (req_slice_beat[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            .rsp_beat (rsp_slice_beat[m * `XB_MP_SLICES +: `XB_MP_SLICES]),
            `UNUSED_PIN (arr_req_valid),
            .arr_req_data   (arr_data),
            .arr_req_need   (arr_need),
            `UNUSED_PIN (left_rsp_valid),
            .left_rsp_data  (left_data),
            .left_rsp_sm    (left_sm),
            .left_rsp_push  (left_push),
            `UNUSED_PIN (arr_rsp_valid),
            .arr_rsp_data   (arr_rsp),
            .arr_rsp_set    (arr_set),
            .busy     (mp_busy[m])
        );
    end
    assign busy = (| cpc_busy) || (| mp_busy);

    VX_noc_lanes #(
        .NUM_CPCS  (C),
        .NUM_MPS   (P),
        .LANES     (K),
        .STAGES    (`XB_STAGES_1),
        .REQ_BEATW (REQ_BEATW),
        .RSP_BEATW (RSP_BEATW),
        .REQ_CREDITW (1 + `LOG2UP(`XB_MP_SLICES)),
        .CLK_DIV   (`XB_CLK_DIV),
        .CLK_MUL   (`XB_CLK_MUL)
    ) lanes (
        .clk   (clk),
        .reset (reset),
        .cpc_req_valid    (cpc_req_valid),
        .cpc_req_head     (cpc_req_head),
        .cpc_req_tail     (cpc_req_tail),
        .cpc_req_data     (cpc_req_data),
        .cpc_req_credit   (cpc_req_credit),
        .mp_req_valid     (mp_req_valid),
        .mp_req_head      (mp_req_head),
        .mp_req_tail      (mp_req_tail),
        .mp_req_data      (mp_req_data),
        .mp_req_credit    (mp_req_credit),
        .cpc_rsp_valid    (cpc_rsp_valid),
        .cpc_rsp_head     (cpc_rsp_head),
        .cpc_rsp_tail     (cpc_rsp_tail),
        .cpc_rsp_data     (cpc_rsp_data),
        .cpc_rsp_credit   (cpc_rsp_credit),
        .mp_rsp_valid     (mp_rsp_valid),
        .mp_rsp_head      (mp_rsp_head),
        .mp_rsp_tail      (mp_rsp_tail),
        .mp_rsp_data      (mp_rsp_data),
        .mp_rsp_credit    (mp_rsp_credit),
        .req_beat (req_lane_beat),
        .rsp_beat (rsp_lane_beat)
    );

    VX_noc_meter #(
        .LANES (M)
    ) req_sm_meter (.clk (clk), .reset (reset), .busy (req_sm_beat), .beats (req_sm_beats));
    VX_noc_meter #(
        .LANES (C*P*K)
    ) req_lane_meter (.clk (clk), .reset (reset), .busy (req_lane_beat), .beats (req_lane_beats));
    VX_noc_meter #(
        .LANES (L)
    ) req_slice_meter (.clk (clk), .reset (reset), .busy (req_slice_beat), .beats (req_slice_beats));
    VX_noc_meter #(
        .LANES (L)
    ) rsp_slice_meter (.clk (clk), .reset (reset), .busy (rsp_slice_beat), .beats (rsp_slice_beats));
    VX_noc_meter #(
        .LANES (C*P*K)
    ) rsp_lane_meter (.clk (clk), .reset (reset), .busy (rsp_lane_beat), .beats (rsp_lane_beats));
    VX_noc_meter #(
        .LANES (M)
    ) rsp_sm_meter (.clk (clk), .reset (reset), .busy (rsp_sm_beat), .beats (rsp_sm_beats));

endmodule

module VX_noc_xbar_spread #(
    parameter DATAW   = 64,
    parameter DST_LSB = 0,
    parameter DSTW    = 1
) (
    input  wire [63:0]      tag,
    input  wire [DSTW-1:0]  dst,
    output wire [DATAW-1:0] data
);
    localparam WORDS = `CDIV(DATAW, 64);
    logic [WORDS-1:0][63:0] words;
    logic [DATAW-1:0]       flit;
    always @(*) begin
        for (integer w = 0; w < WORDS; ++w) begin
            words[w] = (tag << (w % 64)) ^ (tag >> ((64 - w) % 64)) ^ (64'(w) * 64'h9e3779b97f4a7c15);
        end
        words[0] = tag;
        flit = DATAW'(words);
        flit[DST_LSB +: DSTW] = dst;
    end
    assign data = flit;
    `UNUSED_VAR (words)
endmodule
