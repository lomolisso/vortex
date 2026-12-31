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

// The switches of a memory partition (MP). Requests: the lanes of every CPC to the
// MP's slices. Replies: the slices to the lanes of every CPC.
module VX_mp_noc import VX_noc_sw_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter REQ_DATAW    = 1,
    parameter REQ_DST_LSB  = 0,         // the slice's number in the partition
    parameter REQ_MAX_LEN  = 1,
    parameter RSP_DATAW    = 1,
    parameter RSP_DST_LSB  = 0,         // the SM's
    parameter RSP_MAX_LEN  = 1,

    parameter NUM_CPCS     = 1,         // in the partition
    parameter CPCS_PER_GPC = 1,
    parameter TPCS_PER_CPC = 1,
    parameter SMS_PER_TPC  = 1,
    parameter NUM_MPS      = 1,         // in the partition
    parameter MP_SLICES    = 1,
    parameter LANES        = 1,         // per CPC, MP and direction

    // Flits of each input: requests at the MP, replies at the MP and the CPC.
    parameter CPC_SRAM     = 0,
    parameter MP_DEPTH     = 64,
    parameter MP_SRAM      = 1,
    parameter RPL_DEPTH    = 16,
    parameter EGR_DEPTH    = 16,

    parameter STAGES_END   = 0,         // between a slice and the switches
    parameter STAGES_LANE  = 0,
    parameter SER          = 1,         // of the lanes
    parameter CLK_DIV      = 1,
    parameter CLK_MUL      = 1,
    parameter END_SER      = 1,         // of the links to the slices
    parameter END_DIV      = 1,
    parameter END_MUL      = 1,
    parameter NUM_LANES    = NUM_CPCS * LANES,
    parameter REQ_BEATW    = `CDIV(REQ_DATAW, SER) * CLK_MUL,
    parameter RSP_BEATW    = `CDIV(RSP_DATAW, SER) * CLK_MUL,
    parameter REQ_CREDITW  = 1 + `LOG2UP(MP_SLICES)
) (
    input  wire                                clk,
    input  wire                                reset,

    // Lane k of CPC c is number c * LANES + k.
    input  wire [NUM_LANES-1:0]                 lane_req_valid,
    input  wire [NUM_LANES-1:0]                 lane_req_head,
    input  wire [NUM_LANES-1:0]                 lane_req_tail,
    input  wire [NUM_LANES-1:0][REQ_BEATW-1:0]  lane_req_data,
    // bit 0: a credit; above it the slice whose place it is
    output wire [NUM_LANES-1:0][REQ_CREDITW-1:0] lane_req_credit,

    output wire [NUM_LANES-1:0]                 lane_rsp_valid,
    output wire [NUM_LANES-1:0]                 lane_rsp_head,
    output wire [NUM_LANES-1:0]                 lane_rsp_tail,
    output wire [NUM_LANES-1:0][RSP_BEATW-1:0]  lane_rsp_data,
    input  wire [NUM_LANES-1:0]                 lane_rsp_credit,

    output wire [MP_SLICES-1:0]                slice_req_valid,
    output wire [MP_SLICES-1:0]                slice_req_head,
    output wire [MP_SLICES-1:0]                slice_req_tail,
    output wire [MP_SLICES-1:0][REQ_DATAW-1:0] slice_req_data,
    input  wire [MP_SLICES-1:0]                slice_req_ready,

    input  wire [MP_SLICES-1:0]                slice_rsp_valid,
    input  wire [MP_SLICES-1:0]                slice_rsp_head,
    input  wire [MP_SLICES-1:0]                slice_rsp_tail,
    input  wire [MP_SLICES-1:0][RSP_DATAW-1:0] slice_rsp_data,
    output wire [MP_SLICES-1:0]                slice_rsp_ready,

    // A beat on the wires to and from a slice, for counters.
    output wire [MP_SLICES-1:0]                req_beat,
    output wire [MP_SLICES-1:0]                rsp_beat,
    output wire                                busy        // a packet is on its way
);
    localparam SMW     = `LOG2UP(NUM_CPCS * TPCS_PER_CPC * SMS_PER_TPC);
    localparam CPCW    = `LOG2UP(NUM_CPCS);
    localparam INW     = `LOG2UP(TPCS_PER_CPC * SMS_PER_TPC);
    localparam SLICEW  = `LOG2UP(NUM_MPS * MP_SLICES);
    localparam LANEW   = `LOG2UP(NUM_LANES);
    localparam ENDW    = `LOG2UP(MP_SLICES);
    localparam REQ_ENDW = `CDIV(REQ_DATAW, END_SER) * END_MUL;
    localparam RSP_ENDW = `CDIV(RSP_DATAW, END_SER) * END_MUL;
    localparam SLICE_CREDITS = 1 << `CLOG2(credits_for(STAGES_END, END_SER, END_DIV, END_MUL, REQ_MAX_LEN, MP_SRAM ? 4 : 3));

    `STATIC_ASSERT(MP_DEPTH >= credits_for(STAGES_LANE, SER, CLK_DIV, CLK_MUL, REQ_MAX_LEN, CPC_SRAM ? 5 : 4), ("the MP's request stores are too short for the lanes"))
    `STATIC_ASSERT(RPL_DEPTH >= credits_for(STAGES_END, END_SER, END_DIV, END_MUL, RSP_MAX_LEN, 1), ("the MP's reply stores are too short for the links of the slices"))

    wire last;
    VX_link_phase #(
        .CLK_DIV (END_DIV)
    ) phase (
        .clk   (clk),
        .reset (reset),
        `UNUSED_PIN (first),
        .last  (last)
    );

    // requests

    wire [NUM_LANES-1:0][REQ_DATAW-1:0] req_flit;
    wire [NUM_LANES-1:0][ENDW-1:0]      req_out;
    wire [NUM_LANES-1:0]                req_credit;
    wire [NUM_LANES-1:0][ENDW-1:0]      req_credit_slice;
    wire                                req_empty;
    wire [MP_SLICES-1:0] rq_valid, rq_head, rq_tail, rq_credit;
    wire [MP_SLICES-1:0][REQ_ENDW-1:0] rq_data;

    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_req_out
        wire [SLICEW-1:0] slice = req_flit[l][REQ_DST_LSB +: SLICEW];
        assign req_out[l] = ENDW'(32'(slice) % MP_SLICES);
        assign lane_req_credit[l] = {req_credit_slice[l], req_credit[l]};
        `UNUSED_VAR (req_flit[l])
    end
    `UNUSED_VAR (lane_req_head)

    VX_noc_switch #(
        .INSTANCE_ID (INSTANCE_ID),
        .DATAW       (REQ_DATAW),
        .NUM_IN      (NUM_LANES),
        .NUM_OUT     (MP_SLICES),
        .BLOCKS      (1),
        .DEPTH       (MP_DEPTH),
        .SRAM        (MP_SRAM),
        .MAX_LEN     (REQ_MAX_LEN),
        .IN_SER      (SER),
        .IN_DIV      (CLK_DIV),
        .IN_MUL      (CLK_MUL),
        .OUT_SER     (END_SER),
        .OUT_DIV     (END_DIV),
        .OUT_MUL     (END_MUL),
        .OUT_CREDITS (SLICE_CREDITS)
    ) req_switch (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (lane_req_valid),
        .in_tail    (lane_req_tail),
        .in_data    (lane_req_data),
        .in_credit  (req_credit),
        .in_credit_out (req_credit_slice),
        .arr_data   (req_flit),
        .arr_out    (req_out),
        .arr_sub    ('0),
        .sub_sharer ('0),
        .out_valid  (rq_valid),
        .out_head   (rq_head),
        .out_tail   (rq_tail),
        .out_data   (rq_data),
        .out_credit (rq_credit),
        .out_credit_from ('0),
        .empty      (req_empty)
    );

    for (genvar i = 0; i < MP_SLICES; ++i) begin : g_req
        wire rw_valid, rw_head, rw_tail, rw_credit;
        wire [REQ_ENDW-1:0] rw_data;
        VX_link_wires #(
            .DATAW   (2 + REQ_ENDW),
            .CLK_DIV (END_DIV),
            .CLK_MUL (END_MUL),
            .STAGES  (STAGES_END)
        ) slice_wires (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (rq_valid[i]),
            .in_data    ({rq_head[i], rq_tail[i], rq_data[i]}),
            .out_valid  (rw_valid),
            .out_data   ({rw_head, rw_tail, rw_data}),
            .in_credit  (rw_credit),
            .out_credit (rq_credit[i])
        );
        VX_link_rx #(
            .INSTANCE_ID (INSTANCE_ID),
            .DATAW   (REQ_DATAW),
            .SER     (END_SER),
            .CLK_DIV (END_DIV),
            .CLK_MUL (END_MUL),
            .CREDITS (16'(SLICE_CREDITS)),
            .OUT_REG (1)
        ) link_rx (
            .clk         (clk),
            .reset       (reset),
            .link_valid  (rw_valid),
            .link_class  ('0),
            .link_head   (rw_head),
            .link_tail   (rw_tail),
            .link_data   (rw_data),
            .link_credit (rw_credit),
            .out_valid   (slice_req_valid[i]),
            .out_head    (slice_req_head[i]),
            .out_tail    (slice_req_tail[i]),
            .out_data    (slice_req_data[i]),
            .out_ready   (slice_req_ready[i])
        );
        assign req_beat[i] = rq_valid[i] && last;
    end

    // replies

    wire [MP_SLICES-1:0] tx_empty;
    wire [MP_SLICES-1:0] rp_valid, rp_head, rp_tail, rp_credit;
    wire [MP_SLICES-1:0][RSP_ENDW-1:0] rp_data;
    wire [MP_SLICES-1:0][RSP_DATAW-1:0] rsp_flit;
    wire [MP_SLICES-1:0][LANEW-1:0]     rsp_out;
    wire                                rsp_empty;

    for (genvar i = 0; i < MP_SLICES; ++i) begin : g_rsp
        wire tw_valid, tw_head, tw_tail, tw_credit;
        wire [RSP_ENDW-1:0] tw_data;
        VX_link_tx #(
            .INSTANCE_ID (INSTANCE_ID),
            .DATAW   (RSP_DATAW),
            .SER     (END_SER),
            .CLK_DIV (END_DIV),
            .CLK_MUL (END_MUL),
            .CREDITS (16'(RPL_DEPTH)),
            .MAX_LEN (16'(RSP_MAX_LEN))
        ) link_tx (
            .clk         (clk),
            .reset       (reset),
            .in_valid    (slice_rsp_valid[i]),
            .in_head     (slice_rsp_head[i]),
            .in_tail     (slice_rsp_tail[i]),
            .in_data     (slice_rsp_data[i]),
            .in_ready    (slice_rsp_ready[i]),
            .empty       (tx_empty[i]),
            .link_valid  (tw_valid),
            `UNUSED_PIN  (link_class),
            .link_head   (tw_head),
            .link_tail   (tw_tail),
            .link_data   (tw_data),
            .link_credit (tw_credit)
        );
        VX_link_wires #(
            .DATAW   (2 + RSP_ENDW),
            .CLK_DIV (END_DIV),
            .CLK_MUL (END_MUL),
            .STAGES  (STAGES_END)
        ) slice_wires (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (tw_valid),
            .in_data    ({tw_head, tw_tail, tw_data}),
            .out_valid  (rp_valid[i]),
            .out_data   ({rp_head[i], rp_tail[i], rp_data[i]}),
            .in_credit  (rp_credit[i]),
            .out_credit (tw_credit)
        );
        assign rsp_beat[i] = tw_valid && last;

        wire [CPCW-1:0] cpc;
        wire [INW-1:0]  in_cpc;
        VX_noc_sm_place #(
            .NUM_CPCS     (NUM_CPCS),
            .CPCS_PER_GPC (CPCS_PER_GPC),
            .TPCS_PER_CPC (TPCS_PER_CPC),
            .SMS_PER_TPC  (SMS_PER_TPC)
        ) place (
            .sm     (rsp_flit[i][RSP_DST_LSB +: SMW]),
            .cpc    (cpc),
            .in_cpc (in_cpc)
        );
        assign rsp_out[i] = LANEW'(32'(cpc) * LANES + lane_of(i, 32'(in_cpc), MP_SLICES, LANES));
        `UNUSED_VAR (rsp_flit[i])
    end
    `UNUSED_VAR (rp_head)

    VX_noc_switch #(
        .INSTANCE_ID (INSTANCE_ID),
        .DATAW       (RSP_DATAW),
        .NUM_IN      (MP_SLICES),
        .NUM_OUT     (NUM_LANES),
        .BLOCKS      (1),
        .DEPTH       (RPL_DEPTH),
        .SRAM        (0),
        .MAX_LEN     (RSP_MAX_LEN),
        .IN_SER      (END_SER),
        .IN_DIV      (END_DIV),
        .IN_MUL      (END_MUL),
        .OUT_SER     (SER),
        .OUT_DIV     (CLK_DIV),
        .OUT_MUL     (CLK_MUL),
        .OUT_CREDITS (EGR_DEPTH)
    ) rsp_switch (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (rp_valid),
        .in_tail    (rp_tail),
        .in_data    (rp_data),
        .in_credit  (rp_credit),
        `UNUSED_PIN (in_credit_out),
        .arr_data   (rsp_flit),
        .arr_out    (rsp_out),
        .arr_sub    ('0),
        .sub_sharer ('0),
        .out_valid  (lane_rsp_valid),
        .out_head   (lane_rsp_head),
        .out_tail   (lane_rsp_tail),
        .out_data   (lane_rsp_data),
        .out_credit (lane_rsp_credit),
        .out_credit_from ('0),
        .empty      (rsp_empty)
    );

    // Every flit on the way is missing in the credits of the link it took last. The
    // register behind that sees a flit offered now in time.
    reg busy_r;
    always @(posedge clk) begin
        busy_r <= ~reset && ((| slice_rsp_valid) || ~(& tx_empty) || ~req_empty || ~rsp_empty);
    end
    assign busy = (| slice_rsp_valid) || busy_r;

endmodule
