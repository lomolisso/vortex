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

// The switches of a CPC. Requests: every SM to the lanes of every MP. Replies: the
// lanes of the MPs to the SMs, in EGR_BLOCKS blocks, each for the SMs of one place
// in their TPCs; the blocks share a lane's store and each reads it once per cycle.
// With MULTICAST a reply can go to several of the SMs (VX_mp_noc).
module VX_cpc_noc import VX_noc_sw_pkg::*; #(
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

    // Flits of each input: requests at the CPC and the MP, replies at the CPC.
    parameter CPC_DEPTH    = 64,
    parameter CPC_SRAM     = 0,
    parameter SLICE_QUEUES = 1,         // an SM's store keeps a queue per slice, and the slices share the MP's stores
    parameter MP_DEPTH     = 64,
    parameter RPL_SRAM     = 0,         // the MP's reply stores
    parameter EGR_DEPTH    = 16,
    parameter EGR_BLOCKS   = 2,
    parameter MULTICAST    = 0,
    parameter CPC_ID       = 0,         // in its GPC

    parameter STAGES_END   = 0,         // between an SM and its CPC
    parameter STAGES_LANE  = 0,
    parameter SER          = 1,         // of the lanes
    parameter CLK_DIV      = 1,
    parameter CLK_MUL      = 1,
    parameter END_SER      = 1,         // of the links to the SMs
    parameter END_DIV      = 1,
    parameter END_MUL      = 1,
    parameter NUM_SMS      = TPCS_PER_CPC * SMS_PER_TPC,
    parameter NUM_LANES    = NUM_MPS * LANES,
    parameter REQ_BEATW    = `CDIV(REQ_DATAW, SER) * CLK_MUL,
    parameter RSP_BEATW    = `CDIV(RSP_DATAW, SER) * CLK_MUL,
    parameter REQ_CREDITW  = 1 + `LOG2UP(MP_SLICES),
    parameter SETW         = CPCS_PER_GPC * NUM_SMS
) (
    input  wire                                clk,
    input  wire                                reset,

    // SM p of TPC t is number t * SMS_PER_TPC + p.
    input  wire [NUM_SMS-1:0]                sm_req_valid,
    input  wire [NUM_SMS-1:0]                sm_req_head,
    input  wire [NUM_SMS-1:0]                sm_req_tail,
    input  wire [NUM_SMS-1:0][REQ_DATAW-1:0] sm_req_data,
    output wire [NUM_SMS-1:0]                sm_req_ready,

    output wire [NUM_SMS-1:0]                sm_rsp_valid,
    output wire [NUM_SMS-1:0]                sm_rsp_head,
    output wire [NUM_SMS-1:0]                sm_rsp_tail,
    output wire [NUM_SMS-1:0][RSP_DATAW-1:0] sm_rsp_data,
    input  wire [NUM_SMS-1:0]                sm_rsp_ready,

    // Lane k of MP m is number m * LANES + k.
    output wire [NUM_LANES-1:0]                 lane_req_valid,
    output wire [NUM_LANES-1:0]                 lane_req_head,
    output wire [NUM_LANES-1:0]                 lane_req_tail,
    output wire [NUM_LANES-1:0][REQ_BEATW-1:0]  lane_req_data,
    // bit 0: a credit; above it the slice of the MP whose place it is
    input  wire [NUM_LANES-1:0][REQ_CREDITW-1:0] lane_req_credit,

    input  wire [NUM_LANES-1:0]                 lane_rsp_valid,
    input  wire [NUM_LANES-1:0]                 lane_rsp_head,
    input  wire [NUM_LANES-1:0]                 lane_rsp_tail,
    input  wire [NUM_LANES-1:0][RSP_BEATW-1:0]  lane_rsp_data,
    output wire [NUM_LANES-1:0]                 lane_rsp_credit,

    // With MULTICAST. The reply that ends its way over a lane now, and the SMs of the GPC
    // it goes to: bit k is the SM with index dst + k; 0 is dst alone.
    output wire [NUM_LANES-1:0]                 arr_rsp_valid,
    output wire [NUM_LANES-1:0][RSP_DATAW-1:0]  arr_rsp_data,
    input  wire [NUM_LANES-1:0][SETW-1:0]       arr_rsp_set,

    // A beat on the wires to and from an SM, for counters.
    output wire [NUM_SMS-1:0]                  req_beat,
    output wire [NUM_SMS-1:0]                  rsp_beat,
    output wire                                busy        // a packet is on its way
);
    localparam SMW     = `LOG2UP(NUM_CPCS * NUM_SMS);
    localparam SLICEW  = `LOG2UP(NUM_MPS * MP_SLICES);
    localparam LANEW   = `LOG2UP(NUM_LANES);
    localparam INW     = `LOG2UP(NUM_SMS);
    localparam BLOCKS  = `MIN(EGR_BLOCKS, NUM_SMS);
    localparam COPIES  = MULTICAST ? NUM_SMS : 1;
    localparam RSP_OUTW = (COPIES > 1) ? NUM_SMS : INW;
    localparam REQ_ENDW = `CDIV(REQ_DATAW, END_SER) * END_MUL;
    localparam RSP_ENDW = `CDIV(RSP_DATAW, END_SER) * END_MUL;
    localparam SUBS     = SLICE_QUEUES ? `MAX(1, MP_SLICES / LANES) : 1;    // slices an SM reaches on one lane
    localparam SUBW     = `LOG2UP(SUBS);
    localparam SHARERS  = SLICE_QUEUES ? MP_SLICES : 1;
    localparam SHAREW   = `LOG2UP(SHARERS);
    localparam SM_CREDITS = 1 << `CLOG2(credits_for(STAGES_END, END_SER, END_DIV, END_MUL, RSP_MAX_LEN, 3));

    `STATIC_ASSERT(CPC_DEPTH >= credits_for(STAGES_END, END_SER, END_DIV, END_MUL, REQ_MAX_LEN, 1), ("the CPC's request stores are too short for the links of the SMs"))
    `STATIC_ASSERT(EGR_DEPTH >= credits_for(STAGES_LANE, SER, CLK_DIV, CLK_MUL, RSP_MAX_LEN, RPL_SRAM ? 5 : 4), ("the CPC's reply stores are too short for the lanes"))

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

    wire [NUM_SMS-1:0] tx_empty;
    wire [NUM_SMS-1:0] rq_valid, rq_head, rq_tail, rq_credit;
    wire [NUM_SMS-1:0][REQ_ENDW-1:0] rq_data;
    wire [NUM_SMS-1:0][REQ_DATAW-1:0] req_flit;
    wire [NUM_SMS-1:0][LANEW-1:0]     req_out;
    wire [NUM_SMS-1:0][SUBW-1:0]      req_sub;
    wire [NUM_SMS-1:0][NUM_LANES-1:0][SUBS-1:0][SHAREW-1:0] sub_slice;
    wire [NUM_LANES-1:0]              req_credit;
    wire [NUM_LANES-1:0][REQ_CREDITW-2:0] req_credit_slice;
    wire [NUM_LANES-1:0][SHAREW-1:0]  req_credit_from;
    wire                              req_empty;

    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_credit
        assign {req_credit_slice[l], req_credit[l]} = lane_req_credit[l];
        assign req_credit_from[l] = SHAREW'(req_credit_slice[l]);
        `UNUSED_VAR (req_credit_slice[l])
    end

    for (genvar i = 0; i < NUM_SMS; ++i) begin : g_req
        wire tw_valid, tw_head, tw_tail, tw_credit;
        wire [REQ_ENDW-1:0] tw_data;
        VX_link_tx #(
            .INSTANCE_ID (INSTANCE_ID),
            .DATAW   (REQ_DATAW),
            .SER     (END_SER),
            .CLK_DIV (END_DIV),
            .CLK_MUL (END_MUL),
            .CREDITS (16'(CPC_DEPTH)),
            .MAX_LEN (16'(REQ_MAX_LEN))
        ) link_tx (
            .clk         (clk),
            .reset       (reset),
            .in_valid    (sm_req_valid[i]),
            .in_head     (sm_req_head[i]),
            .in_tail     (sm_req_tail[i]),
            .in_data     (sm_req_data[i]),
            .in_ready    (sm_req_ready[i]),
            .empty       (tx_empty[i]),
            .link_valid  (tw_valid),
            `UNUSED_PIN  (link_class),
            .link_head   (tw_head),
            .link_tail   (tw_tail),
            .link_data   (tw_data),
            .link_credit (tw_credit)
        );
        VX_link_wires #(
            .DATAW   (2 + REQ_ENDW),
            .CLK_DIV (END_DIV),
            .CLK_MUL (END_MUL),
            .STAGES  (STAGES_END)
        ) sm_wires (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (tw_valid),
            .in_data    ({tw_head, tw_tail, tw_data}),
            .out_valid  (rq_valid[i]),
            .out_data   ({rq_head[i], rq_tail[i], rq_data[i]}),
            .in_credit  (rq_credit[i]),
            .out_credit (tw_credit)
        );
        assign req_beat[i] = tw_valid && last;

        wire [SLICEW-1:0] slice = req_flit[i][REQ_DST_LSB +: SLICEW];
        assign req_out[i] = LANEW'((32'(slice) / MP_SLICES) * LANES + lane_of(i, 32'(slice) % MP_SLICES, NUM_SMS, LANES));
        assign req_sub[i] = (SUBS > 1) ? SUBW'((32'(slice) % MP_SLICES) / LANES) : '0;
        `UNUSED_VAR (req_flit[i])

        // A lane carries every LANES-th slice of the MP for this SM.
        for (genvar l = 0; l < NUM_LANES; ++l) begin : g_lane
            for (genvar s = 0; s < SUBS; ++s) begin : g_sub
                assign sub_slice[i][l][s] = SHAREW'(first_end(i, l % LANES, NUM_SMS, LANES) + s * LANES);
            end
        end
    end
    `UNUSED_VAR (rq_head)

    VX_noc_switch #(
        .INSTANCE_ID (INSTANCE_ID),
        .DATAW       (REQ_DATAW),
        .NUM_IN      (NUM_SMS),
        .NUM_OUT     (NUM_LANES),
        .BLOCKS      (1),
        .DEPTH       (CPC_DEPTH),
        .SRAM        (CPC_SRAM),
        .MAX_LEN     (REQ_MAX_LEN),
        .IN_SER      (END_SER),
        .IN_DIV      (END_DIV),
        .IN_MUL      (END_MUL),
        .OUT_SER     (SER),
        .OUT_DIV     (CLK_DIV),
        .OUT_MUL     (CLK_MUL),
        .OUT_CREDITS (MP_DEPTH),
        .SUBS        (SUBS),
        .SHARERS     (SHARERS)
    ) req_switch (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (rq_valid),
        .in_tail    (rq_tail),
        .in_data    (rq_data),
        .in_credit  (rq_credit),
        `UNUSED_PIN (in_credit_out),
        `UNUSED_PIN (arr_valid),
        .arr_data   (req_flit),
        .arr_out    (req_out),
        .arr_sub    (req_sub),
        .arr_need   ('0),
        .sub_sharer (sub_slice),
        .out_valid  (lane_req_valid),
        .out_head   (lane_req_head),
        .out_tail   (lane_req_tail),
        .out_data   (lane_req_data),
        .out_credit (req_credit),
        .out_credit_from (req_credit_from),
        .place_back  ('0),
        .place_group ('0),
        .place_push  ('0),
        `UNUSED_PIN (left_valid),
        `UNUSED_PIN (left_data),
        .empty      (req_empty)
    );

    // replies

    wire [NUM_LANES-1:0][RSP_DATAW-1:0] rsp_flit;
    wire [NUM_LANES-1:0][RSP_OUTW-1:0]  rsp_out;
    assign arr_rsp_data = rsp_flit;
    wire                                rsp_empty;
    wire [NUM_SMS-1:0] rp_valid, rp_head, rp_tail, rp_credit;
    wire [NUM_SMS-1:0][RSP_ENDW-1:0] rp_data;

    for (genvar l = 0; l < NUM_LANES; ++l) begin : g_rsp_out
        wire [INW-1:0] one;
        VX_noc_sm_place #(
            .NUM_CPCS     (NUM_CPCS),
            .CPCS_PER_GPC (CPCS_PER_GPC),
            .TPCS_PER_CPC (TPCS_PER_CPC),
            .SMS_PER_TPC  (SMS_PER_TPC)
        ) place (
            .sm         (rsp_flit[l][RSP_DST_LSB +: SMW]),
            `UNUSED_PIN (cpc),
            .in_cpc     (one)
        );
        if (COPIES > 1) begin : g_several
            wire [NUM_SMS-1:0] set;
            for (genvar j = 0; j < NUM_SMS; ++j) begin : g_sm
                assign set[j] = arr_rsp_set[l][((j / SMS_PER_TPC) * CPCS_PER_GPC + CPC_ID) * SMS_PER_TPC + j % SMS_PER_TPC];
                assign rsp_out[l][j] = (| arr_rsp_set[l]) ? set[j] : (one == INW'(j));
            end
        end else begin : g_one
            // A CPC of one SM is only sent what is for it.
            assign rsp_out[l] = one;
            `UNUSED_VAR (arr_rsp_set[l])
        end
        `UNUSED_VAR (rsp_flit[l])
    end
    `UNUSED_VAR (lane_rsp_head)

    VX_noc_switch #(
        .INSTANCE_ID (INSTANCE_ID),
        .DATAW       (RSP_DATAW),
        .NUM_IN      (NUM_LANES),
        .NUM_OUT     (NUM_SMS),
        .BLOCKS      (BLOCKS),
        .COPIES      (COPIES),
        .SPAN        (NUM_SMS / COPIES),
        .DEPTH       (EGR_DEPTH),
        .SRAM        (0),
        .MAX_LEN     (RSP_MAX_LEN),
        .IN_SER      (SER),
        .IN_DIV      (CLK_DIV),
        .IN_MUL      (CLK_MUL),
        .OUT_SER     (END_SER),
        .OUT_DIV     (END_DIV),
        .OUT_MUL     (END_MUL),
        .OUT_CREDITS (SM_CREDITS)
    ) rsp_switch (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (lane_rsp_valid),
        .in_tail    (lane_rsp_tail),
        .in_data    (lane_rsp_data),
        .in_credit  (lane_rsp_credit),
        `UNUSED_PIN (in_credit_out),
        .arr_valid  (arr_rsp_valid),
        .arr_data   (rsp_flit),
        .arr_out    (rsp_out),
        .arr_sub    ('0),
        .arr_need   ('0),
        .sub_sharer ('0),
        .out_valid  (rp_valid),
        .out_head   (rp_head),
        .out_tail   (rp_tail),
        .out_data   (rp_data),
        .out_credit (rp_credit),
        .out_credit_from ('0),
        .place_back  ('0),
        .place_group ('0),
        .place_push  ('0),
        `UNUSED_PIN (left_valid),
        `UNUSED_PIN (left_data),
        .empty      (rsp_empty)
    );

    for (genvar i = 0; i < NUM_SMS; ++i) begin : g_rsp
        wire rw_valid, rw_head, rw_tail, rw_credit;
        wire [RSP_ENDW-1:0] rw_data;
        VX_link_wires #(
            .DATAW   (2 + RSP_ENDW),
            .CLK_DIV (END_DIV),
            .CLK_MUL (END_MUL),
            .STAGES  (STAGES_END)
        ) sm_wires (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (rp_valid[i]),
            .in_data    ({rp_head[i], rp_tail[i], rp_data[i]}),
            .out_valid  (rw_valid),
            .out_data   ({rw_head, rw_tail, rw_data}),
            .in_credit  (rw_credit),
            .out_credit (rp_credit[i])
        );
        VX_link_rx #(
            .INSTANCE_ID (INSTANCE_ID),
            .DATAW   (RSP_DATAW),
            .SER     (END_SER),
            .CLK_DIV (END_DIV),
            .CLK_MUL (END_MUL),
            .CREDITS (16'(SM_CREDITS)),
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
            .out_valid   (sm_rsp_valid[i]),
            .out_head    (sm_rsp_head[i]),
            .out_tail    (sm_rsp_tail[i]),
            .out_data    (sm_rsp_data[i]),
            .out_ready   (sm_rsp_ready[i])
        );
        assign rsp_beat[i] = rp_valid[i] && last;
    end

    // Every flit on the way is missing in the credits of the link it took last. The
    // register behind that sees a flit offered now in time.
    reg busy_r;
    always @(posedge clk) begin
        busy_r <= ~reset && ((| sm_req_valid) || ~(& tx_empty) || ~req_empty || ~rsp_empty);
    end
    assign busy = (| sm_req_valid) || busy_r;

endmodule
