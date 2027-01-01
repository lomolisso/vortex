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

// A switch between links that carry requests and replies. Each class has a switch
// of its own (VX_noc_switch), with its own stores and credits, so neither can fill
// the way of the other; they share the wires of a link flit by flit. A few flits of
// each class wait at an output for their turn there.
//
// `in_out` names the output of the flit that arrives in the same cycle.
module VX_sm2sm_unit import VX_noc_pkg::*, VX_sm2sm_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_IN  = 1,
    parameter NUM_OUT = 1,
    parameter WAITING = 4,      // flits per class in front of a link: the way through the switch
    parameter OUTW    = `LOG2UP(NUM_OUT)
) (
    input  wire                         clk,
    input  wire                         reset,

    input  sm2sm_flit_t [NUM_IN-1:0]    in_flit,
    input  wire [NUM_IN-1:0][OUTW-1:0]  in_out,
    output sm2sm_credit_t [NUM_IN-1:0]  in_credit,

    output sm2sm_flit_t [NUM_OUT-1:0]   out_flit,
    input  sm2sm_credit_t [NUM_OUT-1:0] out_credit
);
    wire [NUM_OUT-1:0][SM2SM_CLASSES-1:0]                       tx_valid, tx_head, tx_tail, tx_ready;
    wire [NUM_OUT-1:0][SM2SM_CLASSES-1:0][SM2SM_BODY_WIDTH-1:0] tx_body;

    for (genvar c = 0; c < SM2SM_CLASSES; ++c) begin : g_class
        localparam HDRW  = (c == 0) ? SM2SM_REQ_HDR_WIDTH : SM2SM_RSP_HDR_WIDTH;
        localparam TOPW  = NOC_TRACE_WIDTH + HDRW;
        localparam DATAW = TOPW + SM2SM_FLIT_BITS;

        wire [NUM_IN-1:0]             sw_in_valid, sw_in_tail, sw_in_credit;
        wire [NUM_IN-1:0][DATAW-1:0]  sw_in_data;
        wire [NUM_OUT-1:0]            sw_out_valid, sw_out_head, sw_out_tail, sw_out_credit;
        wire [NUM_OUT-1:0][DATAW-1:0] sw_out_data;

        for (genvar i = 0; i < NUM_IN; ++i) begin : g_in
            assign sw_in_valid[i]  = in_flit[i].valid && (in_flit[i].cls == NOC_CLASS_WIDTH'(c));
            assign sw_in_tail[i]   = in_flit[i].tail;
            assign sw_in_data[i]   = {in_flit[i].body[SM2SM_BODY_WIDTH-1 -: TOPW], in_flit[i].body.data};
            assign in_credit[i][c] = sw_in_credit[i];
        end

        VX_noc_switch #(
            .INSTANCE_ID (`SFORMATF(("%s-class%0d", INSTANCE_ID, c))),
            .DATAW       (DATAW),
            .NUM_IN      (NUM_IN),
            .NUM_OUT     (NUM_OUT),
            .DEPTH       (SM2SM_DEPTH),
            .MAX_LEN     ((c == 0) ? SM2SM_REQ_MAX_LEN : SM2SM_RSP_MAX_LEN),
            .OUT_CREDITS (WAITING)
        ) switch (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (sw_in_valid),
            .in_tail    (sw_in_tail),
            .in_data    (sw_in_data),
            .in_credit  (sw_in_credit),
            `UNUSED_PIN (in_credit_out),
            `UNUSED_PIN (arr_valid),
            `UNUSED_PIN (arr_data),
            .arr_out    (in_out),
            .arr_sub    ('0),
            .arr_need   ('0),
            .sub_sharer ('0),
            .out_valid  (sw_out_valid),
            .out_head   (sw_out_head),
            .out_tail   (sw_out_tail),
            .out_data   (sw_out_data),
            .out_credit (sw_out_credit),
            .out_credit_from ('0),
            .place_back ('0),
            .place_group('0),
            .place_push ('0),
            `UNUSED_PIN (left_valid),
            `UNUSED_PIN (left_data),
            `UNUSED_PIN (empty)
        );

        for (genvar o = 0; o < NUM_OUT; ++o) begin : g_out
            // A flit may start on its link in the cycle it leaves the switch.
            wire empty, waits_head, waits_tail;
            wire [DATAW-1:0] waits_data, data;
            wire pop = ~empty && tx_ready[o][c];
            wire push = sw_out_valid[o] && ~(empty && tx_ready[o][c]);
            VX_fifo_queue #(
                .DATAW (2 + DATAW),
                .DEPTH (WAITING)
            ) waiting (
                .clk        (clk),
                .reset      (reset),
                .push       (push),
                .pop        (pop),
                .data_in    ({sw_out_head[o], sw_out_tail[o], sw_out_data[o]}),
                .data_out   ({waits_head, waits_tail, waits_data}),
                .empty      (empty),
                `UNUSED_PIN (alm_empty),
                `UNUSED_PIN (full),
                `UNUSED_PIN (alm_full),
                `UNUSED_PIN (size)
            );
            assign data             = empty ? sw_out_data[o] : waits_data;
            assign tx_valid[o][c]   = ~empty || sw_out_valid[o];
            assign tx_head[o][c]    = empty ? sw_out_head[o] : waits_head;
            assign tx_tail[o][c]    = empty ? sw_out_tail[o] : waits_tail;
            assign tx_body[o][c]    = (SM2SM_BODY_WIDTH'(data[DATAW-1 -: TOPW]) << (SM2SM_BODY_WIDTH - TOPW))
                                    | SM2SM_BODY_WIDTH'(data[SM2SM_FLIT_BITS-1:0]);
            assign sw_out_credit[o] = tx_ready[o][c];
        end
    end

    for (genvar o = 0; o < NUM_OUT; ++o) begin : g_link
        VX_link_tx #(
            .INSTANCE_ID (`SFORMATF(("%s-out%0d", INSTANCE_ID, o))),
            .DATAW       (SM2SM_BODY_WIDTH),
            .CLASSES     (SM2SM_CLASSES),
            .CREDITS     ({SM2SM_CLASSES{16'(SM2SM_DEPTH)}}),
            .MAX_LEN     ({16'(SM2SM_RSP_MAX_LEN), 16'(SM2SM_REQ_MAX_LEN)}),
            .CLASS_WIDTH (NOC_CLASS_WIDTH)
        ) tx (
            .clk         (clk),
            .reset       (reset),
            .in_valid    (tx_valid[o]),
            .in_head     (tx_head[o]),
            .in_tail     (tx_tail[o]),
            .in_data     (tx_body[o]),
            .in_ready    (tx_ready[o]),
            `UNUSED_PIN  (empty),
            .link_valid  (out_flit[o].valid),
            .link_class  (out_flit[o].cls),
            .link_head   (out_flit[o].head),
            .link_tail   (out_flit[o].tail),
            .link_data   (out_flit[o].body),
            .link_credit (out_credit[o])
        );
    end
    `UNUSED_SPARAM (INSTANCE_ID)

endmodule
