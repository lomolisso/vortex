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

// A credited point-to-point link; its timing is that of sw/common/link_ref.h.
//
// Settings are independent. DATAW is one flit, header and data. It crosses in
// SER phits, so the lane has ceil(DATAW / SER) data wires. The link clock is
// the core clock divided by CLK_DIV or multiplied by CLK_MUL, synchronous. STAGES
// flops each way run on the link clock. A flit takes SER * CLK_DIV / CLK_MUL
// core cycles and sees no stall once sent: CREDITS flits per class are buffered
// at the receiver. Full rate needs ceil(round trip / flit time) + MAX_LEN - 1
// credits; fewer are allowed and slow the link down.
//
// Ends that sit in different places use VX_link_tx, VX_link_wires and
// VX_link_rx themselves.
module VX_link #(
    parameter `STRING INSTANCE_ID = "",
    parameter DATAW   = 1,
    parameter CLASSES = 1,
    parameter SER     = 1,
    parameter CLK_DIV = 1,
    parameter CLK_MUL = 1,
    parameter STAGES  = 0,
    parameter [CLASSES-1:0][15:0] CREDITS = {CLASSES{16'd2}},
    parameter [CLASSES-1:0][15:0] MAX_LEN = {CLASSES{16'd1}},
    parameter LUTRAM  = 1,
    parameter OUT_REG = 0               // see VX_link_rx
) (
    input  wire                          clk,
    input  wire                          reset,

    input  wire [CLASSES-1:0]            in_valid,
    input  wire [CLASSES-1:0]            in_head,
    input  wire [CLASSES-1:0]            in_tail,
    input  wire [CLASSES-1:0][DATAW-1:0] in_data,
    output wire [CLASSES-1:0]            in_ready,

    output wire                          empty,     // see VX_link_tx

    output wire [CLASSES-1:0]            out_valid,
    output wire [CLASSES-1:0]            out_head,
    output wire [CLASSES-1:0]            out_tail,
    output wire [CLASSES-1:0][DATAW-1:0] out_data,
    input  wire [CLASSES-1:0]            out_ready
);
    localparam CLASS_WIDTH = 2;
    localparam BEATW = `CDIV(DATAW, SER) * CLK_MUL;

    // Refused when the link is built, not when it runs.
    if (CLASSES < 1 || CLASSES > (1 << CLASS_WIDTH)) begin : g_refuse_classes
        $error("a link has 1 to 4 classes, not %0d", CLASSES);
    end
    if (CLK_DIV < 1 || CLK_MUL < 1 || (CLK_DIV != 1 && CLK_MUL != 1)) begin : g_refuse_clock
        $error("the link clock is a multiple or a fraction of the core clock, not %0d/%0d", CLK_MUL, CLK_DIV);
    end
    if (SER < 1 || (SER % CLK_MUL) != 0 || (STAGES % CLK_MUL) != 0) begin : g_refuse_cycles
        $error("a flit (%0d phits) and the wires (%0d stages) must take whole core cycles", SER, STAGES);
    end
    for (genvar c = 0; c < CLASSES; ++c) begin : g_refuse_credits
        if (MAX_LEN[c] < 1 || CREDITS[c] < MAX_LEN[c]) begin : g_short
            $error("class %0d: %0d credits hold no packet of %0d flits, its tail would never leave", c, CREDITS[c], MAX_LEN[c]);
        end
        if (!`IS_POW2(CREDITS[c])) begin : g_pow2
            $error("class %0d: %0d credits are not a power of two", c, CREDITS[c]);
        end
    end

    wire                   tx_valid, tx_head, tx_tail;
    wire                   rx_valid, rx_head, rx_tail;
    wire [CLASS_WIDTH-1:0] tx_class, rx_class;
    wire [BEATW-1:0]       tx_data, rx_data;
    wire [CLASSES-1:0]     tx_credit, rx_credit;

    VX_link_tx #(
        .INSTANCE_ID (INSTANCE_ID),
        .DATAW       (DATAW),
        .CLASSES     (CLASSES),
        .SER         (SER),
        .CLK_DIV     (CLK_DIV),
        .CLK_MUL     (CLK_MUL),
        .CREDITS     (CREDITS),
        .MAX_LEN     (MAX_LEN)
    ) tx (
        .clk         (clk),
        .reset       (reset),
        .in_valid    (in_valid),
        .in_head     (in_head),
        .in_tail     (in_tail),
        .in_data     (in_data),
        .in_ready    (in_ready),
        .empty       (empty),
        .link_valid  (tx_valid),
        .link_class  (tx_class),
        .link_head   (tx_head),
        .link_tail   (tx_tail),
        .link_data   (tx_data),
        .link_credit (tx_credit)
    );

    VX_link_wires #(
        .DATAW   (CLASS_WIDTH + 2 + BEATW),
        .CLASSES (CLASSES),
        .CLK_DIV (CLK_DIV),
        .CLK_MUL (CLK_MUL),
        .STAGES  (STAGES)
    ) wires (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (tx_valid),
        .in_data    ({tx_class, tx_head, tx_tail, tx_data}),
        .out_valid  (rx_valid),
        .out_data   ({rx_class, rx_head, rx_tail, rx_data}),
        .in_credit  (rx_credit),
        .out_credit (tx_credit)
    );

    VX_link_rx #(
        .INSTANCE_ID (INSTANCE_ID),
        .DATAW       (DATAW),
        .CLASSES     (CLASSES),
        .SER         (SER),
        .CLK_DIV     (CLK_DIV),
        .CLK_MUL     (CLK_MUL),
        .CREDITS     (CREDITS),
        .LUTRAM      (LUTRAM),
        .OUT_REG     (OUT_REG)
    ) rx (
        .clk         (clk),
        .reset       (reset),
        .link_valid  (rx_valid),
        .link_class  (rx_class),
        .link_head   (rx_head),
        .link_tail   (rx_tail),
        .link_data   (rx_data),
        .link_credit (rx_credit),
        .out_valid   (out_valid),
        .out_head    (out_head),
        .out_tail    (out_tail),
        .out_data    (out_data),
        .out_ready   (out_ready)
    );

endmodule
