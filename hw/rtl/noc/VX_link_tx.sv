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

// The sending end of a credited link: round robin per flit over the classes
// that have a flit and a credit. The input holds its flit until the last phit
// is on the wires, so the sender keeps no copy.
module VX_link_tx #(
    parameter `STRING INSTANCE_ID = "",
    parameter DATAW   = 1,
    parameter CLASSES = 1,
    parameter SER     = 1,
    parameter CLK_DIV = 1,
    parameter CLK_MUL = 1,
    parameter [CLASSES-1:0][15:0] CREDITS = {CLASSES{16'd2}},
    parameter [CLASSES-1:0][15:0] MAX_LEN = {CLASSES{16'd1}},

    parameter CLASS_WIDTH = 2,
    // Phits one core cycle carries, and the core or link cycles of one flit.
    parameter BEATW   = `CDIV(DATAW, SER) * CLK_MUL,
    parameter BEATS   = SER / CLK_MUL
) (
    input  wire                          clk,
    input  wire                          reset,

    input  wire [CLASSES-1:0]            in_valid,
    input  wire [CLASSES-1:0]            in_head,
    input  wire [CLASSES-1:0]            in_tail,
    input  wire [CLASSES-1:0][DATAW-1:0] in_data,
    output wire [CLASSES-1:0]            in_ready,

    // Nothing sent before this cycle is on the wires or in the far buffer.
    output wire                          empty,

    output wire                          link_valid,
    output wire [CLASS_WIDTH-1:0]        link_class,
    output wire                          link_head,
    output wire                          link_tail,
    output wire [BEATW-1:0]              link_data,
    input  wire [CLASSES-1:0]            link_credit
);
    localparam CLS_W  = `LOG2UP(CLASSES);
    localparam BEAT_W = `LOG2UP(BEATS);

    wire first, last;
    VX_link_phase #(
        .CLK_DIV (CLK_DIV)
    ) phase (
        .clk   (clk),
        .reset (reset),
        .first (first),
        .last  (last)
    );

    reg              busy_r;
    reg [BEAT_W-1:0] beat_r;
    reg [CLS_W-1:0]  cls_r;

    wire [CLASSES-1:0] has_credit;
    wire [CLASSES-1:0] all_credits;
    wire [CLS_W-1:0]   arb_index;
    wire               arb_valid;
    wire               open = first && ~busy_r;

    VX_rr_arbiter #(
        .NUM_REQS (CLASSES)
    ) arbiter (
        .clk          (clk),
        .reset        (reset),
        .requests     (in_valid & has_credit),
        .grant_index  (arb_index),
        `UNUSED_PIN   (grant_onehot),
        .grant_valid  (arb_valid),
        .grant_ready  (open)
    );

    wire             start  = open && arb_valid;
    wire             active = busy_r || start;
    wire [CLS_W-1:0] cls    = busy_r ? cls_r : arb_index;
    wire             done   = active && last && (beat_r == BEAT_W'(BEATS - 1));

    always @(posedge clk) begin
        if (reset) begin
            busy_r <= 1'b0;
            beat_r <= '0;
        end else begin
            if (done) begin
                busy_r <= 1'b0;
                beat_r <= '0;
            end else if (active) begin
                busy_r <= 1'b1;
                beat_r <= beat_r + BEAT_W'(last);
            end
        end
        if (start) begin
            cls_r <= arb_index;
        end
    end

    for (genvar c = 0; c < CLASSES; ++c) begin : g_class
        localparam CNT_W = `CLOG2(CREDITS[c] + 1);
        reg [CNT_W-1:0] credits_r;
        wire send = start && (arb_index == CLS_W'(c));
        wire back = last && link_credit[c];
        always @(posedge clk) begin
            if (reset) begin
                credits_r <= CNT_W'(CREDITS[c]);
            end else begin
                credits_r <= credits_r + CNT_W'(back) - CNT_W'(send);
            end
        end
        assign has_credit[c]  = (credits_r != '0);
        assign all_credits[c] = (credits_r == CNT_W'(CREDITS[c]));
        assign in_ready[c]    = done && (cls == CLS_W'(c));

    `ifdef SIMULATION
        reg [15:0] len_r;
        always @(posedge clk) begin
            if (reset) begin
                len_r <= '0;
            end else if (in_ready[c]) begin
                len_r <= in_tail[c] ? '0 : (len_r + 16'd1);
            end
        end
        `RUNTIME_ASSERT(~back || ~all_credits[c], ("%t: *** %s class %0d: a credit too many", $time, INSTANCE_ID, c))
        `RUNTIME_ASSERT(~in_ready[c] || (in_head[c] == (len_r == '0)), ("%t: *** %s class %0d: head flit misplaced", $time, INSTANCE_ID, c))
        `RUNTIME_ASSERT(~in_ready[c] || in_tail[c] || (len_r + 16'd1 < MAX_LEN[c]), ("%t: *** %s class %0d: packet longer than %0d flits", $time, INSTANCE_ID, c, MAX_LEN[c]))
    `endif
    end
    `UNUSED_PARAM (MAX_LEN)

    wire [BEATS-1:0][BEATW-1:0] beats = (BEATS * BEATW)'(in_data[cls]);

    assign empty = ~busy_r && (&all_credits);

    assign link_valid = active;
    assign link_class = CLASS_WIDTH'(cls);
    assign link_head  = in_head[cls];
    assign link_tail  = in_tail[cls];
    assign link_data  = beats[beat_r];

endmodule
