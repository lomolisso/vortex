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

// The receiving end of a credited link: a buffer per class, as deep as the
// sender's credits, that shows its head once the whole packet is there.
module VX_link_rx #(
    parameter `STRING INSTANCE_ID = "",
    parameter DATAW   = 1,
    parameter CLASSES = 1,
    parameter SER     = 1,
    parameter CLK_DIV = 1,
    parameter CLK_MUL = 1,
    parameter [CLASSES-1:0][15:0] CREDITS = {CLASSES{16'd2}},
    parameter LUTRAM  = 1,
    parameter OUT_REG = 0,              // 1: out_* come from registers, in the same cycle

    parameter CLASS_WIDTH = 2,
    parameter BEATW   = `CDIV(DATAW, SER) * CLK_MUL,
    parameter BEATS   = SER / CLK_MUL
) (
    input  wire                          clk,
    input  wire                          reset,

    input  wire                          link_valid,
    input  wire [CLASS_WIDTH-1:0]        link_class,
    input  wire                          link_head,
    input  wire                          link_tail,
    input  wire [BEATW-1:0]              link_data,
    output wire [CLASSES-1:0]            link_credit,

    output wire [CLASSES-1:0]            out_valid,
    output wire [CLASSES-1:0]            out_head,
    output wire [CLASSES-1:0]            out_tail,
    output wire [CLASSES-1:0][DATAW-1:0] out_data,
    input  wire [CLASSES-1:0]            out_ready
);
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

    // Beats of a flit follow each other without a gap.
    wire [BEATS*BEATW-1:0] flit;
    wire arrive;
    if (BEATS > 1) begin : g_collect
        reg [BEAT_W-1:0]             beat_r;
        reg [BEATS-2:0][BEATW-1:0]   data_r;
        always @(posedge clk) begin
            if (reset) begin
                beat_r <= '0;
            end else if (link_valid && last) begin
                beat_r <= (beat_r == BEAT_W'(BEATS - 1)) ? '0 : (beat_r + 1'b1);
            end
        end
        for (genvar i = 0; i < BEATS - 1; ++i) begin : g_beat
            always @(posedge clk) begin
                if (link_valid && last && (beat_r == BEAT_W'(i))) begin
                    data_r[i] <= link_data;
                end
            end
        end
        assign flit   = {link_data, data_r};
        assign arrive = link_valid && last && (beat_r == BEAT_W'(BEATS - 1));
    end else begin : g_whole
        assign flit   = link_data;
        assign arrive = link_valid && last;
    end
    `UNUSED_VAR (flit)

    for (genvar c = 0; c < CLASSES; ++c) begin : g_class
        // The queue starts at two entries; one credit uses one of them.
        localparam DEPTH = `MAX(CREDITS[c], 2);
        localparam CNT_W = `CLOG2(CREDITS[c] + 1);

        wire push = arrive && (link_class == CLASS_WIDTH'(c));
        wire pop  = out_valid[c] && out_ready[c];
        wire empty, full;

        VX_fifo_queue #(
            .DATAW   (DATAW + 2),
            .DEPTH   (DEPTH),
            .OUT_REG (OUT_REG),
            .LUTRAM  (LUTRAM)
        ) buffer (
            .clk      (clk),
            .reset    (reset),
            .push     (push),
            .pop      (pop),
            .data_in  ({link_head, link_tail, flit[DATAW-1:0]}),
            .data_out ({out_head[c], out_tail[c], out_data[c]}),
            .empty    (empty),
            .full     (full),
            `UNUSED_PIN (alm_empty),
            `UNUSED_PIN (alm_full),
            `UNUSED_PIN (size)
        );
        `RUNTIME_ASSERT(~(push && full), ("%t: *** %s class %0d: flit without a credit", $time, INSTANCE_ID, c))
        `UNUSED_VAR ({empty, full})

        // Whole packets in the buffer.
        reg [CNT_W-1:0] packets_r;
        always @(posedge clk) begin
            if (reset) begin
                packets_r <= '0;
            end else begin
                packets_r <= packets_r + CNT_W'(push && link_tail) - CNT_W'(pop && out_tail[c]);
            end
        end
        assign out_valid[c] = (packets_r != '0);

        if (CLK_DIV > 1) begin : g_slow_credit
            // The credit wire changes only at a link edge; credits of flits
            // taken in between wait here.
            reg [CNT_W-1:0] owed_r;
            reg             wire_r;
            wire send = first && ((owed_r != '0) || pop);
            always @(posedge clk) begin
                if (reset) begin
                    owed_r <= '0;
                    wire_r <= 1'b0;
                end else begin
                    owed_r <= owed_r + CNT_W'(pop) - CNT_W'(send);
                    if (first) begin
                        wire_r <= send;
                    end
                end
            end
            assign link_credit[c] = first ? send : wire_r;
        end else begin : g_credit
            assign link_credit[c] = pop;
        end
    end
    if (CLK_DIV == 1) begin : g_core_clock
        `UNUSED_VAR (first)
    end

    `RUNTIME_ASSERT(~link_valid || (32'(link_class) < CLASSES), ("%t: *** %s: flit of unknown class %0d", $time, INSTANCE_ID, link_class))
    `UNUSED_PARAM (INSTANCE_ID)

endmodule
