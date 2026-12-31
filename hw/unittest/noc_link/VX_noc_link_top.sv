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

// One VX_link per configuration of link_cases.h, all driven at once. A flit's
// payload is a pattern of a 32-bit seed over its whole width; out_ok says that
// all of it arrived. REFUSE builds one link that must not elaborate.
`ifndef LINK_OUT_REG
`define LINK_OUT_REG 0
`endif
module VX_noc_link_top #(
    parameter REFUSE = 0,

    localparam NUM_CASES = 34,
    localparam NUM_CLS   = 4,
    localparam NUM_SET   = 14
) (
    input  wire                                    clk,
    input  wire                                    reset,

    output wire [NUM_CASES-1:0][NUM_SET-1:0][15:0] settings,

    input  wire [NUM_CASES-1:0][NUM_CLS-1:0]       in_valid,
    input  wire [NUM_CASES-1:0][NUM_CLS-1:0]       in_head,
    input  wire [NUM_CASES-1:0][NUM_CLS-1:0]       in_tail,
    input  wire [NUM_CASES-1:0][NUM_CLS-1:0][31:0] in_seed,
    output wire [NUM_CASES-1:0][NUM_CLS-1:0]       in_ready,
    output wire [NUM_CASES-1:0]                    empty,

    output wire [NUM_CASES-1:0][NUM_CLS-1:0]       out_valid,
    output wire [NUM_CASES-1:0][NUM_CLS-1:0]       out_head,
    output wire [NUM_CASES-1:0][NUM_CLS-1:0]       out_tail,
    output wire [NUM_CASES-1:0][NUM_CLS-1:0][31:0] out_seed,
    output wire [NUM_CASES-1:0][NUM_CLS-1:0]       out_ok,
    input  wire [NUM_CASES-1:0][NUM_CLS-1:0]       out_ready
);
    typedef logic [15:0] num_t;

    function automatic logic [NUM_SET-1:0][15:0] row(
        input num_t classes, input num_t ser, input num_t clk_div, input num_t clk_mul, input num_t stages, input num_t dataw,
        input num_t c0, input num_t c1, input num_t c2, input num_t c3, input num_t l0, input num_t l1, input num_t l2, input num_t l3
    );
        row = {l3, l2, l1, l0, c3, c2, c1, c0, dataw, stages, clk_mul, clk_div, ser, classes};
    endfunction

    // the first row is configuration 0, so the highest element
    localparam [NUM_CASES-1:0][NUM_SET-1:0][15:0] CASES = {
        row(2, 1, 1, 1, 0,  433,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 1, 1, 1, 1,  433,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 1, 1, 1, 3,  433,  16, 16, 0, 0,  5, 5, 0, 0),
        row(2, 1, 1, 1, 7,  433,  32, 32, 0, 0,  5, 5, 0, 0),
        row(2, 2, 1, 1, 0,  433,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 2, 1, 1, 1,  433,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 2, 1, 1, 3,  433,  16, 16, 0, 0,  5, 5, 0, 0),
        row(2, 2, 1, 1, 7,  433,  16, 16, 0, 0,  5, 5, 0, 0),
        row(2, 4, 1, 1, 0,  433,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 4, 1, 1, 1,  433,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 4, 1, 1, 3,  433,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 4, 1, 1, 7,  433,  16, 16, 0, 0,  5, 5, 0, 0),
        row(1, 1, 1, 1, 1, 1172,  4, 0, 0, 0,  1, 0, 0, 0),
        row(1, 2, 1, 1, 7, 1172,  16, 0, 0, 0,  1, 0, 0, 0),
        row(1, 4, 1, 1, 3, 1172,  4, 0, 0, 0,  1, 0, 0, 0),
        row(1, 1, 1, 1, 3,   64,  4, 0, 0, 0,  1, 0, 0, 0),
        row(1, 2, 1, 1, 1,   64,  1, 0, 0, 0,  1, 0, 0, 0),
        row(1, 1, 4, 1, 7,   64,  8, 0, 0, 0,  1, 0, 0, 0),
        row(2, 1, 2, 1, 1,   64,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 2, 2, 1, 3,   64,  16, 16, 0, 0,  5, 5, 0, 0),
        row(2, 1, 4, 1, 7,   64,  32, 32, 0, 0,  5, 5, 0, 0),
        row(2, 2, 1, 2, 2,   65,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 4, 1, 4, 4,   65,  8, 8, 0, 0,  5, 5, 0, 0),
        row(2, 4, 1, 2, 6,   65,  16, 16, 0, 0,  5, 5, 0, 0),
        row(3, 1, 1, 1, 1,   64,  8, 4, 4, 0,  5, 1, 1, 0),
        row(4, 2, 1, 1, 3,   64,  16, 8, 8, 8,  5, 4, 1, 1),
        row(1, 1, 1, 1, 7,   64,  8, 0, 0, 0,  5, 0, 0, 0),
        row(1, 1, 1, 1, 2,   64,  4, 0, 0, 0,  1, 0, 0, 0),
        row(1, 2, 1, 1, 5,   64,  4, 0, 0, 0,  1, 0, 0, 0),
        row(1, 4, 1, 1, 1,   64,  1, 0, 0, 0,  1, 0, 0, 0),
        row(1, 2, 2, 1, 3,   64,  2, 0, 0, 0,  1, 0, 0, 0),
        row(1, 2, 1, 2, 4,   64,  2, 0, 0, 0,  1, 0, 0, 0),
        row(1, 2, 4, 1, 1,   64,  1, 0, 0, 0,  1, 0, 0, 0),
        row(1, 1, 3, 1, 1,   64,  1, 0, 0, 0,  1, 0, 0, 0)
    };

    function automatic logic [NUM_CLS-1:0][15:0] per_class(input int i, input int from);
        for (integer c = 0; c < NUM_CLS; ++c) begin
            per_class[c] = CASES[NUM_CASES-1-i][from + c];
        end
    endfunction

    for (genvar i = 0; i < NUM_CASES; ++i) begin : g_case
        localparam CLASSES = 32'(CASES[NUM_CASES-1-i][0]);
        localparam DATAW   = 32'(CASES[NUM_CASES-1-i][5]);

        function automatic logic [DATAW-1:0] payload(input logic [31:0] seed);
            for (integer b = 0; b < DATAW; ++b) begin
                payload[b] = seed[b % 32] ^ (^((b / 32) & (32'h9e3779b9 >> (b % 32))));
            end
        endfunction

        for (genvar s = 0; s < NUM_SET; ++s) begin : g_setting
            assign settings[i][s] = CASES[NUM_CASES-1-i][s];
        end

        wire [CLASSES-1:0][DATAW-1:0] in_data, out_data;
        for (genvar c = 0; c < NUM_CLS; ++c) begin : g_class
            if (c < CLASSES) begin : g_used
                assign in_data[c]     = payload(in_seed[i][c]);
                assign out_seed[i][c] = out_data[c][31:0];
                assign out_ok[i][c]   = (out_data[c] == payload(out_data[c][31:0]));
            end else begin : g_unused
                assign in_ready[i][c]  = 1'b0;
                assign out_valid[i][c] = 1'b0;
                assign out_head[i][c]  = 1'b0;
                assign out_tail[i][c]  = 1'b0;
                assign out_seed[i][c]  = '0;
                assign out_ok[i][c]    = 1'b0;
                `UNUSED_VAR ({in_valid[i][c], in_head[i][c], in_tail[i][c], in_seed[i][c], out_ready[i][c]})
            end
        end

        VX_link #(
            .INSTANCE_ID ($sformatf("link%0d", i)),
            .DATAW   (DATAW),
            .CLASSES (CLASSES),
            .SER     (32'(CASES[NUM_CASES-1-i][1])),
            .CLK_DIV (32'(CASES[NUM_CASES-1-i][2])),
            .CLK_MUL (32'(CASES[NUM_CASES-1-i][3])),
            .STAGES  (32'(CASES[NUM_CASES-1-i][4])),
            .CREDITS ((CLASSES * 16)'(per_class(i, 6))),
            .MAX_LEN ((CLASSES * 16)'(per_class(i, 10))),
            .OUT_REG (`LINK_OUT_REG)
        ) link (
            .clk       (clk),
            .reset     (reset),
            .in_valid  (in_valid[i][CLASSES-1:0]),
            .in_head   (in_head[i][CLASSES-1:0]),
            .in_tail   (in_tail[i][CLASSES-1:0]),
            .in_data   (in_data),
            .in_ready  (in_ready[i][CLASSES-1:0]),
            .empty     (empty[i]),
            .out_valid (out_valid[i][CLASSES-1:0]),
            .out_head  (out_head[i][CLASSES-1:0]),
            .out_tail  (out_tail[i][CLASSES-1:0]),
            .out_data  (out_data),
            .out_ready (out_ready[i][CLASSES-1:0])
        );
    end

    if (REFUSE != 0) begin : g_refuse
        VX_link #(
            .INSTANCE_ID ("refused"),
            .DATAW   (8),
            .CLK_MUL ((REFUSE == 2) ? 2 : 1),
            .SER     ((REFUSE == 2) ? 3 : 1),
            .CREDITS ((REFUSE == 1) ? 16'd4 : 16'd6),
            .MAX_LEN (16'd5)
        ) link (
            .clk       (clk),
            .reset     (reset),
            .in_valid  (1'b0),
            .in_head   (1'b0),
            .in_tail   (1'b0),
            .in_data   (8'd0),
            `UNUSED_PIN (in_ready),
            `UNUSED_PIN (empty),
            `UNUSED_PIN (out_valid),
            `UNUSED_PIN (out_head),
            `UNUSED_PIN (out_tail),
            `UNUSED_PIN (out_data),
            .out_ready (1'b0)
        );
    end

endmodule
