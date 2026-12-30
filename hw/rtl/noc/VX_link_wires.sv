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

// The wires of a link: flops on the link clock, which nothing can stall.
module VX_link_wires #(
    parameter DATAW   = 1,
    parameter CLASSES = 1,
    parameter CLK_DIV = 1,
    parameter CLK_MUL = 1,
    parameter STAGES  = 0
) (
    input  wire               clk,
    input  wire               reset,

    input  wire               in_valid,
    input  wire [DATAW-1:0]   in_data,
    output wire               out_valid,
    output wire [DATAW-1:0]   out_data,

    // Credits travel the other way.
    input  wire [CLASSES-1:0] in_credit,
    output wire [CLASSES-1:0] out_credit
);
    // CLK_MUL flops of a fast link pass in one core cycle.
    localparam DEPTH = STAGES / CLK_MUL;

    if (DEPTH != 0) begin : g_stages
        wire last;
        VX_link_phase #(
            .CLK_DIV (CLK_DIV)
        ) phase (
            .clk    (clk),
            .reset  (reset),
            `UNUSED_PIN (first),
            .last   (last)
        );

        reg [DEPTH-1:0]              valid_r;
        reg [DEPTH-1:0][DATAW-1:0]   data_r;
        reg [DEPTH-1:0][CLASSES-1:0] credit_r;

        for (genvar i = 0; i < DEPTH; ++i) begin : g_stage
            always @(posedge clk) begin
                if (reset) begin
                    valid_r[i]  <= 1'b0;
                    credit_r[i] <= '0;
                end else if (last) begin
                    valid_r[i]  <= (i == 0) ? in_valid : valid_r[`MAX(i, 1) - 1];
                    credit_r[i] <= (i == 0) ? in_credit : credit_r[`MAX(i, 1) - 1];
                end
                if (last) begin
                    data_r[i] <= (i == 0) ? in_data : data_r[`MAX(i, 1) - 1];
                end
            end
        end

        assign out_valid  = valid_r[DEPTH-1];
        assign out_data   = data_r[DEPTH-1];
        assign out_credit = credit_r[DEPTH-1];
    end else begin : g_direct
        `UNUSED_PARAM (CLK_DIV)
        `UNUSED_VAR ({clk, reset})
        assign out_valid  = in_valid;
        assign out_data   = in_data;
        assign out_credit = in_credit;
    end

endmodule
