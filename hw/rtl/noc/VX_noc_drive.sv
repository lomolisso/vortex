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

// The sending end of a switch output: a register on the wires, and in front of a
// link that takes several cycles per flit a place for the one flit that may
// follow (VX_noc_alloc sends no more). Credits are the allocator's.
module VX_noc_drive #(
    parameter DATAW   = 1,
    parameter SER     = 1,
    parameter CLK_DIV = 1,
    parameter CLK_MUL = 1,
    parameter BEATS   = SER / CLK_MUL,
    parameter BEATW   = `CDIV(DATAW, SER) * CLK_MUL
) (
    input  wire             clk,
    input  wire             reset,

    input  wire             in_valid,
    input  wire             in_tail,
    input  wire [DATAW-1:0] in_data,

    output wire             link_valid,
    output wire             link_head,
    output wire             link_tail,
    output wire [BEATW-1:0] link_data
);
    localparam T = BEATS * CLK_DIV;

    reg valid_r, head_r, tail_r;
    reg [BEATS-1:0][BEATW-1:0] data_r;

    wire             load;          // the wires take a flit in the next cycle
    wire             next_valid, next_tail;

    if (T > 1) begin : g_slow_link
        localparam CW = `CLOG2(T);
        reg             wait_valid_r, wait_tail_r;
        reg [DATAW-1:0] wait_data_r;
        reg [CW-1:0]    left_r;         // cycles of the flit on the wires

        wire [DATAW-1:0] next_data;
        wire last;
        VX_link_phase #(
            .CLK_DIV (CLK_DIV)
        ) phase (
            .clk   (clk),
            .reset (reset),
            `UNUSED_PIN (first),
            .last  (last)
        );

        assign load       = last && (~valid_r || (left_r == '0));
        assign next_valid = wait_valid_r || in_valid;
        assign next_tail  = wait_valid_r ? wait_tail_r : in_tail;
        assign next_data  = wait_valid_r ? wait_data_r : in_data;

        always @(posedge clk) begin
            if (reset) begin
                wait_valid_r <= 1'b0;
            end else begin
                wait_valid_r <= load ? (wait_valid_r && in_valid) : next_valid;
            end
            if (in_valid) begin
                wait_tail_r <= in_tail;
                wait_data_r <= in_data;
            end
            if (load) begin
                left_r <= CW'(T - 1);
            end else begin
                left_r <= left_r - CW'(valid_r);
            end
            if (load && next_valid) begin
                data_r <= (BEATS * BEATW)'(next_data);
            end else if (last) begin
                data_r <= data_r >> BEATW;
            end
        end
        `RUNTIME_ASSERT(reset || ~(in_valid && wait_valid_r && ~load), ("%t: *** %m: a flit too many", $time))
    end else begin : g_fast_link
        assign load       = 1'b1;
        assign next_valid = in_valid;
        assign next_tail  = in_tail;
        always @(posedge clk) begin
            if (in_valid) begin
                data_r <= (BEATS * BEATW)'(in_data);
            end
        end
    end

    // The first flit of a packet follows the last one of another.
    reg inside_r;
    always @(posedge clk) begin
        if (reset) begin
            valid_r  <= 1'b0;
            inside_r <= 1'b0;
        end else if (load) begin
            valid_r <= next_valid;
            if (next_valid) begin
                inside_r <= ~next_tail;
            end
        end
        if (load && next_valid) begin
            head_r <= ~inside_r;
            tail_r <= next_tail;
        end
    end

    assign link_valid = valid_r;
    assign link_head  = head_r;
    assign link_tail  = tail_r;
    assign link_data  = data_r[0];

endmodule
