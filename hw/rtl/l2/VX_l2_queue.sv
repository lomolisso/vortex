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
`include "VX_platform.vh"

// A queue in flip-flops with its oldest entries in registers of their own. A
// pop moves these up and leaves the rest where it is, so it may come late.
`TRACING_OFF
module VX_l2_queue #(
    parameter DATAW = 1,
    parameter DEPTH = 8,
    parameter HEADS = 1,
    parameter CNTW  = `CLOG2(DEPTH + 1)
) (
    input  wire                         clk,
    input  wire                         reset,
    input  wire                         push,
    input  wire                         pop,
    input  wire [DATAW-1:0]             data_in,
    output wire [HEADS-1:0][DATAW-1:0]  heads,      // oldest first
    output wire [CNTW-1:0]              size
);

    reg  [HEADS-1:0][DATAW-1:0] heads_r;
    reg  [CNTW-1:0]             size_r;
    wire [DATAW-1:0]            behind;             // the entry after the heads

    if (DEPTH > HEADS) begin : g_ring
        localparam PTRW = `CLOG2(DEPTH);
        `STATIC_ASSERT(`IS_POW2(DEPTH), ("invalid parameter"))

        reg [DEPTH-1:0][DATAW-1:0] ring;
        reg [PTRW-1:0]             put, get;
        always @(posedge clk) begin
            if (push) begin
                ring[put] <= data_in;
                put       <= put + PTRW'(1);
            end
            if (pop) begin
                get <= get + PTRW'(1);
            end
            if (reset) begin
                put <= '0;
                get <= PTRW'(HEADS);
            end
        end
        assign behind = ring[get];
    end else begin : g_heads_only
        assign behind = '0;
    end

    for (genvar i = 0; i < HEADS; ++i) begin : g_heads
        wire [DATAW-1:0] next = (i + 1 < HEADS) ? heads_r[(i + 1) % HEADS] : behind;
        wire more;                                      // an entry behind this one
        if (i + 1 < DEPTH) begin : g_more
            assign more = (32'(size_r) > i + 1);
        end else begin : g_last
            assign more = 1'b0;
        end
        always @(posedge clk) begin
            if (pop && more) begin
                heads_r[i] <= next;
            end else if (push && (pop || (32'(size_r) <= i))) begin
                heads_r[i] <= data_in;
            end
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            size_r <= '0;
        end else if (push != pop) begin
            size_r <= push ? (size_r + CNTW'(1)) : (size_r - CNTW'(1));
        end
        `ASSERT(reset || ~pop || (size_r != '0), ("%t: *** %m pop from an empty queue", $time));
        `ASSERT(reset || ~push || pop || (32'(size_r) < DEPTH), ("%t: *** %m push into a full queue", $time));
    end

    assign heads = heads_r;
    assign size  = size_r;

endmodule
`TRACING_ON
