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

// Pushes whose receivers fill their bytes with a constant, as past the edge of
// an array: they read no line, so they wait here for an output and need neither
// a lane nor memory. They keep no order with other requests. One entry is given
// out per cycle.
module VX_l2_blank import VX_noc_pkg::*, VX_l2_pkg::*; (
    input  wire                         clk,
    input  wire                         reset,
    input  noc_node_t                   self,

    // the flits at the inputs
    input  wire                         first_side,     // served before the other
    input  wire [1:0]                   valid,
    input  noc_req_flit_t [1:0]         flit,
    input  wire [1:0]                   tail,
    output wire [1:0]                   take,

    output wire [1:0][L2_BLANKS-1:0]    answer_valid,   // of each side
    output l2_blank_t [L2_BLANKS-1:0]   answer,
    input  wire [1:0][L2_BLANKS-1:0]    answer_taken
);
    reg        [L2_BLANKS-1:0] used;
    l2_blank_t [L2_BLANKS-1:0] entries;
    reg        [L2_BLANKW-1:0] in;                      // the next one to give out

    wire open = ~used[in];
    assign take[0] = valid[0] && open && (~first_side || ~valid[1]);
    assign take[1] = valid[1] && open && (first_side || ~valid[0]);

    l2_blank_t [1:0] entry_n;
    for (genvar i = 0; i < 2; ++i) begin : g_sides
        assign entry_n[i].push  = flit[i].data[$bits(noc_push_t)-1:0];
        assign entry_n[i].tag   = flit[i].hdr.tag;
        assign entry_n[i].smask = flit[i].hdr.smask;
    `ifdef SIMULATION
        assign entry_n[i].trace = flit[i].trace;
    `endif
        `RUNTIME_ASSERT(~valid[i] || tail[i], ("a push of a fill value has one flit"))
    end
    `UNUSED_VAR (flit)
    `UNUSED_VAR (tail)
    `UNUSED_VAR (self)

    for (genvar e = 0; e < L2_BLANKS; ++e) begin : g_entries
        wire begins = (| take) && (in == L2_BLANKW'(e));
        always @(posedge clk) begin
            if (begins) begin
                entries[e] <= entry_n[take[1]];
            end
            if (reset) begin
                used[e] <= 1'b0;
            end else begin
                used[e] <= begins || (used[e] && ~answer_taken[0][e] && ~answer_taken[1][e]);
            end
        end
        wire away = (entries[e].push.group.part != self.part);
        assign answer_valid[L2_XBAR][e] = used[e] && ~away;
        assign answer_valid[L2_LINK][e] = used[e] && away;
    end
    assign answer = entries;

    always @(posedge clk) begin
        if (reset) begin
            in <= '0;
        end else if (| take) begin
            in <= (in == L2_BLANKW'(L2_BLANKS-1)) ? '0 : (in + L2_BLANKW'(1));
        end
    end

endmodule
