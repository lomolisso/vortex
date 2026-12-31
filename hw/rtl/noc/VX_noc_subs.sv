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

// The queues of one switch input for one output, when the destinations behind that
// output share a far buffer: which of them is next, round robin, among those that
// hold a packet and may start one for their destination now (VX_noc_share). The
// allocator sees one queue. The choice is made a cycle ahead, for both outcomes of
// the grant, as in VX_noc_alloc.
module VX_noc_subs #(
    parameter SUBS = 1
) (
    input  wire            clk,
    input  wire            reset,

    // next cycle, see VX_noc_damq
    input  wire [SUBS-1:0] ready_stay,
    input  wire [SUBS-1:0] ready_less,
    input  wire [SUBS-1:0] tails,
    input  wire [SUBS-1:0] may,

    output wire            any_stay,
    output wire            any_less,
    output wire            tail,
    input  wire            pop,
    output wire [SUBS-1:0] pops
);
    reg [SUBS-1:0] sub_r;       // stays while its packet is open
    reg [SUBS-1:0] behind_r;
    reg            open_r;

    wire [SUBS-1:0] may_stay = ready_stay & may;
    wire [SUBS-1:0] may_less = ((sub_r & ready_less) | (~sub_r & ready_stay)) & may;

    // The queues above the one in use.
    wire [SUBS-1:0] behind_less;
    for (genvar s = 0; s < SUBS; ++s) begin : g_behind
        if (s == 0) begin : g_first
            assign behind_less[s] = 1'b0;
        end else begin : g_rest
            assign behind_less[s] = (| sub_r[s-1:0]);
        end
    end

    wire [SUBS-1:0] pick_stay, pick_less;
    VX_noc_search #(
        .N (SUBS)
    ) search_stay (
        .requests   (may_stay),
        .behind     (behind_r),
        .pick       (pick_stay),
        `UNUSED_PIN (after)
    );
    VX_noc_search #(
        .N (SUBS)
    ) search_less (
        .requests   (may_less),
        .behind     (behind_less),
        .pick       (pick_less),
        `UNUSED_PIN (after)
    );

    assign tail     = (| (sub_r & tails));
    assign any_stay = open_r || (| may_stay);
    assign any_less = (| may_less);
    assign pops     = sub_r & {SUBS{pop}};

    always @(posedge clk) begin
        if (reset) begin
            sub_r    <= '0;
            behind_r <= '1;
            open_r   <= 1'b0;
        end else if (pop) begin
            open_r <= ~tail;
            if (tail) begin
                sub_r    <= pick_less;
                behind_r <= behind_less;
            end
        end else if (~open_r) begin
            sub_r <= pick_stay;
        end
    end

    `RUNTIME_ASSERT(reset || ~pop || (| sub_r), ("%t: *** %m: a grant without a packet", $time))

endmodule
