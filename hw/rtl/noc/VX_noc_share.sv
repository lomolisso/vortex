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

// How the destinations behind a switch output share the CREDITS places at its far
// end: a flit may take one while its destination holds fewer than are free. Alone a
// destination gets half of them, and if it stands still the others keep the rest.
//
// `may` says that for all flits of the longest packet at once: after k of them the
// destination holds k more and k fewer are free. So a packet is decided at its head
// and never waits half sent. `may` is two cycles old when it decides, so a
// destination may pass its share by two flits.
//
// While a destination is wanted by many, its share opens for moments only. An input
// that is busy then would miss every one of them, and an output cannot hold itself
// for that input, or a destination that stands still would hold up the others. So
// the inputs go in rounds, for each destination on its own: when a flit for it goes,
// the other inputs that wait for it make the next round, and until each of them has
// had its turn no other input may start a packet for it. Meanwhile its share fills
// up again, and packets for the other destinations pass.
module VX_noc_share #(
    parameter SHARERS = 2,
    parameter NUM_IN  = 1,
    parameter CREDITS = 16,
    parameter MAX_LEN = 1,
    parameter SHAREW  = `LOG2UP(SHARERS),
    parameter CRW     = `CLOG2(CREDITS + 1)
) (
    input  wire               clk,
    input  wire               reset,

    input  wire [CRW-1:0]     credits,      // free places
    input  wire [SHARERS-1:0][NUM_IN-1:0] waits,    // a whole packet is there
    input  wire [SHARERS-1:0][NUM_IN-1:0] take,     // one-hot or zero
    input  wire               back,
    input  wire [SHAREW-1:0]  back_from,

    output wire [SHARERS-1:0][NUM_IN-1:0] may       // start a packet
);
    localparam ROOM = 2 * (MAX_LEN - 1);

    `STATIC_ASSERT(CREDITS > ROOM, ("a packet must fit into its destination's share of an empty store"))

    for (genvar s = 0; s < SHARERS; ++s) begin : g_sharer
        reg [CRW-1:0] has_r;
        reg [NUM_IN-1:0] round_r, may_r;
        wire less  = back && (back_from == SHAREW'(s));
        wire taken = (| take[s]);
        wire fits  = ((CRW+1)'(has_r) + (CRW+1)'(ROOM) < (CRW+1)'(credits));
        wire [NUM_IN-1:0] rest = round_r & ~take[s];
        always @(posedge clk) begin
            if (reset) begin
                has_r   <= '0;
                round_r <= '0;
                may_r   <= '1;
            end else begin
                if (taken != less) begin
                    has_r <= less ? (has_r - 1'b1) : (has_r + 1'b1);
                end
                if (taken) begin
                    round_r <= (| rest) ? rest : (waits[s] & ~take[s]);
                end
                may_r <= {NUM_IN{fits}} & (round_r | {NUM_IN{~(| round_r)}});
            end
        end
        assign may[s] = may_r;
        `RUNTIME_ASSERT(reset || ~less || (has_r != '0), ("%t: *** %m: a place back that destination %0d never took", $time, s))
    end

endmodule
