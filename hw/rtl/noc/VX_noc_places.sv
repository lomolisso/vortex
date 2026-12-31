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

// Who may take one of PLACES places beyond a switch output, for the answer to a packet:
// a group of inputs while it holds fewer than are free, for a push only while its pushes
// are also fewer than half of the free ones. A group alone gets half of the places, its
// pushes a third, and when few are left, the groups that hold least come first.
//
// `fits_*` is two cycles old when it decides, and the output sends one flit per cycle, so
// it leaves room for two takes it has not seen: no place is given out twice.
module VX_noc_places #(
    parameter NUM_IN = 1,
    parameter GROUPS = 1,               // of neighbouring inputs
    parameter PLACES = 16,
    parameter GROUPW = `LOG2UP(GROUPS)
) (
    input  wire              clk,
    input  wire              reset,

    input  wire [NUM_IN-1:0] take,      // one-hot or zero
    input  wire [NUM_IN-1:0] take_push, // it is for a push
    input  wire              back,
    input  wire [GROUPW-1:0] back_group,
    input  wire              back_push,

    output wire [GROUPS-1:0] fits_answer,
    output wire [GROUPS-1:0] fits_push,
    output wire              none       // no place is taken
);
    localparam CNTW = `CLOG2(PLACES + 1);
    localparam OWN  = NUM_IN / GROUPS;

    `STATIC_ASSERT(PLACES >= 4, ("a group needs three free places to take one"))

    reg [CNTW-1:0] free_r;
    wire taken = (| take);
    always @(posedge clk) begin
        if (reset) begin
            free_r <= CNTW'(PLACES);
        end else if (taken != back) begin
            free_r <= back ? (free_r + 1'b1) : (free_r - 1'b1);
        end
    end
    assign none = (free_r == CNTW'(PLACES));

    for (genvar g = 0; g < GROUPS; ++g) begin : g_group
        reg [CNTW-1:0] held_r, pushes_r;
        reg            answer_r, push_r;
        wire more      = (| take[g * OWN +: OWN]);
        wire more_push = (| take_push[g * OWN +: OWN]);
        wire less      = back && (back_group == GROUPW'(g));
        wire less_push = less && back_push;
        wire any       = ((CNTW+1)'(held_r) + (CNTW+1)'(2) < (CNTW+1)'(free_r));
        always @(posedge clk) begin
            if (reset) begin
                held_r   <= '0;
                pushes_r <= '0;
                answer_r <= 1'b1;
                push_r   <= 1'b1;
            end else begin
                if (more != less) begin
                    held_r <= less ? (held_r - 1'b1) : (held_r + 1'b1);
                end
                if (more_push != less_push) begin
                    pushes_r <= less_push ? (pushes_r - 1'b1) : (pushes_r + 1'b1);
                end
                answer_r <= any;
                push_r   <= any && ({pushes_r, 1'b0} < (CNTW+1)'(free_r));
            end
        end
        assign fits_answer[g] = answer_r;
        assign fits_push[g]   = push_r;
        `RUNTIME_ASSERT(reset || ~less || (held_r != '0), ("%t: *** %m: group %0d gives back a place it does not hold", $time, g))
        `RUNTIME_ASSERT(reset || ~less_push || (pushes_r != '0), ("%t: *** %m: group %0d gives back a push it did not send", $time, g))
    end

    `RUNTIME_ASSERT(reset || ~taken || (free_r != '0), ("%t: *** %m: no place left", $time))
    `RUNTIME_ASSERT(reset || ~back || (32'(back_group) < GROUPS), ("%t: *** %m: no group %0d", $time, back_group))

endmodule
