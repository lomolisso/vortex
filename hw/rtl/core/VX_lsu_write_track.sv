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

// The writes between their retirement and their exit from one LSU block's
// request queue, by warp. They leave in order, so each needs its warp id only.
module VX_lsu_write_track import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter DEPTH = 8     // writes the stages in between can hold
) (
    input wire                          clk,
    input wire                          reset,
    input wire                          enter,
    input wire [NW_WIDTH-1:0]           wid,
    input wire                          leave,
    output wire [`VX_CFG_NUM_WARPS-1:0] drained
);
    `UNUSED_SPARAM (INSTANCE_ID)
    localparam PTR_W = `LOG2UP(DEPTH);

    reg [DEPTH-1:0]               held;
    reg [DEPTH-1:0][NW_WIDTH-1:0] held_wid;
    reg [PTR_W-1:0]               head, tail;

    always @(posedge clk) begin
        if (reset) begin
            held <= '0;
            head <= '0;
            tail <= '0;
        end else begin
            if (leave) begin
                held[head] <= 1'b0;
                head <= (head == PTR_W'(DEPTH-1)) ? '0 : (head + PTR_W'(1));
            end
            if (enter) begin
                held[tail] <= 1'b1;
                tail <= (tail == PTR_W'(DEPTH-1)) ? '0 : (tail + PTR_W'(1));
            end
        end
        if (enter) begin
            held_wid[tail] <= wid;
        end
    end

    for (genvar w = 0; w < `VX_CFG_NUM_WARPS; ++w) begin : g_drained
        wire [DEPTH-1:0] match;
        for (genvar i = 0; i < DEPTH; ++i) begin : g_match
            assign match[i] = held[i] && (held_wid[i] == NW_WIDTH'(w));
        end
        assign drained[w] = ~(| match);
    end

    `RUNTIME_ASSERT (reset || ~enter || ~held[tail], ("%t: %s more writes than the LSU holds", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (reset || ~leave || held[head], ("%t: %s a write leaves that never entered", $time, INSTANCE_ID))

endmodule
