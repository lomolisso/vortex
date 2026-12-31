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

// Link beats per lane since reset. Beats times the width of a beat are the
// bytes a link carried; what is missing to one per link cycle, its idle cycles.
module VX_noc_meter #(
    parameter LANES = 1,
    parameter CTRW  = 32
) (
    input  wire                       clk,
    input  wire                       reset,
    input  wire [LANES-1:0]           busy,
    output wire [LANES-1:0][CTRW-1:0] beats
);
    for (genvar l = 0; l < LANES; ++l) begin : g_lane
        reg [CTRW-1:0] beats_r;
        always @(posedge clk) begin
            if (reset) begin
                beats_r <= '0;
            end else begin
                beats_r <= beats_r + CTRW'(busy[l]);
            end
        end
        assign beats[l] = beats_r;
    end

endmodule
