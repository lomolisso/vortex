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

// One end's view of a slow link clock: first and last mark the core cycles in
// which a link cycle begins and ends. Every end counts from the same reset, so
// ends on different dies agree without a wire between them.
module VX_link_phase #(
    parameter CLK_DIV = 1
) (
    input  wire clk,
    input  wire reset,
    output wire first,
    output wire last
);
    if (CLK_DIV > 1) begin : g_count
        reg [`CLOG2(CLK_DIV)-1:0] count_r;
        always @(posedge clk) begin
            if (reset || last) begin
                count_r <= '0;
            end else begin
                count_r <= count_r + 1'b1;
            end
        end
        assign first = (count_r == '0);
        assign last  = (count_r == `CLOG2(CLK_DIV)'(CLK_DIV - 1));
    end else begin : g_core_clock
        `UNUSED_VAR ({clk, reset})
        assign first = 1'b1;
        assign last  = 1'b1;
    end
endmodule
