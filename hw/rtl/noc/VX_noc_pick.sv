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

// Round robin over N requests. The pointer moves past a pick only when it was
// used.
module VX_noc_pick #(
    parameter N = 1
) (
    input  wire         clk,
    input  wire         reset,
    input  wire [N-1:0] requests,
    input  wire         used,
    output wire [N-1:0] pick        // one-hot, or zero
);
    if (N == 1) begin : g_one
        `UNUSED_VAR ({clk, reset, used})
        assign pick = requests;
    end else begin : g_many
        reg  [N-1:0] behind_r;
        wire [N-1:0] after;

        VX_noc_search #(
            .N (N)
        ) search (
            .requests (requests),
            .behind   (behind_r),
            .pick     (pick),
            .after    (after)
        );

        always @(posedge clk) begin
            if (reset) begin
                behind_r <= '1;
            end else if (used) begin
                behind_r <= after;
            end
        end
    end

endmodule
