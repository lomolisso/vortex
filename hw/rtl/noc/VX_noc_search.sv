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

// Round robin search without its pointer: the first request among those of
// `behind`, or else the first of all. Prefix networks instead of a pointer to
// decode, both rounds side by side: depth grows with log N.
module VX_noc_search #(
    parameter N = 1
) (
    input  wire [N-1:0] requests,
    input  wire [N-1:0] behind,     // not yet passed in this round
    output wire [N-1:0] pick,       // one-hot, or zero
    output wire [N-1:0] after       // `behind` once the pick was used
);
    // A bit and all bits above it.
    function automatic logic [N-1:0] upwards(input logic [N-1:0] x);
        logic [N-1:0] y;
        y = x;
        for (integer k = 1; k < N; k = k * 2) begin
            y |= y << k;
        end
        return y;
    endfunction

    wire [N-1:0] in_behind    = requests & behind;
    wire [N-1:0] after_behind = upwards(in_behind) << 1;
    wire [N-1:0] after_any    = upwards(requests)  << 1;
    wire         again        = ~(| in_behind);

    assign pick  = again ? (requests & ~after_any) : (in_behind & ~after_behind);
    assign after = again ? after_any : after_behind;

endmodule
