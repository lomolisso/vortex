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

// Set hash: the lane and the set of a line, two remainders of the line address
// as a polynomial over GF(2). Any run of address bits as long as a remainder
// is spread evenly by it, wherever the slice number was taken out, so arrays
// and power-of-two strides fill all lanes and sets. sw/common/l2_set.h is the
// C++ form.
module VX_l2_set import VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter LANES = 4,
    parameter SETS  = 128,      // of one lane
    parameter LANEW = `LOG2UP(LANES),
    parameter SETW  = `LOG2UP(SETS)
) (
    input  wire [NOC_ADDR_WIDTH-1:0] line,
    output wire [LANEW-1:0]          lane,
    output wire [SETW-1:0]           set
);
    // equal degrees would give lane and set the same remainder
    `STATIC_ASSERT(`IS_POW2(LANES) && `IS_POW2(SETS) && (`CLOG2(LANES) < `CLOG2(SETS)), ("invalid parameter"))

    for (genvar b = 0; b < SETW; ++b) begin : g_set
        wire [NOC_ADDR_WIDTH-1:0] used;
        for (genvar i = 0; i < NOC_ADDR_WIDTH; ++i) begin : g_bits
            localparam [15:0] R = l2_residue(i, SETW);
            assign used[i] = line[i] && R[b];
        end
        assign set[b] = ^used;
    end

    if (LANES == 1) begin : g_one_lane
        assign lane = '0;
    end else begin : g_lanes
        for (genvar b = 0; b < LANEW; ++b) begin : g_lane
            wire [NOC_ADDR_WIDTH-1:0] used;
            for (genvar i = 0; i < NOC_ADDR_WIDTH; ++i) begin : g_bits
                localparam [15:0] R = l2_residue(i, LANEW);
                assign used[i] = line[i] && R[b];
            end
            assign lane[b] = ^used;
        end
    end

endmodule
