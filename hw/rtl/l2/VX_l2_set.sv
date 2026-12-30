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

// Lane and set of a line. This file and its C++ form sw/common/l2_set.h are the
// only ones that know how they are made; the tags keep the whole line address,
// so any function of it will do that fits in the cycle in front of the lanes.
module VX_l2_set import VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter LANES = 4,
    parameter SETS  = 128,      // of one lane
    // 0: low bits of the line's number within its slice, for a slice number
    //    made of low bits. Strides leave sets empty.
    // 1: remainder of the line address as a polynomial over GF(2). Any run of
    //    address bits as long as the remainder is spread evenly by it, wherever
    //    the slice number was taken out, so arrays and power-of-two strides
    //    fill all lanes and sets.
    parameter FUNC  = `VX_CFG_HASH_L2_SET,
    parameter LANEW = `LOG2UP(LANES),
    parameter SETW  = `LOG2UP(SETS)
) (
    input  wire [NOC_ADDR_WIDTH-1:0] line,
    output wire [LANEW-1:0]          lane,
    output wire [SETW-1:0]           set
);
    localparam LANE_BITS = `CLOG2(LANES);
    localparam BITS      = LANE_BITS + `CLOG2(SETS);

    `STATIC_ASSERT(`IS_POW2(LANES) && `IS_POW2(SETS) && (SETS > 1) && (BITS <= 12), ("invalid parameter"))

    wire [BITS-1:0] place;

    if (FUNC == 0) begin : g_low_bits
        localparam SLICE_BITS = `CLOG2(NOC_PARTITIONS * NOC_PART_SLICES);
        assign place = BITS'(line >> SLICE_BITS);
        `UNUSED_VAR (line)
    end else if (FUNC == 1) begin : g_remainder
        for (genvar b = 0; b < BITS; ++b) begin : g_place
            wire [NOC_ADDR_WIDTH-1:0] used;
            for (genvar i = 0; i < NOC_ADDR_WIDTH; ++i) begin : g_bits
                localparam [15:0] R = residue(i, BITS);
                assign used[i] = line[i] && R[b];
            end
            assign place[b] = ^used;
        end
    end else begin : g_unknown
        VX_l2_set_has_no_function_of_this_number refused ();
        assign place = '0;
        `UNUSED_VAR (line)
    end

    assign set = place[BITS-1:LANE_BITS];
    if (LANES == 1) begin : g_one_lane
        assign lane = '0;
    end else begin : g_lanes
        assign lane = place[LANE_BITS-1:0];
    end

    // Primitive polynomials over GF(2) without their leading term, one per degree.
    function automatic logic [15:0] polynomial(input integer degree);
        case (degree)
            1:  return 16'h0001;
            2:  return 16'h0003;
            3:  return 16'h0003;
            4:  return 16'h0003;
            5:  return 16'h0005;
            6:  return 16'h0003;
            7:  return 16'h0003;
            8:  return 16'h001d;
            9:  return 16'h0011;
            10: return 16'h0009;
            11: return 16'h0005;
            12: return 16'h0053;
            default: return 16'h0000;
        endcase
    endfunction

    // x^n modulo the polynomial of this degree
    function automatic logic [15:0] residue(input integer n, input integer degree);
        logic [15:0] r;
        logic out;
        r = 16'd1;
        for (integer i = 0; i < n; ++i) begin
            out = r[(degree - 1) & 15];
            r   = (r << 1) & ((16'd1 << degree) - 16'd1);
            if (out) begin
                r ^= polynomial(degree);
            end
        end
        return r;
    endfunction

endmodule
