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

// Lane and set of a line in its L2 slice: the low and the upper bits of one function, so that
// neither repeats the other. docs/address_hashing.md says how to add a function.
module VX_hash_l2_set #(
    parameter KIND       = `VX_CFG_HASH_L2_SET,
    parameter LANES      = 1,
    parameter SETS       = 1,
    parameter SLICES     = `VX_CFG_NUM_SLICES, // of the GPU
    parameter LINE_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - 7,
    parameter LANE_WIDTH = `UP(`CLOG2(LANES)),
    parameter SET_WIDTH  = `UP(`CLOG2(SETS))
) (
    input  wire [LINE_WIDTH-1:0] line,
    output wire [LANE_WIDTH-1:0] lane,
    output wire [SET_WIDTH-1:0]  set
);
`include "VX_hash.vh"

    localparam BITS   = `CLOG2(LANES) + `CLOG2(SETS);
    localparam WIDTH  = `UP(BITS);
    localparam DIGITS = `CDIV(LINE_WIDTH, WIDTH);

    // Primitive polynomials over GF(2) by degree, without their leading term
    function automatic logic [11:0] poly(input integer degree);
        case (degree)
        1:       return 12'h001;
        2, 3, 4, 6, 7: return 12'h003;
        5, 11:   return 12'h005;
        8:       return 12'h01d;
        9:       return 12'h011;
        10:      return 12'h009;
        default: return 12'h053;
        endcase
    endfunction

    // The line bits whose XOR is bit `b` of the remainder
    function automatic logic [LINE_WIDTH-1:0] residue_mask(input integer b);
        logic [LINE_WIDTH-1:0] mask;
        logic [11:0] r;
        r = 12'd1;
        for (integer i = 0; i < LINE_WIDTH; ++i) begin
            mask[i] = 1'(r >> b);
            r = (r[WIDTH-1] ? poly(WIDTH) : 12'd0) ^ ((r << 1) & 12'((1 << WIDTH) - 1));
        end
        return mask;
    endfunction

    `UNUSED_VAR (line)

    logic [WIDTH-1:0] index;
    `UNUSED_VAR (index)
    if (BITS == 0) begin : g_one
        assign index = '0;
    end else if (KIND == 0) begin : g_low
        // A slice number made of low bits is the same for all lines of a slice.
        assign index = WIDTH'(line >> `CLOG2(SLICES));
    end else if (KIND == 1) begin : g_residue
        if (BITS > 12) begin : g_refuse
            `ELAB_REFUSE (hash_l2_set_no_polynomial, ("VX_CFG_HASH_L2_SET=1 has no polynomial of degree %0d", BITS))
        end
        for (genvar i = 0; i < WIDTH; ++i) begin : g_bit
            assign index[i] = ^(line & residue_mask(i));
        end
    end else if (KIND == 2) begin : g_sum
        wire [DIGITS*WIDTH-1:0] digits = (DIGITS*WIDTH)'(line);
        always_comb begin
            index = '0;
            for (integer i = 0; i < DIGITS; ++i) begin
                index = index + digits[i * WIDTH +: WIDTH];
            end
        end
    end else begin : g_unknown
        `ELAB_REFUSE (hash_l2_set_unknown, ("unknown VX_CFG_HASH_L2_SET: %0d", KIND))
        assign index = '0;
    end

    if (LANES == 1) begin : g_no_lane
        assign lane = '0;
    end else begin : g_lane
        assign lane = index[LANE_WIDTH-1:0];
    end
    if (SETS == 1) begin : g_no_set
        assign set = '0;
    end else begin : g_set
        assign set = index[`CLOG2(LANES) +: SET_WIDTH];
    end

endmodule
