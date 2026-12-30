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
//
// Derived from addRecFN.v of the Berkeley HardFloat IEEE Floating-Point
// Arithmetic Package, Release 1, by John R. Hauser, under this notice:
//
// Copyright 2019 The Regents of the University of California.  All rights
// reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//  1. Redistributions of source code must retain the above copyright notice,
//     this list of conditions, and the following disclaimer.
//
//  2. Redistributions in binary form must reproduce the above copyright notice,
//     this list of conditions, and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//  3. Neither the name of the University nor the names of its contributors may
//     be used to endorse or promote products derived from this software without
//     specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS "AS IS", AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE, ARE
// DISCLAIMED.  IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

// VX_config.vh preprocesses to nothing, so with the knob off this file is empty.
`include "VX_config.vh"

`ifdef VX_CFG_EXT_FPAMO_ENABLE
`include "VX_define.vh"

// The sum of two recoded values, not rounded yet, rounding to nearest even in
// mind: HardFloat's addRecFNToRaw bit for bit, with DEPTH registers inside,
// because at f64 width it is by far the longest step of the unit. Before the
// registers the exponents are compared, the addends aligned and, for a
// difference of near values, subtracted in both directions; after them the far
// sum is added up and the near difference is normalised.
module VX_amo_fpu_add #(
    parameter EXPW  = 8,
    parameter SIGW  = 24,   // includes the implicit bit
    parameter DEPTH = 0
) (
    input  wire                   clk,
    input  wire                   reset,
    input  wire [EXPW+SIGW:0]     a,
    input  wire [EXPW+SIGW:0]     b,
    output wire                   invalid,
    output wire                   is_nan,
    output wire                   is_inf,
    output wire                   is_zero,
    output wire                   sign,
    output wire signed [EXPW+1:0] sexp,
    output wire [SIGW+2:0]        sig
);
    localparam DW   = `CLOG2(SIGW);
    localparam ODD  = SIGW % 2;
    localparam NEAR = (SIGW + 3) / 2;       // pairs of bits of the near difference
    localparam FAR  = (SIGW + 5) / 4;       // groups of four bits of the smaller addend

    // Operands

    wire            sign_a, sign_b;
    wire [EXPW:0]   exp_a, exp_b;
    wire [SIGW-2:0] fract_a, fract_b;
    assign {sign_a, exp_a, fract_a} = a;
    assign {sign_b, exp_b, fract_b} = b;

    wire special_a = (exp_a[EXPW -: 2] == 2'b11);
    wire special_b = (exp_b[EXPW -: 2] == 2'b11);
    wire nan_a  = special_a && exp_a[EXPW-2];
    wire nan_b  = special_b && exp_b[EXPW-2];
    wire inf_a  = special_a && ~exp_a[EXPW-2];
    wire inf_b  = special_b && ~exp_b[EXPW-2];
    wire zero_a = (exp_a[EXPW -: 3] == 3'b000);
    wire zero_b = (exp_b[EXPW -: 3] == 3'b000);
    wire [SIGW-1:0] sig_a = {~zero_a, fract_a};
    wire [SIGW-1:0] sig_b = {~zero_b, fract_b};

    // Exponents

    wire [EXPW+1:0] a_over_b = {1'b0, exp_a} - {1'b0, exp_b};
    wire [EXPW+1:0] b_over_a = {1'b0, exp_b} - {1'b0, exp_a};
    wire            a_less   = a_over_b[EXPW+1];
    wire [EXPW+1:0] distance = a_less ? b_over_a : a_over_b;
    wire            differ   = (sign_a != sign_b);
    wire            near     = differ && (distance[EXPW+1:1] == '0);
    wire [DW-1:0]   shift    = (| (distance >> DW)) ? '1 : distance[DW-1:0];

    // Near values of opposite signs. The two lowest bits tell -1, 0 and 1 apart.

    wire [SIGW+2:0] near_a = (a_over_b[1:0] == 2'b11) ? {3'b0, sig_a}
                           : a_over_b[0]              ? {1'b0, sig_a, 2'b0}
                                                      : {2'b0, sig_a, 1'b0};
    wire [SIGW+2:0] near_b = {2'b0, sig_b, 1'b0};
    wire [SIGW+2:0] a_minus_b = near_a - near_b;
    wire [SIGW+1:0] b_minus_a = near_b[SIGW+1:0] - near_a[SIGW+1:0];
    wire            near_less = a_minus_b[SIGW+2];
    wire [SIGW+1:0] near_diff = near_less ? b_minus_a : a_minus_b[SIGW+1:0];

    // All others: the smaller one moves down, what it loses sticks to the end.

    wire [SIGW-1:0]  larger  = a_less ? sig_b : sig_a;
    wire [SIGW-1:0]  smaller = a_less ? sig_a : sig_b;
    wire [SIGW+4:0]  moved   = {smaller, 5'b0} >> shift;
    wire [4*FAR-1:0] groups  = (4*FAR)'({smaller, 2'b0});
    logic            lost;
    always @(*) begin
        lost = | moved[2:0];
        for (integer i = 0; i < FAR; ++i) begin
            lost |= ((DW-2)'(i) < shift[DW-1:2]) && (| groups[4*i +: 4]);
        end
    end
    wire [SIGW+2:0] aligned = {moved[SIGW+4:3], lost};

    // The middle

    wire zeros = zero_a && zero_b;
    wire infs  = inf_a || inf_b;

    wire s_invalid, s_nan, s_inf, s_zeros, s_differ, s_near, s_sign, s_near_sign, s_far_sign;
    wire [EXPW+1:0] s_exp;
    wire [SIGW+1:0] s_near_diff;
    wire [SIGW-1:0] s_larger;
    wire [SIGW+2:0] s_aligned;

    VX_pipe_register #(
        .DATAW (9 + (EXPW + 2) + (SIGW + 2) + SIGW + (SIGW + 3)),
        .DEPTH (DEPTH)
    ) middle (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({(nan_a && ~fract_a[SIGW-2]) || (nan_b && ~fract_b[SIGW-2]) || (inf_a && inf_b && differ),
                    nan_a || nan_b,
                    infs,
                    zeros,
                    differ,
                    near,
                    (~differ && sign_a) || (inf_a && sign_a) || (inf_b && sign_b),
                    sign_a ^ near_less,
                    a_less ? sign_b : sign_a,
                    (near || a_less) ? {1'b0, exp_b} : {1'b0, exp_a},
                    near_diff, larger, aligned}),
        .data_out ({s_invalid, s_nan, s_inf, s_zeros, s_differ, s_near, s_sign, s_near_sign, s_far_sign,
                    s_exp, s_near_diff, s_larger, s_aligned})
    );

    // The near difference is normalised to an even place

    wire [2*NEAR-1:0] padded = (2*NEAR)'(s_near_diff) << ODD;
    wire [NEAR-1:0]   pairs;
    for (genvar i = 0; i < NEAR; ++i) begin : g_pairs
        assign pairs[i] = | padded[2*i +: 2];
    end

    wire [`LOG2UP(NEAR)-1:0] leading;
    VX_lzc #(
        .N (NEAR)
    ) lzc (
        .data_in   (pairs),
        .data_out  (leading),
        `UNUSED_PIN (valid_out)
    );
    wire [DW-1:0]   near_shift = DW'({leading, 1'b0});
    wire [SIGW+2:0] near_sig   = {s_near_diff << near_shift, 1'b0};
    wire            cancels    = (near_sig[SIGW+2 -: 2] == 2'b00);

    // The far sum; its lowest bit takes the carry in

    wire [SIGW+4:0] sum = {1'b0, s_larger, 3'b0, 1'b1} + {s_differ, s_aligned ^ {(SIGW+3){s_differ}}, s_differ};
    wire [SIGW+2:0] far_sig = s_differ ? sum[SIGW+3:1] : {sum[SIGW+4:3], sum[2] | sum[1]};
    `UNUSED_VAR (sum[0])

    assign invalid = s_invalid;
    assign is_nan  = s_nan;
    assign is_inf  = s_inf;
    assign is_zero = s_zeros || (~s_inf && s_near && cancels);
    assign sign    = s_sign || (~s_inf && ~s_zeros && (s_near ? (~cancels && s_near_sign) : s_far_sign));
    assign sexp    = s_exp - (s_near ? (EXPW+2)'(near_shift) : (EXPW+2)'(s_differ));
    assign sig     = s_near ? near_sig : far_sig;

endmodule
`endif
