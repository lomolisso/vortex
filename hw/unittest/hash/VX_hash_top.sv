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

// The address functions of every memory tree (up to 8 partitions, 8 MPs, 8 slices per MP), for one
// pair of home and slice functions, and every set function.
module VX_hash_top #(
    parameter HOME_KIND  = 1,
    parameter SLICE_KIND = 1,
    localparam SHAPES = 64,
    localparam KINDS  = 3,
    localparam BITS   = 13 // set counts 2^0 to 2^12
) (
    input  wire [40:0]             line,  // one of 64 bytes more goes through place and back
    input  wire                    half,
    input  wire [40:0]             place_in,
    output wire [SHAPES-1:0]       valid,
    output wire [SHAPES-1:0][7:0]  home,
    output wire [SHAPES-1:0][7:0]  slice,
    output wire [SHAPES-1:0][63:0] place,
    output wire [SHAPES-1:0][63:0] unplace,
    output wire [KINDS-1:0][BITS-1:0][15:0]     l1_set,
    output wire [KINDS-1:0][3:0][BITS-1:0][15:0] l2_index // by log2 of the lanes and of lanes x sets
);
`include "VX_hash.vh"

    // of no use to a pair without any valid tree
    `UNUSED_VAR (half)
    `UNUSED_VAR (place_in)

    for (genvar i = 0; i < SHAPES; ++i) begin : g_shape
        localparam P = 1 << (i / 16);
        localparam M = 1 << ((i / 4) % 4);
        localparam L = 1 << (i % 4);
        localparam hash_t T = hash_make(P, M, L, HOME_KIND, SLICE_KIND, `CLOG2(`VX_CFG_HASH_GRANULE) - HASH_LINE_SHIFT, `VX_CFG_HASH_SEED);
        assign valid[i] = T.valid;

        if (T.valid) begin : g_valid
            wire [`UP(`CLOG2(P))-1:0] h;
            wire [`UP(`CLOG2(M * L))-1:0] s;
            wire [41:0] p, u;
            VX_hash_home #(
                .KIND       (HOME_KIND),
                .PARTITIONS (P),
                .MPS        (M),
                .SLICES     (L),
                .LINE_WIDTH (41)
            ) hash_home (
                .line (line),
                .home (h)
            );
            VX_hash_slice #(
                .KIND       (SLICE_KIND),
                .HOME_KIND  (HOME_KIND),
                .PARTITIONS (P),
                .MPS        (M),
                .SLICES     (L),
                .LINE_WIDTH (41)
            ) hash_slice (
                .line  (line),
                .slice (s)
            );
            VX_hash_place #(
                .HOME_KIND  (HOME_KIND),
                .SLICE_KIND (SLICE_KIND),
                .PARTITIONS (P),
                .MPS        (M),
                .SLICES     (L),
                .DATA_SIZE  (64),
                .ADDR_WIDTH (42)
            ) hash_place (
                .addr_in  ({line, half}),
                .addr_out (p)
            );
            VX_hash_unplace #(
                .HOME_KIND  (HOME_KIND),
                .SLICE_KIND (SLICE_KIND),
                .PARTITIONS (P),
                .MPS        (M),
                .SLICES     (L),
                .DATA_SIZE  (64),
                .ADDR_WIDTH (42)
            ) hash_unplace (
                .addr_in  ({place_in, half}),
                .addr_out (u)
            );
            assign home[i]    = 8'(h);
            assign slice[i]   = 8'(s);
            assign place[i]   = 64'(p);
            assign unplace[i] = 64'(u);
        end else begin : g_none
            assign home[i]    = '0;
            assign slice[i]   = '0;
            assign place[i]   = '0;
            assign unplace[i] = '0;
        end
    end

    for (genvar k = 0; k < KINDS; ++k) begin : g_kind
        for (genvar b = 0; b < BITS; ++b) begin : g_bits
            wire [`UP(b)-1:0] s;
            VX_hash_l1_set #(
                .KIND       (k),
                .SETS       (1 << b),
                .LINE_WIDTH (41)
            ) hash_l1_set (
                .line (line),
                .set  (s)
            );
            assign l1_set[k][b] = 16'(s);

            for (genvar n = 0; n < 4; ++n) begin : g_lanes
                if (n <= b) begin : g_index
                    wire [`UP(n)-1:0] lane;
                    wire [`UP(b-n)-1:0] set;
                    VX_hash_l2_set #(
                        .KIND       (k),
                        .LANES      (1 << n),
                        .SETS       (1 << (b - n)),
                        .SLICES     (1 << n),
                        .LINE_WIDTH (41)
                    ) hash_l2_set (
                        .line (line),
                        .lane (lane),
                        .set  (set)
                    );
                    assign l2_index[k][n][b] = (16'(set) << n) | 16'(lane);
                end else begin : g_no_index
                    assign l2_index[k][n][b] = '0;
                end
            end
        end
    end

endmodule
