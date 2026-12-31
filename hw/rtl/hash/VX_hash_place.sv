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

// A line's place in memory, {local line number, home partition, slice}: below this module the home
// and the slice are plain bits, and VX_hash_unplace gives the address back at the memory's edge.
// The local number is the line address without the bits that home and slice restore.
module VX_hash_place #(
    parameter HOME_KIND  = `VX_CFG_HASH_HOME,
    parameter SLICE_KIND = `VX_CFG_HASH_SLICE,
    parameter PARTITIONS = `VX_CFG_NUM_PARTITIONS,
    parameter MPS        = `VX_CFG_MPS_PER_PARTITION,
    parameter SLICES     = `VX_CFG_LTCS_PER_MP * `VX_CFG_SLICES_PER_LTC, // per MP
    parameter GRANULE    = `VX_CFG_HASH_GRANULE, // bytes
    parameter SEED       = `VX_CFG_HASH_SEED,
    parameter DATA_SIZE  = 128, // bytes per address, a line at most
    parameter ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(DATA_SIZE)
) (
    input  wire [ADDR_WIDTH-1:0] addr_in,
    output wire [ADDR_WIDTH-1:0] addr_out
);
`include "VX_hash.vh"

    localparam SEL_BITS   = `CLOG2(PARTITIONS) + `CLOG2(MPS) + `CLOG2(SLICES);
    localparam LS         = `CLOG2(MPS) + `CLOG2(SLICES);
    localparam SUB_BITS   = HASH_LINE_SHIFT - `CLOG2(DATA_SIZE);
    localparam LINE_WIDTH = ADDR_WIDTH - SUB_BITS;

    if ((HOME_KIND == 0 && SLICE_KIND == 0) || SEL_BITS == 0) begin : g_plain
        assign addr_out = addr_in;
    end else begin : g_hash
        localparam hash_t T = hash_make(PARTITIONS, MPS, SLICES, HOME_KIND, SLICE_KIND, `CLOG2(GRANULE) - HASH_LINE_SHIFT, SEED);
        if (!T.valid) begin : g_refuse
            `ELAB_REFUSE (hash_place_no_unique_place, ("VX_CFG_HASH_HOME=%0d and VX_CFG_HASH_SLICE=%0d give no unique place for %0d partitions x %0d MPs x %0d slices",
                              HOME_KIND, SLICE_KIND, PARTITIONS, MPS, SLICES))
        end

        wire [LINE_WIDTH-1:0] line = addr_in[SUB_BITS +: LINE_WIDTH];

        wire [`UP(`CLOG2(PARTITIONS))-1:0] home;
        VX_hash_home #(
            .KIND       (HOME_KIND),
            .PARTITIONS (PARTITIONS),
            .MPS        (MPS),
            .SLICES     (SLICES),
            .GRANULE    (GRANULE),
            .SEED       (SEED),
            .LINE_WIDTH (LINE_WIDTH)
        ) hash_home (
            .line (line),
            .home (home)
        );

        wire [`UP(LS)-1:0] slice;
        VX_hash_slice #(
            .KIND       (SLICE_KIND),
            .HOME_KIND  (HOME_KIND),
            .PARTITIONS (PARTITIONS),
            .MPS        (MPS),
            .SLICES     (SLICES),
            .GRANULE    (GRANULE),
            .SEED       (SEED),
            .LINE_WIDTH (LINE_WIDTH)
        ) hash_slice (
            .line  (line),
            .slice (slice)
        );

        logic [LINE_WIDTH-1:0] local_line;
        always_comb begin
            local_line = line;
            for (integer i = SEL_BITS - 1; i >= 0; --i) begin
                local_line = ((local_line >> (T.own[i] + 1)) << T.own[i])
                           | (local_line & ((LINE_WIDTH'(1) << T.own[i]) - LINE_WIDTH'(1)));
            end
        end

        wire [LINE_WIDTH-1:0] place = (local_line << SEL_BITS) | (LINE_WIDTH'(home) << LS) | LINE_WIDTH'(slice);
        if (SUB_BITS != 0) begin : g_sub
            assign addr_out = {place, addr_in[SUB_BITS-1:0]};
        end else begin : g_line
            assign addr_out = place;
        end
    end

endmodule
