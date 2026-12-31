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

// Inverse of VX_hash_place, for the memory's edge: a board's memory is shared with a host and a
// command processor that use plain addresses.
module VX_hash_unplace #(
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

    localparam LP         = `CLOG2(PARTITIONS);
    localparam LM         = `CLOG2(MPS);
    localparam LS         = LM + `CLOG2(SLICES);
    localparam SEL_BITS   = LP + LS;
    localparam SUB_BITS   = HASH_LINE_SHIFT - `CLOG2(DATA_SIZE);
    localparam LINE_WIDTH = ADDR_WIDTH - SUB_BITS;

    if ((HOME_KIND == 0 && SLICE_KIND == 0) || SEL_BITS == 0) begin : g_plain
        assign addr_out = addr_in;
    end else begin : g_hash
        localparam hash_t T = hash_make(PARTITIONS, MPS, SLICES, HOME_KIND, SLICE_KIND, `CLOG2(GRANULE) - HASH_LINE_SHIFT, SEED);
        if (!T.valid) begin : g_refuse
            `ELAB_REFUSE (hash_unplace_no_unique_place, ("VX_CFG_HASH_HOME=%0d and VX_CFG_HASH_SLICE=%0d give no unique place for %0d partitions x %0d MPs x %0d slices",
                              HOME_KIND, SLICE_KIND, PARTITIONS, MPS, SLICES))
        end

        wire [LINE_WIDTH-1:0] place = addr_in[SUB_BITS +: LINE_WIDTH];
        wire [`UP(LS)-1:0] slice = `UP(LS)'(place & LINE_WIDTH'((1 << LS) - 1));
        wire [`UP(LP)-1:0] home  = `UP(LP)'((place >> LS) & LINE_WIDTH'((1 << LP) - 1));

        // the line with zeros where home and slice restore its bits
        logic [LINE_WIDTH-1:0] base;
        always_comb begin
            base = place >> SEL_BITS;
            for (integer i = 0; i < SEL_BITS; ++i) begin
                base = ((base >> T.own[i]) << (T.own[i] + 1))
                     | (base & ((LINE_WIDTH'(1) << T.own[i]) - LINE_WIDTH'(1)));
            end
        end

        logic [LINE_WIDTH-1:0] line;
        if (HOME_KIND != 2 && SLICE_KIND != 2) begin : g_steps
            // From the top: the home's bits, the slice's bits above the MP's, the MP's. Each field is
            // its own address bits XOR any function of the bits above them, so the function itself,
            // taken where the field is still zero, gives the field back.
            wire [2:0][LINE_WIDTH-1:0] part;
            wire [2:0][`UP(LS)-1:0] slice_p;
            wire [`UP(LP)-1:0] home_p;

            VX_hash_home #(
                .KIND       (HOME_KIND),
                .PARTITIONS (PARTITIONS),
                .MPS        (MPS),
                .SLICES     (SLICES),
                .GRANULE    (GRANULE),
                .SEED       (SEED),
                .LINE_WIDTH (LINE_WIDTH)
            ) hash_home (
                .line (base),
                .home (home_p)
            );
            assign slice_p[0] = '0;
            `UNUSED_VAR (slice_p[0])
            if (LP != 0) begin : g_home
                assign part[0] = base | (LINE_WIDTH'(home ^ home_p) << T.own[LS]);
            end else begin : g_no_home
                `UNUSED_VAR (home)
                `UNUSED_VAR (home_p)
                assign part[0] = base;
            end

            for (genvar i = 1; i < 3; ++i) begin : g_slice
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
                    .line  (part[i-1]),
                    .slice (slice_p[i])
                );
                localparam SHIFT = (i == 1) ? LM : 0;
                wire [`UP(LS)-1:0] own = (slice ^ slice_p[i]) >> SHIFT;
                assign part[i] = part[i-1] | (LINE_WIDTH'(own) << SHIFT);
            end
            assign line = part[2];
        end else begin : g_solve
            // Value 2: home and slice are inverted together, through T.inv.
            localparam STEP_LSB = hash_step_lsb(SEL_BITS);
            wire [SEL_BITS-1:0] target;
            if (LP != 0) begin : g_home
                assign target[LS +: LP] = home ^ LP'(HOME_KIND == 2);
            end else begin : g_no_home
                `UNUSED_VAR (home)
            end
            if (LS != 0) begin : g_slice
                if (SLICE_KIND == 2) begin : g_ring
                    assign target[LS-1:0] = (slice ^ (LS'(home) << LM))
                                          - LS'(base[STEP_LSB +: LS] * LS'(hash_step(LS)));
                end else begin : g_parity
                    assign target[LS-1:0] = slice;
                end
            end else begin : g_no_slice
                `UNUSED_VAR (slice)
            end

            wire [SEL_BITS-1:0] rest;
            for (genvar i = 0; i < SEL_BITS; ++i) begin : g_rest
                assign rest[i] = target[i] ^ (^(HASH_LINE_BITS'(base) & T.sel[i]));
            end
            always_comb begin
                line = base;
                for (integer i = 0; i < SEL_BITS; ++i) begin
                    line = line | (LINE_WIDTH'(^(rest & T.inv[i][SEL_BITS-1:0])) << T.own[i]);
                end
            end
        end

        if (SUB_BITS != 0) begin : g_sub
            assign addr_out = {line, addr_in[SUB_BITS-1:0]};
        end else begin : g_line
            assign addr_out = line;
        end
    end

endmodule
