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

// Slice of a line in its home partition, {slice in the MP, MP}. docs/address_hashing.md says how
// to add a function.
module VX_hash_slice #(
    parameter KIND        = `VX_CFG_HASH_SLICE,
    parameter HOME_KIND   = `VX_CFG_HASH_HOME,
    parameter PARTITIONS  = `VX_CFG_NUM_PARTITIONS,
    parameter MPS         = `VX_CFG_MPS_PER_PARTITION,
    parameter SLICES      = `VX_CFG_LTCS_PER_MP * `VX_CFG_SLICES_PER_LTC, // per MP
    parameter GRANULE     = `VX_CFG_HASH_GRANULE, // bytes
    parameter SEED        = `VX_CFG_HASH_SEED,
    parameter LINE_WIDTH  = `VX_CFG_MEM_ADDR_WIDTH - 7,
    parameter SLICE_WIDTH = `UP(`CLOG2(MPS) + `CLOG2(SLICES))
) (
    input  wire [LINE_WIDTH-1:0]  line,
    output wire [SLICE_WIDTH-1:0] slice
);
`include "VX_hash.vh"

    wire [HASH_LINE_BITS-1:0] low = HASH_LINE_BITS'(line);
    `UNUSED_VAR (line)
    `UNUSED_VAR (low)

    if (MPS * SLICES == 1) begin : g_one
        assign slice = '0;
    end else if (KIND == 0) begin : g_low
        assign slice = low[SLICE_WIDTH-1:0];
    end else if (KIND == 1 || KIND == 2) begin : g_parity
        localparam hash_t T = hash_make(PARTITIONS, MPS, SLICES, (KIND == 1) ? 0 : HOME_KIND, KIND, `CLOG2(GRANULE) - HASH_LINE_SHIFT, SEED);
        if (!T.valid) begin : g_refuse
            `ELAB_REFUSE (hash_slice_no_function, ("VX_CFG_HASH_SLICE=%0d has no function for %0d partitions x %0d MPs x %0d slices", KIND, PARTITIONS, MPS, SLICES))
        end

        wire [SLICE_WIDTH-1:0] parity;
        for (genvar i = 0; i < SLICE_WIDTH; ++i) begin : g_bit
            assign parity[i] = ^(low & T.sel[i]);
        end

        if (KIND == 1) begin : g_rule
            assign slice = parity;
        end else begin : g_h100
            // an odd step per block of lines, and each partition takes the slices in its own order
            localparam STEP_LSB = hash_step_lsb(`CLOG2(PARTITIONS) + SLICE_WIDTH);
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
            `UNUSED_VAR (home) // more partitions than slices per MP
            assign slice = (parity + SLICE_WIDTH'(low[STEP_LSB +: SLICE_WIDTH] * SLICE_WIDTH'(hash_step(SLICE_WIDTH))))
                         ^ (SLICE_WIDTH'(home) << `CLOG2(MPS));
        end
    end else begin : g_unknown
        `ELAB_REFUSE (hash_slice_unknown, ("unknown VX_CFG_HASH_SLICE: %0d", KIND))
        assign slice = '0;
    end

endmodule
