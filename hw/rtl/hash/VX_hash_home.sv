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

// Home partition of a line. docs/address_hashing.md says how to add a function.
module VX_hash_home #(
    parameter KIND       = `VX_CFG_HASH_HOME,
    parameter PARTITIONS = `VX_CFG_NUM_PARTITIONS,
    parameter MPS        = `VX_CFG_MPS_PER_PARTITION,
    parameter SLICES     = `VX_CFG_LTCS_PER_MP * `VX_CFG_SLICES_PER_LTC, // per MP
    parameter GRANULE    = `VX_CFG_HASH_GRANULE, // bytes
    parameter SEED       = `VX_CFG_HASH_SEED,
    parameter LINE_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - 7,
    parameter HOME_WIDTH = `UP(`CLOG2(PARTITIONS))
) (
    input  wire [LINE_WIDTH-1:0] line,
    output wire [HOME_WIDTH-1:0] home
);
`include "VX_hash.vh"

    localparam LS = `CLOG2(MPS) + `CLOG2(SLICES);

    wire [HASH_LINE_BITS-1:0] low = HASH_LINE_BITS'(line);
    `UNUSED_VAR (line)
    `UNUSED_VAR (low)

    if (PARTITIONS == 1) begin : g_one
        assign home = '0;
    end else if (KIND == 0) begin : g_low
        assign home = low[LS +: HOME_WIDTH];
    end else if (KIND == 1 || KIND == 2) begin : g_parity
        localparam hash_t T = hash_make(PARTITIONS, MPS, SLICES, KIND, 0, `CLOG2(GRANULE) - HASH_LINE_SHIFT, SEED);
        if (!T.valid) begin : g_refuse
            `ELAB_REFUSE (hash_home_no_function, ("VX_CFG_HASH_HOME=%0d has no function for %0d partitions x %0d MPs x %0d slices", KIND, PARTITIONS, MPS, SLICES))
        end
        for (genvar i = 0; i < HOME_WIDTH; ++i) begin : g_bit
            assign home[i] = (^(low & T.sel[LS + i])) ^ (KIND == 2 && i == 0);
        end
    end else begin : g_unknown
        `ELAB_REFUSE (hash_home_unknown, ("unknown VX_CFG_HASH_HOME: %0d", KIND))
        assign home = '0;
    end

endmodule
