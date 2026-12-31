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

// Sub-bank of a row of the SM array and the row inside it. This file and its C++
// form sw/common/sm_sram_sub.h are the only ones that know the functions.
module VX_sm_sram_sub #(
    parameter SUBS = 4,
    parameter ROWS = 512,       // of the array
    // 0: low bits, so rows in a row alternate and a stride of SUBS stays in one sub-bank.
    // 1: XOR of all groups of row bits, for power-of-two strides.
    parameter FUNC = `VX_CFG_HASH_SM_SRAM_SUB,
    parameter ROWW = `CLOG2(ROWS),
    parameter SUBW = `LOG2UP(SUBS),
    parameter IDXW = `LOG2UP(ROWS / SUBS)
) (
    input  wire [ROWW-1:0] row,
    output wire [SUBW-1:0] sub,
    output wire [IDXW-1:0] index    // with the sub-bank it names the row, whatever the function
);
    localparam BITS = `CLOG2(SUBS);

    `STATIC_ASSERT(`IS_POW2(SUBS) && `IS_POW2(ROWS) && (ROWS >= 2 * SUBS), ("invalid parameter"))

    assign index = IDXW'(row >> BITS);

    if (SUBS == 1) begin : g_one
        assign sub = '0;
    end else if (FUNC == 0) begin : g_low_bits
        assign sub = row[BITS-1:0];
    end else if (FUNC == 1) begin : g_xor_fold
        for (genvar b = 0; b < BITS; ++b) begin : g_bits
            wire [ROWW-1:0] used;
            for (genvar i = 0; i < ROWW; ++i) begin : g_used
                assign used[i] = row[i] && (i % BITS == b);
            end
            assign sub[b] = ^used;
        end
    end else begin : g_unknown
        VX_sm_sram_sub_has_no_function_of_this_number refused ();
        assign sub = '0;
    end

endmodule
