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

// L1 tag set of a line. docs/address_hashing.md says how to add a function.
module VX_hash_l1_set #(
    parameter KIND       = `VX_CFG_HASH_L1_SET,
    parameter SETS       = `VX_CFG_L1_TAG_SETS,
    parameter LINE_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - 7,
    parameter SET_WIDTH  = `UP(`CLOG2(SETS))
) (
    input  wire [LINE_WIDTH-1:0] line,
    output wire [SET_WIDTH-1:0]  set
);
`include "VX_hash.vh"

    localparam DIGITS = `CDIV(LINE_WIDTH, SET_WIDTH);

    `UNUSED_VAR (line)

    if (SETS == 1) begin : g_one
        assign set = '0;
    end else if (KIND == 0) begin : g_low
        assign set = line[SET_WIDTH-1:0];
    end else if (KIND == 1 || KIND == 2) begin : g_digits
        // XOR (1) or sum (2) of the address digits
        wire [DIGITS*SET_WIDTH-1:0] digits = (DIGITS*SET_WIDTH)'(line);
        logic [SET_WIDTH-1:0] acc;
        always_comb begin
            acc = '0;
            for (integer i = 0; i < DIGITS; ++i) begin
                acc = (KIND == 1) ? (acc ^ digits[i * SET_WIDTH +: SET_WIDTH])
                                  : (acc + digits[i * SET_WIDTH +: SET_WIDTH]);
            end
        end
        assign set = acc;
    end else begin : g_unknown
        `ELAB_REFUSE (hash_l1_set_unknown, ("unknown VX_CFG_HASH_L1_SET: %0d", KIND))
        assign set = '0;
    end

endmodule
