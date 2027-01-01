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

// Path of an SM-to-SM packet among PATHS equal ways (the uplinks of a CPC). In
// every KIND any log2(PATHS) neighbouring line bits reach all paths, and the same
// line to the same target always takes the same one, which is what keeps the order
// of its packets. docs/address_hashing.md says how to add a function.
module VX_hash_sm2sm_path #(
    parameter KIND         = `VX_CFG_HASH_SM2SM_PATH,
    parameter PATHS        = 1,
    parameter LINE_WIDTH   = 1,
    parameter TARGET_WIDTH = 1,
    parameter PATH_WIDTH   = `LOG2UP(PATHS)
) (
    input  wire [LINE_WIDTH-1:0]   line,
    input  wire [TARGET_WIDTH-1:0] target,
    output wire [PATH_WIDTH-1:0]   path
);
    `STATIC_ASSERT(`IS_POW2(PATHS), ("the paths of a hash must be a power of two"))
    `UNUSED_VAR ({line, target})

    if (PATHS == 1) begin : g_one
        assign path = '0;
    end else if (KIND == 0) begin : g_low
        assign path = PATH_WIDTH'(line);
    end else if (KIND == 1) begin : g_fold
        // The digits of the line and of the target's number, XORed. With 4 paths
        // this is the H100's function. The target keeps SMs that write the same
        // line to different targets off one uplink.
        localparam LINE_DIGITS   = `CDIV(LINE_WIDTH, PATH_WIDTH);
        localparam TARGET_DIGITS = `CDIV(TARGET_WIDTH, PATH_WIDTH);
        wire [LINE_DIGITS-1:0][PATH_WIDTH-1:0]   line_digits   = (LINE_DIGITS * PATH_WIDTH)'(line);
        wire [TARGET_DIGITS-1:0][PATH_WIDTH-1:0] target_digits = (TARGET_DIGITS * PATH_WIDTH)'(target);
        logic [PATH_WIDTH-1:0] acc;
        always @(*) begin
            acc = '0;
            for (integer i = 0; i < LINE_DIGITS; ++i) begin
                acc = acc ^ line_digits[i];
            end
            for (integer i = 0; i < TARGET_DIGITS; ++i) begin
                acc = acc ^ target_digits[i];
            end
        end
        assign path = acc;
    end else begin : g_unknown
        `ELAB_REFUSE (hash_sm2sm_path_unknown, ("unknown VX_CFG_HASH_SM2SM_PATH: %0d", KIND))
        assign path = '0;
    end

endmodule
