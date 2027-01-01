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

module VX_tcu_groups_top import VX_gpu_pkg::*; (
    input  wire       clk,
    input  wire       reset,

    input  wire       grp_valid,
    input  wire [7:0] grp_wis,
    input  wire [7:0] grp_number,
    input  wire       done_valid,
    input  wire [7:0] done_wis,
    input  wire       wait_valid,
    input  wire [7:0] wait_wis,
    input  wire [7:0] wait_n,

    output wire       unlock_valid,
    output wire [7:0] unlock_wis,
    output wire [7:0] num_warps
);
    localparam BLOCK_ID = 1;

    VX_sched_unlock_if unlock_if();

    VX_tcu_groups #(
        .INSTANCE_ID ("groups"),
        .BLOCK_ID    (BLOCK_ID)
    ) groups (
        .clk        (clk),
        .reset      (reset),
        .grp_valid  (grp_valid),
        .grp_wis    (ISSUE_WIS_W'(grp_wis)),
        .grp_number (TCU_WGMMA_CNT_W'(grp_number)),
        .done_valid (done_valid),
        .done_wis   (ISSUE_WIS_W'(done_wis)),
        .wait_valid (wait_valid),
        .wait_wis   (ISSUE_WIS_W'(wait_wis)),
        .wait_n     (wait_n[2:0]),
        .unlock_if  (unlock_if)
    );

    assign unlock_valid = unlock_if.valid;
    assign unlock_wis   = 8'(wid_to_wis(unlock_if.wid));
    assign num_warps    = 8'(PER_ISSUE_WARPS);

    `RUNTIME_ASSERT (~unlock_if.valid || (wid_to_isw(unlock_if.wid) == ISSUE_ISW_W'(BLOCK_ID)),
        ("%t: a warp of another block is released", $time))
    `UNUSED_VAR ({grp_wis, done_wis, wait_wis, wait_n})

endmodule
