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

// The scoreboard of an issue slice counts the WGMMAs of its warps, and the
// tensor unit starts them. The unit says when a warp's oldest one starts, the
// scoreboard behind which one a commit_group issues.
interface VX_tcu_seq_if import VX_gpu_pkg::*; ();

    logic                       start_valid;
    logic [ISSUE_WIS_W-1:0]     start_wis;

    logic                       grp_valid;
    logic [ISSUE_WIS_W-1:0]     grp_wis;
    logic [TCU_WGMMA_CNT_W-1:0] grp_number;

    modport master (
        output start_valid,
        output start_wis,
        input  grp_valid,
        input  grp_wis,
        input  grp_number
    );

    modport slave (
        input  start_valid,
        input  start_wis,
        output grp_valid,
        output grp_wis,
        output grp_number
    );

endinterface
