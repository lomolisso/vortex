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

// The accumulators of a WGMMA stay in the register file. The tensor unit reads
// and writes them there, and its accesses come first at their bank: the operand
// collector and the results of the other units wait.
interface VX_tcu_acc_if import VX_gpu_pkg::*; ();

    // address in cycle T, data in cycle T+1
    logic                                rd_valid;
    logic [ISSUE_WIS_W-1:0]              rd_wis;
    logic [RV_REGS_BITS-1:0]             rd_reg;
    logic [`VX_CFG_SIMD_WIDTH-1:0][31:0] rd_data;

    logic                                wr_valid;
    logic [ISSUE_WIS_W-1:0]              wr_wis;
    logic [RV_REGS_BITS-1:0]             wr_reg;
    logic [`VX_CFG_SIMD_WIDTH-1:0]       wr_tmask;
    logic                                wr_f16;  // packed f16: only one half is written
    logic                                wr_high; // which one
    logic [`VX_CFG_SIMD_WIDTH-1:0][31:0] wr_data;
    logic                                wr_last; // the last result of a WGMMA

    modport master (
        output rd_valid,
        output rd_wis,
        output rd_reg,
        input  rd_data,
        output wr_valid,
        output wr_wis,
        output wr_reg,
        output wr_tmask,
        output wr_f16,
        output wr_high,
        output wr_data,
        output wr_last
    );

    modport slave (
        input  rd_valid,
        input  rd_wis,
        input  rd_reg,
        output rd_data,
        input  wr_valid,
        input  wr_wis,
        input  wr_reg,
        input  wr_tmask,
        input  wr_f16,
        input  wr_high,
        input  wr_data,
        input  wr_last
    );

endinterface
