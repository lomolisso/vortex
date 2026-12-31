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

// The operand stage of one issue slice with its register file: instructions with
// up to three sources, results of the units, and the tensor unit's own reads and
// writes of the accumulators.
module VX_operands_top import VX_gpu_pkg::*; #(
    parameter LANES = `VX_CFG_SIMD_WIDTH,
    parameter XLEN  = `VX_CFG_XLEN
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire                         in_valid,
    input  wire [31:0]                  in_tag,
    input  wire [7:0]                   in_warp,
    input  wire [2:0]                   in_used,
    input  wire [2:0][7:0]              in_rs,
    output wire                         in_ready,

    input  wire                         wb_valid,
    input  wire [7:0]                   wb_warp,
    input  wire [7:0]                   wb_rd,
    input  wire [LANES-1:0]             wb_tmask,
    input  wire [LANES-1:0][XLEN-1:0]   wb_data,
    output wire                         wb_ready,

    input  wire                         acc_rd_valid,
    input  wire [7:0]                   acc_rd_warp,
    input  wire [7:0]                   acc_rd_reg,
    output wire [LANES-1:0][31:0]       acc_rd_data,    // one cycle after the address
    input  wire                         acc_wr_valid,
    input  wire [7:0]                   acc_wr_warp,
    input  wire [7:0]                   acc_wr_reg,
    input  wire [LANES-1:0]             acc_wr_tmask,
    input  wire                         acc_wr_f16,
    input  wire                         acc_wr_high,
    input  wire [LANES-1:0][31:0]       acc_wr_data,

    output wire                         out_valid,
    output wire [31:0]                  out_tag,
    output wire [2:0][LANES-1:0][XLEN-1:0] out_data,
    input  wire                         out_ready,

    output wire [31:0]                  num_warps,
    output wire [31:0]                  num_opcs,
    output wire [31:0]                  num_banks,
    output wire [31:0]                  num_lanes,
    output wire [31:0]                  num_regs
);
    assign num_warps = 32'(PER_ISSUE_WARPS);
    assign num_opcs  = 32'(`VX_CFG_NUM_OPCS);
    assign num_banks = 32'(`VX_CFG_NUM_GPR_BANKS);
    assign num_lanes = 32'(LANES);
    assign num_regs  = 32'(NUM_REGS);

    VX_writeback_if  writeback_if();
    VX_tcu_acc_if    tcu_acc_if();
    VX_scoreboard_if scoreboard_if();
    VX_operands_if   operands_if();

    `UNUSED_VAR ({in_warp, in_rs, wb_warp, wb_rd, acc_rd_warp, acc_rd_reg, acc_wr_warp, acc_wr_reg})

    scoreboard_t in_data;
    always @(*) begin
        in_data         = '0;
        in_data.wis     = ISSUE_WIS_W'(in_warp);
        in_data.tmask   = '1;
        in_data.PC      = PC_BITS'(in_tag);
        in_data.used_rs = in_used;
        in_data.rs1     = NUM_REGS_BITS'(in_rs[0]);
        in_data.rs2     = NUM_REGS_BITS'(in_rs[1]);
        in_data.rs3     = NUM_REGS_BITS'(in_rs[2]);
        in_data.fu_lock   = 1'b1;
        in_data.fu_unlock = 1'b1;
    end
    assign scoreboard_if.valid = in_valid;
    assign scoreboard_if.data  = in_data;
    assign in_ready            = scoreboard_if.ready;

    writeback_t result;
    always @(*) begin
        result       = '0;
        result.wis   = ISSUE_WIS_W'(wb_warp);
        result.tmask = wb_tmask;
        result.wb    = 1'b1;
        result.rd    = NUM_REGS_BITS'(wb_rd);
        for (integer l = 0; l < LANES; ++l) begin
            result.byteen[l] = {XLENB{wb_tmask[l]}};
        end
        result.data  = wb_data;
        result.sop   = 1'b1;
        result.eop   = 1'b1;
    end
    assign writeback_if.valid = wb_valid;
    assign writeback_if.data  = result;
    assign wb_ready           = writeback_if.ready;

    assign tcu_acc_if.rd_valid = acc_rd_valid;
    assign tcu_acc_if.rd_wis   = ISSUE_WIS_W'(acc_rd_warp);
    assign tcu_acc_if.rd_reg   = RV_REGS_BITS'(acc_rd_reg);
    assign acc_rd_data         = tcu_acc_if.rd_data;
    assign tcu_acc_if.wr_valid = acc_wr_valid;
    assign tcu_acc_if.wr_wis   = ISSUE_WIS_W'(acc_wr_warp);
    assign tcu_acc_if.wr_reg   = RV_REGS_BITS'(acc_wr_reg);
    assign tcu_acc_if.wr_tmask = acc_wr_tmask;
    assign tcu_acc_if.wr_f16   = acc_wr_f16;
    assign tcu_acc_if.wr_high  = acc_wr_high;
    assign tcu_acc_if.wr_data  = acc_wr_data;
    assign tcu_acc_if.wr_last  = 1'b0;

    VX_operands #(
        .INSTANCE_ID ("operands")
    ) operands (
        .clk           (clk),
        .reset         (reset),
        .writeback_if  (writeback_if),
        .tcu_acc_if    (tcu_acc_if),
        .scoreboard_if (scoreboard_if),
        .operands_if   (operands_if)
    );

    assign out_valid = operands_if.valid;
    assign out_tag   = 32'(operands_if.data.PC);
    assign out_data  = {operands_if.data.rs3_data, operands_if.data.rs2_data, operands_if.data.rs1_data};
    assign operands_if.ready = out_ready;
    `UNUSED_VAR (operands_if.data)

endmodule
