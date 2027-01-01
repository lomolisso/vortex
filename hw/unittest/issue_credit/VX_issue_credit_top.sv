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

// One issue slice from the hazard check to the units' inputs: scoreboard, operand
// collectors, dispatch queues. The bench returns the results of instructions that
// write a register over the writeback port.
module VX_issue_credit_top import VX_gpu_pkg::*; #(
    parameter NW = PER_ISSUE_WARPS,
    parameter NU = NUM_EX_UNITS
) (
    input  wire                 clk,
    input  wire                 reset,

    input  wire [NW-1:0]        in_valid,
    input  wire [NW-1:0][31:0]  in_tag,
    input  wire [NW-1:0][7:0]   in_unit,
    input  wire [NW-1:0]        in_lock,
    input  wire [NW-1:0]        in_unlock,
    input  wire [NW-1:0]        in_conflict,    // all three operands from one register bank
    input  wire [NW-1:0][7:0]   in_rs,          // extra source register, 0: none
    input  wire [NW-1:0][7:0]   in_rd,          // destination register, 0: none
    output wire [NW-1:0]        in_ready,

    input  wire                 wb_valid,
    input  wire [7:0]           wb_warp,
    input  wire [7:0]           wb_rd,

    output wire [NU-1:0]        out_valid,
    output wire [NU-1:0][31:0]  out_tag,
    output wire [NU-1:0][7:0]   out_warp,
    output wire [NU-1:0]        out_eop,        // the instruction's last packet
    input  wire [NU-1:0]        out_ready,

    output wire                 col_valid,      // an operand collector took an instruction
    output wire [31:0]          col_tag,

    output wire [31:0]          num_warps,
    output wire [31:0]          num_units,
    output wire [31:0]          num_opcs,
    output wire [31:0]          num_packets,    // per instruction
    output wire [NU-1:0][31:0]  queue_size      // instructions a unit's queue holds
);
    assign num_warps  = 32'(NW);
    assign num_units  = 32'(NU);
    assign num_opcs   = 32'(`VX_CFG_NUM_OPCS);
    assign num_packets = 32'(SIMD_COUNT);
    for (genvar e = 0; e < NU; ++e) begin : g_queue_size
        assign queue_size[e] = 32'(dispatch_qsize(e));
    end

    VX_ibuffer_if    ibuffer_if [NW]();
    VX_writeback_if  writeback_if();
    VX_scoreboard_if scoreboard_if();
    VX_operands_if   operands_if();
    VX_dispatch_if   dispatch_if [NU]();

    writeback_t wb_data;
    always @(*) begin
        wb_data         = '0;
        wb_data.wis     = ISSUE_WIS_W'(wb_warp);
        wb_data.eop_wis = PER_ISSUE_WARPS'(1) << wb_warp;
        wb_data.tmask   = '1;
        wb_data.wb      = 1'b1;
        wb_data.rd      = NUM_REGS_BITS'(wb_rd);
        wb_data.byteen  = '1;
        wb_data.sop     = 1'b1;
        wb_data.eop     = 1'b1;
    end
    assign writeback_if.valid = wb_valid;
    assign writeback_if.data  = wb_data;
    `UNUSED_VAR (writeback_if.ready) // always: no tensor access here
    VX_writeback_if  written_if();
    assign written_if.valid = wb_valid;
    assign written_if.data  = wb_data;
    `UNUSED_VAR (written_if.ready)
`ifdef VX_CFG_EXT_TCU_ENABLE
    VX_tcu_acc_if    tcu_acc_if();
    assign tcu_acc_if.rd_valid = 1'b0;
    assign tcu_acc_if.rd_wis   = '0;
    assign tcu_acc_if.rd_reg   = '0;
    assign tcu_acc_if.wr_valid = 1'b0;
    assign tcu_acc_if.wr_wis   = '0;
    assign tcu_acc_if.wr_reg   = '0;
    assign tcu_acc_if.wr_tmask = '0;
    assign tcu_acc_if.wr_f16   = 1'b0;
    assign tcu_acc_if.wr_high  = 1'b0;
    assign tcu_acc_if.wr_data  = '0;
    assign tcu_acc_if.wr_last  = 1'b0;
    `UNUSED_VAR (tcu_acc_if.rd_data)
    VX_tcu_seq_if    tcu_seq_if();
    assign tcu_seq_if.start_valid = 1'b0;
    assign tcu_seq_if.start_wis   = '0;
    `UNUSED_VAR ({tcu_seq_if.grp_valid, tcu_seq_if.grp_wis, tcu_seq_if.grp_number})
`endif
    `UNUSED_VAR ({wb_warp, wb_rd})

    for (genvar w = 0; w < NW; ++w) begin : g_in
        ibuffer_t data;
        always @(*) begin
            data           = '0;
            data.wid       = NW_WIDTH'(w * `VX_CFG_ISSUE_WIDTH);
            data.tmask     = '1;
            data.PC        = PC_BITS'(in_tag[w]);
            data.ex_type   = EX_BITS'(in_unit[w]);
            data.used_rs   = '1;
            data.wb        = (in_rd[w] != 0);
            data.rd        = NUM_REGS_BITS'(in_rd[w]);
            data.rs1       = (in_rs[w] != 0) ? NUM_REGS_BITS'(in_rs[w]) : NUM_REGS_BITS'(4);
            data.rs2       = in_conflict[w] ? NUM_REGS_BITS'(8)  : NUM_REGS_BITS'(5);
            data.rs3       = in_conflict[w] ? NUM_REGS_BITS'(12) : NUM_REGS_BITS'(6);
            data.fu_lock   = in_lock[w];
            data.fu_unlock = in_unlock[w];
        end
        assign ibuffer_if[w].valid = in_valid[w];
        assign ibuffer_if[w].data  = data;
        assign in_ready[w]         = ibuffer_if[w].ready;
        `UNUSED_VAR ({in_unit[w], in_rs[w], in_rd[w]})
    end

    assign col_valid = scoreboard_if.valid && scoreboard_if.ready;
    assign col_tag   = 32'(scoreboard_if.data.PC);

    wire [NU-1:0] fu_release;

    VX_scoreboard #(
        .INSTANCE_ID ("scoreboard")
    ) scoreboard (
        .clk           (clk),
        .reset         (reset),
        .fu_release    (fu_release),
        .writeback_if  (written_if),
        .warp_drain    ('1),
    `ifdef VX_CFG_EXT_TCU_ENABLE
        .acc_done_valid (1'b0),
        .acc_done_wis  ('0),
        .tcu_seq_if    (tcu_seq_if),
    `endif
        .ibuffer_if    (ibuffer_if),
        .scoreboard_if (scoreboard_if),
        `UNUSED_PIN (issued_valid),
        `UNUSED_PIN (issued_wis),
        `UNUSED_PIN (issued_ex)
    );

    VX_operands #(
        .INSTANCE_ID ("operands")
    ) operands (
        .clk           (clk),
        .reset         (reset),
        .writeback_if  (writeback_if),
    `ifdef VX_CFG_EXT_TCU_ENABLE
        .tcu_acc_if    (tcu_acc_if),
    `endif
        .scoreboard_if (scoreboard_if),
        .operands_if   (operands_if)
    );

    VX_dispatcher #(
        .INSTANCE_ID ("dispatcher")
    ) dispatcher (
        .clk           (clk),
        .reset         (reset),
        .operands_if   (operands_if),
        .fu_release    (fu_release),
        .dispatch_if   (dispatch_if)
    );

    for (genvar e = 0; e < NU; ++e) begin : g_out
        assign out_valid[e] = dispatch_if[e].valid;
        assign out_tag[e]   = 32'(dispatch_if[e].data.PC);
        assign out_warp[e]  = 8'(dispatch_if[e].data.wis);
        assign out_eop[e]   = dispatch_if[e].data.eop;
        assign dispatch_if[e].ready = out_ready[e];
        `UNUSED_VAR (dispatch_if[e].data)
    end

endmodule
