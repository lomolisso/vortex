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

// The issue stage of a whole SM as the core wires it: every slice's scoreboard,
// operand collectors and dispatch queues, and every unit's lane dispatcher with the
// unit's own shape. The bench stands in for the units and the writeback.
module VX_issue_model_top import VX_gpu_pkg::*; #(
    parameter S  = `VX_CFG_ISSUE_WIDTH,
    parameter NW = PER_ISSUE_WARPS,
    parameter NU = NUM_EX_UNITS
) (
    input  wire                      clk,
    input  wire                      reset,

    // per warp, [slice][warp of the slice]
    input  wire [S-1:0][NW-1:0]       in_valid,
    input  wire [S-1:0][NW-1:0][31:0] in_tag,
    input  wire [S-1:0][NW-1:0][7:0]  in_unit,
    input  wire [S-1:0][NW-1:0]       in_lock,
    input  wire [S-1:0][NW-1:0]       in_unlock,
    input  wire [S-1:0][NW-1:0]       in_conflict,  // all three operands from one register bank
    input  wire [S-1:0][NW-1:0][7:0]  in_rs,        // extra source register, 0: none
    input  wire [S-1:0][NW-1:0][7:0]  in_rd,        // destination register, 0: none
    output wire [S-1:0][NW-1:0]       in_ready,

    input  wire [S-1:0]               wb_valid,
    input  wire [S-1:0][7:0]          wb_warp,
    input  wire [S-1:0][7:0]          wb_rd,

    output wire [S-1:0]               iss_valid,    // the scoreboard issued an instruction
    output wire [S-1:0][7:0]          iss_warp,
    output wire [S-1:0][NU-1:0]       left,         // an instruction's last packet left its queue
    output wire [S-1:0]               path_stall,   // a full queue holds the slice's operand path

    // per unit and block, what the unit's lane dispatcher offers
    output wire [NU-1:0][S-1:0]       out_valid,
    output wire [NU-1:0][S-1:0][31:0] out_tag,
    output wire [NU-1:0][S-1:0][7:0]  out_wid,
    output wire [NU-1:0][S-1:0]       out_eop,
    input  wire [NU-1:0][S-1:0]       out_ready,

    output wire [31:0]                num_warps,    // per slice
    output wire [31:0]                num_opcs,
    output wire [NU-1:0][31:0]        num_blocks,
    output wire [NU-1:0][31:0]        num_packets,
    output wire [NU-1:0][31:0]        queue_size
);
    assign num_warps = 32'(NW);
    assign num_opcs  = 32'(`VX_CFG_NUM_OPCS);

    VX_dispatch_if unit_if [NU * S]();

    for (genvar s = 0; s < S; ++s) begin : g_slice
        VX_ibuffer_if    ibuffer_if [NW]();
        VX_writeback_if  writeback_if();
        VX_scoreboard_if scoreboard_if();
        VX_operands_if   operands_if();
        VX_dispatch_if   dispatch_if [NU]();

        writeback_t wb_data;
        always @(*) begin
            wb_data         = '0;
            wb_data.wis     = ISSUE_WIS_W'(wb_warp[s]);
            wb_data.eop_wis = NW'(1) << wb_warp[s];
            wb_data.tmask   = '1;
            wb_data.wb      = 1'b1;
            wb_data.rd      = NUM_REGS_BITS'(wb_rd[s]);
            wb_data.byteen  = '1;
            wb_data.sop     = 1'b1;
            wb_data.eop     = 1'b1;
        end
        assign writeback_if.valid = wb_valid[s];
        assign writeback_if.data  = wb_data;
        `UNUSED_VAR ({wb_warp[s], wb_rd[s]})

        for (genvar w = 0; w < NW; ++w) begin : g_in
            ibuffer_t data;
            always @(*) begin
                data           = '0;
                data.wid       = NW_WIDTH'(w * S + s);
                data.tmask     = '1;
                data.PC        = PC_BITS'(in_tag[s][w]);
                data.ex_type   = EX_BITS'(in_unit[s][w]);
                // an operation that does not wait for its warp to drain
                data.op_type   = (in_unit[s][w] == EX_SFU) ? INST_OP_BITS'(INST_SFU_SPLIT) : '0;
                data.used_rs   = '1;
                data.wb        = (in_rd[s][w] != 0);
                data.rd        = NUM_REGS_BITS'(in_rd[s][w]);
                data.rs1       = (in_rs[s][w] != 0) ? NUM_REGS_BITS'(in_rs[s][w]) : NUM_REGS_BITS'(4);
                data.rs2       = in_conflict[s][w] ? NUM_REGS_BITS'(8)  : NUM_REGS_BITS'(5);
                data.rs3       = NUM_REGS_BITS'(6);
                data.fu_lock   = in_lock[s][w];
                data.fu_unlock = in_unlock[s][w];
            end
            assign ibuffer_if[w].valid = in_valid[s][w];
            assign ibuffer_if[w].data  = data;
            assign in_ready[s][w]      = ibuffer_if[w].ready;
            `UNUSED_VAR ({in_unit[s][w], in_rs[s][w], in_rd[s][w]})
        end

    `ifdef VX_CFG_EXT_TCU_ENABLE
        // no tensor engine here: nobody else uses the register banks
        VX_tcu_acc_if tcu_acc_if();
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

        VX_tcu_seq_if tcu_seq_if();
        assign tcu_seq_if.start_valid = 1'b0;
        assign tcu_seq_if.start_wis   = '0;
        `UNUSED_VAR ({tcu_seq_if.grp_valid, tcu_seq_if.grp_wis, tcu_seq_if.grp_number})
    `endif

        wire [ISSUE_WIS_W-1:0] issued_wis;
        assign iss_warp[s]   = 8'(issued_wis);
        assign path_stall[s] = operands_if.valid && ~operands_if.ready;

        VX_scoreboard #(
            .INSTANCE_ID ("scoreboard")
        ) scoreboard (
            .clk           (clk),
            .reset         (reset),
            .fu_release    (left[s]),
            .writeback_if  (writeback_if),
            .warp_drain    ('1),
        `ifdef VX_CFG_EXT_TCU_ENABLE
            .acc_done_valid (1'b0),
            .acc_done_wis  ('0),
            .tcu_seq_if    (tcu_seq_if),
        `endif
            .ibuffer_if    (ibuffer_if),
            .scoreboard_if (scoreboard_if),
            .issued_valid  (iss_valid[s]),
            .issued_wis    (issued_wis),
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
            .fu_release    (left[s]),
            .dispatch_if   (dispatch_if)
        );

        for (genvar e = 0; e < NU; ++e) begin : g_unit
            assign unit_if[e * S + s].valid = dispatch_if[e].valid;
            assign unit_if[e * S + s].data  = dispatch_if[e].data;
            assign dispatch_if[e].ready     = unit_if[e * S + s].ready;
        end
    end

    for (genvar e = 0; e < NU; ++e) begin : g_unit
        // Blocks, lanes and output buffer as in VX_alu_unit, VX_lsu_unit, VX_sfu_unit,
        // VX_fpu_unit and VX_tcu_unit.
        localparam BLOCKS = (e == EX_ALU) ? `VX_CFG_NUM_ALU_BLOCKS : (e == EX_LSU) ? `VX_CFG_NUM_LSU_BLOCKS
                          : (e == EX_SFU) ? `VX_CFG_NUM_SFU_BLOCKS : (e == EX_TCU) ? `VX_CFG_NUM_TCU_BLOCKS
                          : `VX_CFG_NUM_FPU_BLOCKS;
        localparam LANES  = (e == EX_ALU) ? `VX_CFG_NUM_ALU_LANES : (e == EX_LSU) ? `VX_CFG_NUM_LSU_LANES
                          : (e == EX_SFU) ? `VX_CFG_NUM_SFU_LANES : (e == EX_TCU) ? `VX_CFG_NUM_TCU_LANES
                          : `VX_CFG_NUM_FPU_LANES;
        localparam PARTIAL = (BLOCKS != S) || (LANES != `VX_CFG_SIMD_WIDTH);
        localparam OUT_BUF = ((e == EX_ALU || e == EX_FPU) && !PARTIAL) ? 0 : 3;
        assign num_blocks[e]  = 32'(BLOCKS);
        assign num_packets[e] = 32'(`VX_CFG_NUM_THREADS / LANES);
        assign queue_size[e]  = 32'(dispatch_qsize(e));

        `DECL_EXECUTE_T (blk, LANES);
        VX_execute_if #(.data_t (blk_execute_t)) execute_if[BLOCKS]();

        VX_lane_dispatch #(
            .BLOCK_SIZE (BLOCKS),
            .NUM_LANES  (LANES),
            .OUT_BUF    (OUT_BUF),
            .EX_TYPE    (e)
        ) lane_dispatch (
            .clk         (clk),
            .reset       (reset),
            .dispatch_if (unit_if[e * S +: S]),
            .execute_if  (execute_if)
        );

        for (genvar b = 0; b < S; ++b) begin : g_block
            if (b < BLOCKS) begin : g_used
                assign out_valid[e][b] = execute_if[b].valid;
                assign out_tag[e][b]   = 32'(execute_if[b].data.header.PC);
                assign out_wid[e][b]   = 8'(execute_if[b].data.header.wid);
                assign out_eop[e][b]   = execute_if[b].data.header.eop;
                assign execute_if[b].ready = out_ready[e][b];
                `UNUSED_VAR (execute_if[b].data)
            end else begin : g_unused
                assign out_valid[e][b] = 1'b0;
                assign out_tag[e][b]   = '0;
                assign out_wid[e][b]   = '0;
                assign out_eop[e][b]   = 1'b0;
                `UNUSED_VAR (out_ready[e][b])
            end
        end
    end

endmodule
