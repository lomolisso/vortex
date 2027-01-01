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

// Flat-port testbench wrapper around VX_tcu_unit.
// All VX_dispatch_if and VX_commit_if signals are exposed as individual
// ports so that the Verilator C++ testbench can drive them directly.
// Every dispatch and commit port is an array over the issue slots.

module VX_tcu_unit_top import VX_gpu_pkg::*, VX_tcu_pkg::*; (
    `SCOPE_IO_DECL

    input  wire clk,
    input  wire reset,

    // Row reads of the shared memory, as VX_core connects them
    output wire                                tcu_row_req_valid,
    input  wire                                tcu_row_req_ready,
    output wire [SM_SRAM_ROW_COLS-1:0][SM_SRAM_ROW_W-1:0] tcu_row_req_row,
    output wire [TCU_ROW_TAG_W-1:0]            tcu_row_req_tag,
    input  wire                                tcu_row_rsp_valid,
    input  wire [SM_SRAM_ROW_COLS-1:0][SM_SRAM_COL_BYTES*8-1:0] tcu_row_rsp_data,
    input  wire [TCU_ROW_TAG_W-1:0]            tcu_row_rsp_tag,

    // Per-warp CTA slot base, and whether the warp's CTA rank matches its id
    input  wire [`VX_CFG_NUM_WARPS-1:0][`VX_CFG_LMEM_LOG_SIZE-1:0] tcu_slot_base,
    input  wire [`VX_CFG_NUM_WARPS-1:0]        tcu_wg_rank_ok,

    // Per block, a commit_group behind the warp's WGMMA grp_number; and the start
    // of a warp's oldest WGMMA, the same for all blocks
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0]      grp_valid,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][ISSUE_WIS_W-1:0] grp_wis,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][TCU_WGMMA_CNT_W-1:0] grp_number,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0]      start_valid,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][ISSUE_WIS_W-1:0] start_wis,

    // Per block, the release of a warp whose wgmma wait_group is satisfied
    output wire [`VX_CFG_NUM_TCU_BLOCKS-1:0]               unlock_valid,
    output wire [`VX_CFG_NUM_TCU_BLOCKS-1:0][NW_WIDTH-1:0] unlock_wid,

    // Dispatch interface, one per issue slot
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0] dispatch_valid,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] dispatch_ready,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][UUID_WIDTH-1:0] dispatch_uuid,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][ISSUE_WIS_W-1:0] dispatch_wis,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][SIMD_IDX_W-1:0] dispatch_sid,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH-1:0] dispatch_tmask,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][PC_BITS-1:0] dispatch_PC,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0] dispatch_wb,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][NUM_XREGS-1:0] dispatch_wr_xregs,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][NUM_REGS_BITS-1:0] dispatch_rd,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][BYTESEL_BITS-1:0] dispatch_bytesel,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][INST_OP_BITS-1:0] dispatch_op_type,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][TCU_FMT_WIDTH-1:0] dispatch_fmt_s,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][TCU_FMT_WIDTH-1:0] dispatch_fmt_d,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][1:0] dispatch_cd_nregs,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0] dispatch_a_from_smem,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][3:0] dispatch_step_m,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][4:0] dispatch_step_n,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][3:0] dispatch_step_k,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH*`VX_CFG_XLEN-1:0] dispatch_rs1_data,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH*`VX_CFG_XLEN-1:0] dispatch_rs2_data,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH*`VX_CFG_XLEN-1:0] dispatch_rs3_data,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0] dispatch_sop,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0] dispatch_eop,

    // Accumulators in the register file, one port per issue slot
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] acc_rd_valid,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][ISSUE_WIS_W-1:0] acc_rd_wis,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][RV_REGS_BITS-1:0] acc_rd_reg,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH*32-1:0] acc_rd_data,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] acc_wr_valid,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][ISSUE_WIS_W-1:0] acc_wr_wis,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][RV_REGS_BITS-1:0] acc_wr_reg,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH-1:0] acc_wr_tmask,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] acc_wr_f16,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] acc_wr_high,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH*32-1:0] acc_wr_data,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] acc_wr_last,

    // Commit interface, one per issue slot
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] commit_valid,
    input  wire [`VX_CFG_ISSUE_WIDTH-1:0] commit_ready,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][UUID_WIDTH-1:0] commit_uuid,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][NW_WIDTH-1:0] commit_wid,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][SIMD_IDX_W-1:0] commit_sid,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH-1:0] commit_tmask,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][PC_BITS-1:0] commit_PC,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] commit_wb,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][NUM_XREGS-1:0] commit_wr_xregs,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][NUM_REGS_BITS-1:0] commit_rd,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][BYTESEL_BITS-1:0] commit_bytesel,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0][`VX_CFG_SIMD_WIDTH*`VX_CFG_XLEN-1:0] commit_data,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] commit_sop,
    output wire [`VX_CFG_ISSUE_WIDTH-1:0] commit_eop
);
    VX_sm_row_rd_if #(
        .TAG_WIDTH (TCU_ROW_TAG_W)
    ) tcu_row_if();

    assign tcu_row_req_valid    = tcu_row_if.req_valid;
    assign tcu_row_if.req_ready = tcu_row_req_ready;
    assign tcu_row_req_row      = tcu_row_if.req_row;
    assign tcu_row_req_tag      = tcu_row_if.req_tag;
    assign tcu_row_if.rsp_valid = tcu_row_rsp_valid;
    assign tcu_row_if.rsp_data  = tcu_row_rsp_data;
    assign tcu_row_if.rsp_tag   = tcu_row_rsp_tag;

    VX_dispatch_if dispatch_if[`VX_CFG_ISSUE_WIDTH]();
    VX_commit_if   commit_if  [`VX_CFG_ISSUE_WIDTH]();
    VX_tcu_acc_if  acc_if     [`VX_CFG_ISSUE_WIDTH]();
    VX_tcu_seq_if  seq_if     [`VX_CFG_ISSUE_WIDTH]();

    VX_sched_unlock_if unlock_if [`VX_CFG_NUM_TCU_BLOCKS]();
    for (genvar i = 0; i < `VX_CFG_NUM_TCU_BLOCKS; ++i) begin : g_unlock
        assign unlock_valid[i] = unlock_if[i].valid;
        assign unlock_wid[i]   = unlock_if[i].wid;
    end

    for (genvar i = 0; i < `VX_CFG_ISSUE_WIDTH; ++i) begin : g_slots
        // ---- Dispatch --------------------------------------------------------
        assign dispatch_if[i].valid = dispatch_valid[i];
        assign dispatch_ready[i] = dispatch_if[i].ready;

        always_comb begin
            dispatch_if[i].data                     = '0;
            dispatch_if[i].data.uuid                = dispatch_uuid[i];
            dispatch_if[i].data.wis                 = dispatch_wis[i];
            dispatch_if[i].data.sid                 = dispatch_sid[i];
            dispatch_if[i].data.tmask               = dispatch_tmask[i];
            dispatch_if[i].data.PC                  = dispatch_PC[i];
            dispatch_if[i].data.wb                  = dispatch_wb[i];
            dispatch_if[i].data.wr_xregs            = dispatch_wr_xregs[i];
            dispatch_if[i].data.rd                  = dispatch_rd[i];
            dispatch_if[i].data.bytesel             = dispatch_bytesel[i];
            dispatch_if[i].data.op_type             = dispatch_op_type[i];
            dispatch_if[i].data.op_args.tcu.fmt_s   = dispatch_fmt_s[i];
            dispatch_if[i].data.op_args.tcu.fmt_d   = dispatch_fmt_d[i];
            dispatch_if[i].data.op_args.tcu.cd_nregs = dispatch_cd_nregs[i];
            dispatch_if[i].data.op_args.tcu.a_from_smem = dispatch_a_from_smem[i];
            dispatch_if[i].data.op_args.tcu.step_m  = dispatch_step_m[i];
            dispatch_if[i].data.op_args.tcu.step_n  = dispatch_step_n[i];
            dispatch_if[i].data.op_args.tcu.step_k  = dispatch_step_k[i];
            dispatch_if[i].data.rs1_data            = dispatch_rs1_data[i];
            dispatch_if[i].data.rs2_data            = dispatch_rs2_data[i];
            dispatch_if[i].data.rs3_data            = dispatch_rs3_data[i];
            dispatch_if[i].data.sop                 = dispatch_sop[i];
            dispatch_if[i].data.eop                 = dispatch_eop[i];
        end

        // ---- WGMMA counts ----------------------------------------------------
        assign seq_if[i].grp_valid  = grp_valid[i];
        assign seq_if[i].grp_wis    = grp_wis[i];
        assign seq_if[i].grp_number = grp_number[i];
        assign start_valid[i]       = seq_if[i].start_valid;
        assign start_wis[i]         = seq_if[i].start_wis;

        // ---- Accumulators ----------------------------------------------------
        assign acc_rd_valid[i] = acc_if[i].rd_valid;
        assign acc_rd_wis[i]   = acc_if[i].rd_wis;
        assign acc_rd_reg[i]   = acc_if[i].rd_reg;
        assign acc_if[i].rd_data = acc_rd_data[i];
        assign acc_wr_valid[i] = acc_if[i].wr_valid;
        assign acc_wr_wis[i]   = acc_if[i].wr_wis;
        assign acc_wr_reg[i]   = acc_if[i].wr_reg;
        assign acc_wr_tmask[i] = acc_if[i].wr_tmask;
        assign acc_wr_f16[i]   = acc_if[i].wr_f16;
        assign acc_wr_high[i]  = acc_if[i].wr_high;
        assign acc_wr_data[i]  = acc_if[i].wr_data;
        assign acc_wr_last[i]  = acc_if[i].wr_last;

        // ---- Commit ----------------------------------------------------------
        assign commit_valid[i]              = commit_if[i].valid;
        assign commit_if[i].ready        = commit_ready[i];
        assign commit_uuid[i]               = commit_if[i].data.uuid;
        assign commit_wid[i]                = commit_if[i].data.wid;
        assign commit_sid[i]                = commit_if[i].data.sid;
        assign commit_tmask[i]              = commit_if[i].data.tmask;
        assign commit_PC[i]                 = commit_if[i].data.PC;
        assign commit_wb[i]                 = commit_if[i].data.wb;
        assign commit_wr_xregs[i]           = commit_if[i].data.wr_xregs;
        assign commit_rd[i]                 = commit_if[i].data.rd;
        assign commit_bytesel[i]            = commit_if[i].data.bytesel;
        assign commit_data[i]               = commit_if[i].data.data;
        assign commit_sop[i]                = commit_if[i].data.sop;
        assign commit_eop[i]                = commit_if[i].data.eop;
        `UNUSED_VAR (commit_if[i].data.cta_id)
    end

    // ---- DUT -------------------------------------------------------------
    VX_tcu_unit #(
        .INSTANCE_ID ("tcu_unit_top")
    ) tcu_unit (
        `SCOPE_IO_BIND (0)
        .clk         (clk),
        .reset       (reset),
        .tcu_row_if  (tcu_row_if),
        .tcu_slot_base  (tcu_slot_base),
        .tcu_wg_rank_ok (tcu_wg_rank_ok),
        .unlock_if   (unlock_if),
        .acc_if      (acc_if),
        .seq_if      (seq_if),
        .dispatch_if (dispatch_if),
        .commit_if   (commit_if)
    );

endmodule
