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

// One whole issue slice (instruction buffers, micro-ops, hazard check, register
// file, dispatch queues). The bench is its decoder, its units, its tensor unit
// and its commit stage.
module VX_acc_order_top import VX_gpu_pkg::*; #(
    parameter LANES = `VX_CFG_SIMD_WIDTH,
    parameter XLEN  = `VX_CFG_XLEN,
    parameter NU    = NUM_EX_UNITS
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire                         in_valid,
    input  wire [31:0]                  in_tag,
    input  wire [7:0]                   in_warp,
    input  wire [7:0]                   in_unit,
    input  wire [1:0]                   in_kind,    // 0 plain, 1 WGMMA, 2 commit_group, 3 the warp's end
    input  wire [7:0]                   in_cd,
    input  wire                         in_f16,
    input  wire [LANES-1:0]             in_tmask,
    input  wire [2:0]                   in_used,
    input  wire [2:0]                   in_ur,      // the source is a uniform register
    input  wire [2:0][7:0]              in_rs,
    input  wire                         in_wb,
    input  wire                         in_wr_ur,   // the destination is one
    input  wire [7:0]                   in_rd,
    output wire                         in_ready,

    input  wire                         wb_valid,
    input  wire [7:0]                   wb_warp,
    input  wire                         wb_wb,
    input  wire                         wb_wr_ur,
    input  wire [7:0]                   wb_rd,
    input  wire [LANES-1:0]             wb_tmask,
    input  wire [7:0]                   wb_byteen,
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
    input  wire                         acc_wr_last,
    input  wire [LANES-1:0][31:0]       acc_wr_data,

    output wire [NU-1:0]                out_valid,
    output wire [NU-1:0][31:0]          out_tag,
    output wire [NU-1:0][7:0]           out_warp,
    output wire [NU-1:0][2:0][LANES-1:0][XLEN-1:0] out_data,
    input  wire [NU-1:0]                out_ready,

    input  wire                         start_valid,    // the tensor unit starts a warp's oldest WGMMA
    input  wire [7:0]                   start_warp,
    output wire                         grp_valid,      // a commit_group issued behind WGMMA grp_number
    output wire [7:0]                   grp_warp,
    output wire [7:0]                   grp_number,

    output wire                         issued,
    output wire [7:0]                   issued_warp,
    output wire [7:0]                   issued_unit,

    output wire [31:0]                  num_warps,
    output wire [31:0]                  num_units,
    output wire [31:0]                  num_opcs,
    output wire [31:0]                  num_banks,
    output wire [31:0]                  tensor_unit,
    output wire [31:0]                  sfu_unit,
    output wire [31:0]                  queue_size,
    output wire [31:0]                  desc_ur
);
    assign num_warps   = 32'(PER_ISSUE_WARPS);
    assign num_units   = 32'(NU);
    assign num_opcs    = 32'(`VX_CFG_NUM_OPCS);
    assign num_banks   = 32'(`VX_CFG_NUM_GPR_BANKS);
    assign tensor_unit = 32'(EX_TCU);
    assign sfu_unit    = 32'(EX_SFU);
    assign queue_size  = 32'(`VX_CFG_TCU_WGMMA_QUEUE);
    assign desc_ur     = 32'(TCU_WG_DESC_UR);

    `STATIC_ASSERT (SIMD_COUNT == 1, ("the bench's instructions are one packet"))

    VX_decode_if     decode_if();
    VX_writeback_if  writeback_if();
    VX_tcu_acc_if    tcu_acc_if();
    VX_tcu_seq_if    tcu_seq_if();
    VX_dispatch_if   dispatch_if [NU]();

    `UNUSED_VAR ({in_warp, in_unit, in_cd, in_rs, in_rd, wb_warp, wb_rd})
    `UNUSED_VAR ({acc_rd_warp, acc_rd_reg, acc_wr_warp, acc_wr_reg, start_warp})
    `UNUSED_VAR (decode_if.ibuf_pop)

    // one slice drives its own warps only
    assign decode_if.ibuf_pop[`VX_CFG_NUM_WARPS-1:PER_ISSUE_WARPS] = '0;

    decode_t in_data;
    always @(*) begin
        in_data          = '0;
        in_data.wid      = NW_WIDTH'(32'(in_warp) * `VX_CFG_ISSUE_WIDTH);
        in_data.tmask    = in_tmask;
        in_data.PC       = PC_BITS'(in_tag);
        in_data.ex_type  = EX_BITS'(in_unit);
        if (in_kind == 2'd2) begin
            in_data.op_type = INST_OP_BITS'(INST_TCU_COMMIT);
        end
        if (in_kind == 2'd3) begin
            in_data.op_type = INST_OP_BITS'(INST_SFU_TMC);
        end
        if (in_kind == 2'd1) begin
            in_data.op_type                  = INST_OP_BITS'(INST_TCU_WGMMA);
            in_data.op_args.tcu.a_from_smem  = 1'b1;
            in_data.op_args.tcu.cd_nregs     = in_cd[1:0];
            in_data.op_args.tcu.fmt_s        = 5'd2;
            in_data.op_args.tcu.fmt_d        = in_f16 ? 5'd2 : 5'd0;
        end
        in_data.used_rs  = in_used;
        in_data.ur_rs    = in_ur;
        in_data.rs1      = NUM_REGS_BITS'(in_rs[0]);
        in_data.rs2      = NUM_REGS_BITS'(in_rs[1]);
        in_data.rs3      = NUM_REGS_BITS'(in_rs[2]);
        in_data.wb       = in_wb;
        in_data.rd       = NUM_REGS_BITS'(in_rd);
        in_data.wr_xregs = NUM_XREGS'(in_wr_ur) << XREG_UR;
    end
    assign decode_if.valid = in_valid;
    assign decode_if.data  = in_data;
    assign in_ready        = decode_if.ready;

    writeback_t result;
    always @(*) begin
        result          = '0;
        result.wis      = ISSUE_WIS_W'(wb_warp);
        result.eop_wis  = PER_ISSUE_WARPS'(1) << wb_warp;
        result.tmask    = wb_tmask;
        result.wb       = wb_wb;
        result.wr_xregs = NUM_XREGS'(wb_wr_ur) << XREG_UR;
        result.rd       = NUM_REGS_BITS'(wb_rd);
        for (integer l = 0; l < LANES; ++l) begin
            result.byteen[l] = {XLENB{wb_tmask[l]}} & wb_byteen;
        end
        result.data     = wb_data;
        result.sop      = 1'b1;
        result.eop      = 1'b1;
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
    assign tcu_acc_if.wr_last  = acc_wr_last;

    assign tcu_seq_if.start_valid = start_valid;
    assign tcu_seq_if.start_wis   = ISSUE_WIS_W'(start_warp);
    assign grp_valid              = tcu_seq_if.grp_valid;
    assign grp_warp               = 8'(tcu_seq_if.grp_wis);
    assign grp_number             = 8'(tcu_seq_if.grp_number);

    wire [ISSUE_WIS_W-1:0] slice_wis;
    wire [EX_BITS-1:0] slice_ex;
    assign issued_warp = 8'(slice_wis);
    assign issued_unit = 8'(slice_ex);

    VX_issue_slice #(
        .INSTANCE_ID ("slice")
    ) slice (
        .clk           (clk),
        .reset         (reset),
        .decode_if     (decode_if),
        .writeback_if  (writeback_if),
        .dispatch_if   (dispatch_if),
        .tcu_acc_if    (tcu_acc_if),
        .tcu_seq_if    (tcu_seq_if),
        .warp_drain    ('1),
        .warp_issued         (issued),
        .warp_issued_wis     (slice_wis),
        .warp_issued_ex      (slice_ex)
    );

    for (genvar e = 0; e < NU; ++e) begin : g_out
        assign out_valid[e] = dispatch_if[e].valid;
        assign out_tag[e]   = 32'(dispatch_if[e].data.PC);
        assign out_warp[e]  = 8'(dispatch_if[e].data.wis);
        assign out_data[e]  = {dispatch_if[e].data.rs3_data, dispatch_if[e].data.rs2_data, dispatch_if[e].data.rs1_data};
        assign dispatch_if[e].ready = out_ready[e];
        `UNUSED_VAR (dispatch_if[e].data)
    end

endmodule
