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

// The WGMMA sequencer with plain ports: commands in, row reads out, micro-ops
// out. The operands are not looked at (hw/unittest/tcu_fetch does).

module VX_tcu_wgmma_top import VX_gpu_pkg::*, VX_tcu_pkg::*; (
    input  wire             clk,
    input  wire             reset,

    input  wire [3:0]       cmd_valid,
    input  wire [3:0][7:0]  cmd_wis,
    input  wire [3:0]       cmd_f16,     // packed f16 accumulators, else f32
    input  wire [3:0][1:0]  cmd_nregs,   // 8, 16, 32 registers
    input  wire [3:0][63:0] cmd_desc_a,
    input  wire [3:0][63:0] cmd_desc_b,

    output wire             start_valid,
    output wire [7:0]       start_wis,

    output wire             req_valid,
    input  wire             req_ready,
    output wire [31:0]      req_tag,
    input  wire             rsp_valid,
    input  wire [31:0]      rsp_tag,

    output wire             op_valid,
    output wire [7:0]       op_wis,
    output wire [7:0]       op_reg,
    output wire             op_f16,
    output wire             op_high,
    output wire             op_last,

    output wire [7:0]       num_warps,
    output wire [7:0]       places,
    output wire [7:0]       acc_latency
);
    tcu_execute_t cmd_data [4];
    always_comb begin
        for (integer b = 0; b < 4; ++b) begin
            cmd_data[b] = '0;
            cmd_data[b].header.wid   = wis_to_wid(ISSUE_WIS_W'(cmd_wis[b]), ISSUE_ISW_W'(b));
            cmd_data[b].header.tmask = '1;
            cmd_data[b].op_args.tcu.a_from_smem = 1'b1;
            cmd_data[b].op_args.tcu.cd_nregs    = cmd_nregs[b];
            cmd_data[b].op_args.tcu.fmt_s       = TCU_FMT_WIDTH'(TCU_FP16_ID);
            cmd_data[b].op_args.tcu.fmt_d       = cmd_f16[b] ? TCU_FMT_WIDTH'(TCU_FP16_ID) : TCU_FMT_WIDTH'(TCU_FP32_ID);
            cmd_data[b].rs1_data[0] = cmd_desc_a[b];
            cmd_data[b].rs2_data[0] = cmd_desc_b[b];
        end
    end

    VX_sm_row_rd_if #(
        .TAG_WIDTH (TCU_ROW_TAG_W)
    ) row_if();

    assign req_valid        = row_if.req_valid;
    assign req_tag          = 32'(row_if.req_tag);
    assign row_if.req_ready = req_ready;
    assign row_if.rsp_valid = rsp_valid;
    assign row_if.rsp_tag   = TCU_ROW_TAG_W'(rsp_tag);
    assign row_if.rsp_data  = '0;
    `UNUSED_VAR ({row_if.req_row, rsp_tag, cmd_wis})

    wire [ISSUE_WIS_W-1:0] start_wis_w;
    tcu_wg_op_t op;

    VX_tcu_wgmma #(
        .INSTANCE_ID ("wgmma")
    ) wgmma (
        .clk         (clk),
        .reset       (reset),
        .cmd_valid   (cmd_valid),
        .cmd_data    (cmd_data),
        .slot_base   ('0),
        .wg_rank_ok  ('1),
        .start_valid (start_valid),
        .start_wis   (start_wis_w),
        .tcu_row_if  (row_if),
        .op_valid    (op_valid),
        .op_data     (op),
        `UNUSED_PIN (op_fmt_s),
        `UNUSED_PIN (op_a),
        `UNUSED_PIN (op_b)
    );

    assign start_wis = 8'(start_wis_w);
    assign op_wis    = 8'(op.wis);
    assign op_reg    = 8'(op.regno);
    assign op_f16    = op.f16;
    assign op_high   = op.high;
    assign op_last   = op.last;

    assign num_warps   = 8'(PER_ISSUE_WARPS);
    assign places      = 8'(`VX_CFG_TCU_WGMMA_QUEUE);
    assign acc_latency = 8'(TCU_ACC_LATENCY);

endmodule
