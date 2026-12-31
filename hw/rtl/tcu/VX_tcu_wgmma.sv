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

// The WGMMA side of the tensor unit: the warpgroup's operand fetch
// (VX_tcu_fetch) between the blocks' micro-ops and the shared memory, and the
// WGMMA performance counters.
//
// It observes the dispatch path and does not drive its ready: VX_tcu_unit
// passes operand_ready to each VX_tcu_core, which makes the handshake.

module VX_tcu_wgmma import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter         BLOCK_SIZE  = `VX_CFG_NUM_TCU_BLOCKS
) (
    input wire clk,
    input wire reset,

`ifdef PERF_ENABLE
    output tcu_perf_t                                                    tcu_perf,
`endif

    // Each block's micro-op.
    input  wire [BLOCK_SIZE-1:0]                                         exec_valid,
    input  wire [BLOCK_SIZE-1:0]                                         exec_ready,
    input  tcu_execute_t                                                 exec_data [BLOCK_SIZE],
    // Each warp's CTA local-memory slot base; descriptor addresses are
    // relative to it.
    input  wire [`VX_CFG_NUM_WARPS-1:0][`VX_CFG_LMEM_LOG_SIZE-1:0]       slot_base,
    // Each warp's CTA rank agrees with its warp id mod 4: the A rows come
    // from the TCU block index.
    input  wire [`VX_CFG_NUM_WARPS-1:0]                                  wg_rank_ok,
    // A CTA starts on this warp.
    input  wire                                                          start_valid,
    input  wire [NW_WIDTH-1:0]                                           start_wid,
    // The warps with a tensor micro-op between issue and their block.
    input  wire [`VX_CFG_NUM_WARPS-1:0]                                  coming,

    // Row reads of the shared memory.
    VX_sm_row_rd_if.master                                               tcu_row_if,

    // Each block's operands, ready with the micro-op at its input.
    output wire [BLOCK_SIZE-1:0][TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] operand_a,
    output wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] operand_b,
    output wire [BLOCK_SIZE-1:0]                                         operand_ready
);
    `UNUSED_SPARAM (INSTANCE_ID)

    `STATIC_ASSERT (`VX_CFG_XLEN == 64, ("a wgmma descriptor is 64 bits"))
    `STATIC_ASSERT (TCU_WG_A_DATA_SIZE == 32, ("a fetched A piece is 8 rows of 4 words"))
    `STATIC_ASSERT (TCU_WG_RS2_WIDTH == 32, ("a fetched B piece is 8 columns of 4 words"))

    wire [BLOCK_SIZE-1:0]                                  op_valid, op_first, op_fire;
    wire [BLOCK_SIZE-1:0][NW_WIDTH-1:0]                    op_wid;
    wire [BLOCK_SIZE-1:0][3:0]                             op_step_m, op_step_k;
    wire [BLOCK_SIZE-1:0][4:0]                             op_step_n;
    wire [BLOCK_SIZE-1:0][1:0]                             op_cd_nregs;
    wire [BLOCK_SIZE-1:0]                                  op_packed, op_esize16;
    wire [BLOCK_SIZE-1:0][63:0]                            op_desc_a, op_desc_b;
    wire [BLOCK_SIZE-1:0][`VX_CFG_LMEM_LOG_SIZE-1:0]       op_slot_base;
    wire [BLOCK_SIZE-1:0][31:0][31:0]                      op_a, op_b;

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_ops
        wire [TCU_FMT_WIDTH-1:0] fmt_s = exec_data[bi].op_args.tcu.fmt_s;
        assign op_valid[bi]     = exec_valid[bi] && (exec_data[bi].op_type == INST_TCU_WGMMA);
        assign op_fire[bi]      = op_valid[bi] && exec_ready[bi];
        assign op_first[bi]     = exec_data[bi].op_args.tcu.is_first_uop;
        assign op_wid[bi]       = exec_data[bi].header.wid;
        assign op_step_m[bi]    = exec_data[bi].op_args.tcu.step_m;
        assign op_step_n[bi]    = exec_data[bi].op_args.tcu.step_n;
        assign op_step_k[bi]    = exec_data[bi].op_args.tcu.step_k;
        assign op_cd_nregs[bi]  = exec_data[bi].op_args.tcu.cd_nregs;
        assign op_packed[bi]    = (exec_data[bi].op_args.tcu.fmt_d == TCU_FMT_WIDTH'(TCU_FP16_ID));
        assign op_esize16[bi]   = (fmt_s == TCU_FMT_WIDTH'(TCU_FP16_ID))
                               || (fmt_s == TCU_FMT_WIDTH'(TCU_BF16_ID));
        // The descriptors travel with the first micro-op only.
        assign op_desc_a[bi]    = 64'(exec_data[bi].rs1_data[0]);
        assign op_desc_b[bi]    = 64'(exec_data[bi].rs2_data[0]);
        assign op_slot_base[bi] = slot_base[exec_data[bi].header.wid];

        for (genvar i = 0; i < 32; ++i) begin : g_words
            assign operand_a[bi][i] = `VX_CFG_XLEN'(op_a[bi][i]);
            assign operand_b[bi][i] = `VX_CFG_XLEN'(op_b[bi][i]);
        end

        `RUNTIME_ASSERT(~op_fire[bi] || ~op_first[bi] || wg_rank_ok[op_wid[bi]],
            ("%t: H100 WGMMA needs each CTA's warps 4-aligned (wid=%0d)", $time, op_wid[bi]))
        `RUNTIME_ASSERT(~op_valid[bi] || exec_data[bi].op_args.tcu.a_from_smem,
            ("%t: WGMMA takes A from shared memory (wid=%0d)", $time, op_wid[bi]))
    end
`ifndef SIMULATION
    `UNUSED_VAR (wg_rank_ok)
`endif

    // The shared-memory window may be smaller than the array.
    localparam ROW_ADDRW = `VX_CFG_LMEM_LOG_SIZE - SM_SRAM_BOFF_W;
    wire [SM_SRAM_ROW_COLS-1:0][ROW_ADDRW-1:0] req_row;
    for (genvar c = 0; c < SM_SRAM_ROW_COLS; ++c) begin : g_req_row
        assign tcu_row_if.req_row[c] = SM_SRAM_ROW_W'(req_row[c]);
    end

    VX_tcu_fetch #(
        .INSTANCE_ID (`SFORMATF(("%s-fetch", INSTANCE_ID))),
        .LMEM_LOG    (`VX_CFG_LMEM_LOG_SIZE),
        .BLOCK_SIZE  (BLOCK_SIZE),
        .B_PIECES    (TCU_FETCH_B_PIECES),
        .ROW_COLS    (SM_SRAM_ROW_COLS),
        .ROW_ADDRW   (ROW_ADDRW),
        .TAG_WIDTH   (TCU_ROW_TAG_W)
    ) fetch (
        .clk           (clk),
        .reset         (reset),
    `ifdef PERF_ENABLE
        .perf_stalls   (tcu_perf.tbuf_stalls),
        .perf_hits     (tcu_perf.tbuf_cache_hits),
        .perf_reads    (tcu_perf.lmem_reads),
    `endif
        .start_valid   (start_valid),
        .start_wid     (start_wid),
        .coming        (coming),
        .op_valid      (op_valid),
        .op_first      (op_first),
        .op_wid        (op_wid),
        .op_step_m     (op_step_m),
        .op_step_n     (op_step_n),
        .op_step_k     (op_step_k),
        .op_cd_nregs   (op_cd_nregs),
        .op_packed     (op_packed),
        .op_esize16    (op_esize16),
        .op_desc_a     (op_desc_a),
        .op_desc_b     (op_desc_b),
        .op_slot_base  (op_slot_base),
        .op_fire       (op_fire),
        .op_ready      (operand_ready),
        .op_a          (op_a),
        .op_b          (op_b),
        .mem_req_valid (tcu_row_if.req_valid),
        .mem_req_row   (req_row),
        .mem_req_tag   (tcu_row_if.req_tag),
        .mem_req_ready (tcu_row_if.req_ready),
        .mem_rsp_valid (tcu_row_if.rsp_valid),
        .mem_rsp_data  (tcu_row_if.rsp_data),
        .mem_rsp_tag   (tcu_row_if.rsp_tag)
    );

`ifdef DBG_TRACE_TCU
    // Each fired WGMMA micro-op, for trace diffs against SimX.
    always @(posedge clk) begin
        if (!reset) begin
            for (int bi = 0; bi < BLOCK_SIZE; ++bi) begin
                if (op_fire[bi])
                    `TRACE(1, ("%t: tcutr uop b=%0d wid=%0d m=%0d n=%0d k=%0d\n", $time, bi,
                        op_wid[bi], op_step_m[bi], op_step_n[bi], op_step_k[bi]))
            end
        end
    end
`endif

`ifdef PERF_ENABLE
    logic wgmma_fire_b  [BLOCK_SIZE];
    logic wgmma_stall_b [BLOCK_SIZE];
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_wgmma_perf
        wire is_wgmma_p = (exec_data[bi].op_type == INST_TCU_WGMMA);
        assign wgmma_fire_b [bi] = exec_valid[bi] && exec_ready[bi] && is_wgmma_p;
        assign wgmma_stall_b[bi] = exec_valid[bi] && !exec_ready[bi] && is_wgmma_p;
    end

    logic [PERF_CTR_BITS-1:0] wgmma_instrs_ctr_r;
    logic [PERF_CTR_BITS-1:0] wgmma_stalls_ctr_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            wgmma_instrs_ctr_r <= '0;
            wgmma_stalls_ctr_r <= '0;
        end else begin
            for (int bi = 0; bi < BLOCK_SIZE; bi++) begin
                if (wgmma_fire_b[bi])  wgmma_instrs_ctr_r <= wgmma_instrs_ctr_r + PERF_CTR_BITS'(1);
                if (wgmma_stall_b[bi]) wgmma_stalls_ctr_r <= wgmma_stalls_ctr_r + PERF_CTR_BITS'(1);
            end
        end
    end
    assign tcu_perf.wgmma_instrs = wgmma_instrs_ctr_r;
    assign tcu_perf.wgmma_stalls = wgmma_stalls_ctr_r;
`endif

endmodule

