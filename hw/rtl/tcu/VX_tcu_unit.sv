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

module VX_tcu_unit import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    input wire              clk,
    input wire              reset,

`ifdef PERF_ENABLE
    output tcu_perf_t       tcu_perf,
`endif

    // Bank-parallel LMEM read port
    VX_mem_bus_if.master     tcu_lmem_if,

    // Each warp's CTA local-memory slot base
    input wire [`VX_CFG_NUM_WARPS-1:0][`VX_CFG_LMEM_LOG_SIZE-1:0] tcu_slot_base,
    // each warp's CTA rank agrees with its warp id mod 4
    input wire [`VX_CFG_NUM_WARPS-1:0] tcu_wg_rank_ok,

    // Per block, the release of a warp whose wgmma wait_group is satisfied.
    VX_sched_unlock_if.master unlock_if [`VX_CFG_NUM_TCU_BLOCKS],

    // Inputs
    VX_dispatch_if.slave    dispatch_if [`VX_CFG_ISSUE_WIDTH],

    // Outputs
    VX_commit_if.master     commit_if [`VX_CFG_ISSUE_WIDTH]
);
    localparam BLOCK_SIZE = `VX_CFG_NUM_TCU_BLOCKS;
    localparam NUM_LANES  = `VX_CFG_NUM_TCU_LANES;

    `STATIC_ASSERT (BLOCK_SIZE == `VX_CFG_ISSUE_WIDTH, ("must be full issue execution"));
    `STATIC_ASSERT (NUM_LANES == `VX_CFG_NUM_THREADS, ("must be full warp execution"));
    `SCOPE_IO_SWITCH (BLOCK_SIZE);

    VX_execute_if #(
        .data_t (tcu_execute_t)
    ) per_block_execute_if[BLOCK_SIZE]();

    // commit_group and wait_group are taken here, ahead of the AGU/core
    // split: they use no FEDP slot, tile buffer or metadata path.
    VX_execute_if #(
        .data_t (tcu_execute_t)
    ) lane_execute_if[BLOCK_SIZE]();

    VX_lane_dispatch #(
        .BLOCK_SIZE (BLOCK_SIZE),
        .NUM_LANES  (NUM_LANES),
        .OUT_BUF    (3)
    ) lane_dispatch (
        .clk        (clk),
        .reset      (reset),
        .dispatch_if(dispatch_if),
        .execute_if (lane_execute_if)
    );

    wire [BLOCK_SIZE-1:0] grp_req_fire;
    wire [BLOCK_SIZE-1:0] grp_req_ready;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_grp_split
        wire is_grp = (lane_execute_if[bi].data.op_type == INST_TCU_COMMIT)
                   || (lane_execute_if[bi].data.op_type == INST_TCU_WAIT);
        assign per_block_execute_if[bi].valid = lane_execute_if[bi].valid && ~is_grp;
        assign per_block_execute_if[bi].data  = lane_execute_if[bi].data;
        assign lane_execute_if[bi].ready = is_grp ? grp_req_ready[bi] : per_block_execute_if[bi].ready;
        assign grp_req_fire[bi] = lane_execute_if[bi].valid && is_grp && grp_req_ready[bi];
    end

    VX_result_if #(
        .data_t (tcu_result_t)
    ) per_block_result_if[BLOCK_SIZE]();

    VX_execute_if #(
        .data_t (tcu_execute_t)
    ) core_execute_if[BLOCK_SIZE]();

    VX_result_if #(
        .data_t (tcu_result_t)
    ) core_result_if[BLOCK_SIZE]();

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_split
        assign core_execute_if[bi].valid = per_block_execute_if[bi].valid;
        assign core_execute_if[bi].data  = per_block_execute_if[bi].data;
        assign per_block_execute_if[bi].ready = core_execute_if[bi].ready;
    end

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_result_passthru
        assign per_block_result_if[bi].valid = core_result_if[bi].valid;
        assign per_block_result_if[bi].data  = core_result_if[bi].data;
        assign core_result_if[bi].ready      = per_block_result_if[bi].ready;
    end

    // -----------------------------------------------------------------------
    // WGMMA feature (orchestrator): VX_tcu_tbuf + VX_tcu_lockstep + perf.
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0]                                          exec_valid_w;
    wire [BLOCK_SIZE-1:0]                                          exec_ready_w;
    tcu_execute_t                                                  exec_data_w [BLOCK_SIZE];
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_obs
        assign exec_valid_w[bi]    = core_execute_if[bi].valid;
        assign exec_ready_w[bi]    = core_execute_if[bi].ready;
        assign exec_data_w[bi]     = core_execute_if[bi].data;
    end

    wire [BLOCK_SIZE-1:0][TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] tbuf_rs1_data;
    wire [BLOCK_SIZE-1:0][TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] tbuf_rs2_data;
    wire [BLOCK_SIZE-1:0]                                         tbuf_ready_eff;

    VX_tcu_wgmma #(
        .INSTANCE_ID (`SFORMATF(("%s-wgmma", INSTANCE_ID))),
        .BLOCK_SIZE  (BLOCK_SIZE)
    ) wgmma (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .tcu_perf       (tcu_perf),
    `endif
        .exec_valid     (exec_valid_w),
        .exec_ready     (exec_ready_w),
        .exec_data      (exec_data_w),
        .slot_base      (tcu_slot_base),
        .wg_rank_ok     (tcu_wg_rank_ok),
        .tcu_lmem_if    (tcu_lmem_if),
        .tbuf_rs1_data  (tbuf_rs1_data),
        .tbuf_rs2_data  (tbuf_rs2_data),
        .tbuf_ready_eff (tbuf_ready_eff)
    );

    // -----------------------------------------------------------------------
    // TCU core instances
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0] wg_last_retire;

    for (genvar block_idx = 0; block_idx < BLOCK_SIZE; ++block_idx) begin : g_blocks
        VX_tcu_core #(
            .INSTANCE_ID (`SFORMATF(("%s-fused%0d", INSTANCE_ID, block_idx)))
        ) tcu_core (
            `SCOPE_IO_BIND (block_idx)
            .clk        (clk),
            .reset      (reset),
            .tbuf_rs1_data (tbuf_rs1_data[block_idx]),
            .tbuf_rs2_data (tbuf_rs2_data[block_idx]),
            .tbuf_ready    (tbuf_ready_eff[block_idx]),
            .wg_last_retire (wg_last_retire[block_idx]),
            .execute_if (core_execute_if[block_idx]),
            .result_if  (core_result_if[block_idx])
        );
    end

    // -----------------------------------------------------------------------
    // wgmma groups: per-block trackers and the commit/wait results, which
    // yield to the core results.
    // -----------------------------------------------------------------------

    VX_result_if #(
        .data_t (tcu_result_t)
    ) gather_result_if[BLOCK_SIZE]();

    wire [BLOCK_SIZE-1:0][PER_ISSUE_WARPS-1:0][5:0] grp_done_cnt;

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_groups
        wire is_wgmma_op = (core_execute_if[bi].data.op_type == INST_TCU_WGMMA);
        wire wg_issue = core_execute_if[bi].valid && core_execute_if[bi].ready
                     && is_wgmma_op && core_execute_if[bi].data.op_args.tcu.is_first_uop;

        VX_tcu_groups #(
            .INSTANCE_ID (`SFORMATF(("%s-groups%0d", INSTANCE_ID, bi))),
            .BLOCK_ID    (bi)
        ) groups (
            .clk         (clk),
            .reset       (reset),
            .issue_valid (wg_issue),
            .issue_wid   (core_execute_if[bi].data.header.wid),
            .done_valid  (wg_last_retire[bi]),
            .done_wid    (core_result_if[bi].data.header.wid),
            .req_valid   (grp_req_fire[bi]),
            .req_is_wait (lane_execute_if[bi].data.op_type == INST_TCU_WAIT),
            .req_wid     (lane_execute_if[bi].data.header.wid),
            .req_n       (lane_execute_if[bi].data.op_args.tcu.step_m[2:0]),
            .done_cnt    (grp_done_cnt[bi]),
            .done_cnt_all(grp_done_cnt),
            .unlock_if   (unlock_if[bi])
        );

        // commit and wait retire without a result
        reg          grp_rsp_valid_r;
        tcu_header_t grp_rsp_header_r;
        wire grp_rsp_fire = grp_rsp_valid_r && gather_result_if[bi].ready && ~per_block_result_if[bi].valid;
        assign grp_req_ready[bi] = ~grp_rsp_valid_r || grp_rsp_fire;
        always @(posedge clk) begin
            if (reset) begin
                grp_rsp_valid_r <= 1'b0;
            end else if (grp_req_ready[bi]) begin
                grp_rsp_valid_r <= grp_req_fire[bi];
            end
            if (grp_req_fire[bi]) begin
                grp_rsp_header_r <= lane_execute_if[bi].data.header;
            end
        end

        assign gather_result_if[bi].valid = per_block_result_if[bi].valid || grp_rsp_valid_r;
        assign gather_result_if[bi].data  = per_block_result_if[bi].valid
            ? per_block_result_if[bi].data
            : tcu_result_t'({grp_rsp_header_r, (NUM_LANES * `VX_CFG_XLEN)'(0)});
        assign per_block_result_if[bi].ready = gather_result_if[bi].ready;
    end

    // -----------------------------------------------------------------------
    // Lane gather
    // -----------------------------------------------------------------------

    VX_lane_gather #(
        .BLOCK_SIZE (BLOCK_SIZE),
        .NUM_LANES  (NUM_LANES),
        .OUT_BUF    (3)
    ) lane_gather (
        .clk       (clk),
        .reset     (reset),
        .result_if (gather_result_if),
        .commit_if (commit_if)
    );

endmodule
