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

    // Operand reads of the shared memory
    VX_sm_row_rd_if.master   tcu_row_if,

    // Each warp's CTA local-memory slot base
    input wire [`VX_CFG_NUM_WARPS-1:0][`VX_CFG_LMEM_LOG_SIZE-1:0] tcu_slot_base,
    // each warp's CTA rank agrees with its warp id mod 4
    input wire [`VX_CFG_NUM_WARPS-1:0] tcu_wg_rank_ok,
    // Per block, the accumulators at the register file
    VX_tcu_acc_if.master     acc_if [`VX_CFG_ISSUE_WIDTH],
    // Per block, the scoreboard's counts of the WGMMAs
    VX_tcu_seq_if.master     seq_if [`VX_CFG_ISSUE_WIDTH],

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

    // Only a WMMA goes to the cores as an instruction. A WGMMA leaves its command
    // with the sequencer, a wait_group its number with the groups; they and
    // commit_group, which the groups have from the scoreboard, commit at once.
    VX_execute_if #(
        .data_t (tcu_execute_t)
    ) core_execute_if[BLOCK_SIZE]();

    VX_result_if #(
        .data_t (tcu_result_t)
    ) core_result_if[BLOCK_SIZE]();

    tcu_execute_t          lane_data [BLOCK_SIZE];
    wire [BLOCK_SIZE-1:0]  cmd_ready, cmd_fire, wgmma_fire;
    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_split
        wire is_wmma = (lane_execute_if[bi].data.op_type == INST_TCU_WMMA);
        assign lane_data[bi] = lane_execute_if[bi].data;
        assign core_execute_if[bi].valid = lane_execute_if[bi].valid && is_wmma;
        assign core_execute_if[bi].data  = lane_execute_if[bi].data;
        assign lane_execute_if[bi].ready = is_wmma ? core_execute_if[bi].ready : cmd_ready[bi];
        assign cmd_fire[bi]   = lane_execute_if[bi].valid && ~is_wmma && cmd_ready[bi];
        assign wgmma_fire[bi] = cmd_fire[bi] && (lane_execute_if[bi].data.op_type == INST_TCU_WGMMA);
    end

    // -----------------------------------------------------------------------
    // WGMMAs
    // -----------------------------------------------------------------------

    wire                                 wg_start_valid;
    wire [ISSUE_WIS_W-1:0]               wg_start_wis;
    wire                                 wg_op_valid;
    tcu_wg_op_t                          wg_op;
    wire [TCU_FMT_WIDTH-1:0]             wg_fmt_s;
    wire [BLOCK_SIZE-1:0][31:0][31:0]    wg_a;
    wire [15:0][31:0]                    wg_b;

    VX_tcu_wgmma #(
        .INSTANCE_ID (`SFORMATF(("%s-wgmma", INSTANCE_ID))),
        .BLOCK_SIZE  (BLOCK_SIZE)
    ) wgmma (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .tcu_perf       (tcu_perf),
    `endif
        .cmd_valid      (wgmma_fire),
        .cmd_data       (lane_data),
        .slot_base      (tcu_slot_base),
        .wg_rank_ok     (tcu_wg_rank_ok),
        .start_valid    (wg_start_valid),
        .start_wis      (wg_start_wis),
        .tcu_row_if     (tcu_row_if),
        .op_valid       (wg_op_valid),
        .op_data        (wg_op),
        .op_fmt_s       (wg_fmt_s),
        .op_a           (wg_a),
        .op_b           (wg_b)
    );

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_seq_if
        assign seq_if[bi].start_valid = wg_start_valid;
        assign seq_if[bi].start_wis   = wg_start_wis;
    end

    // -----------------------------------------------------------------------
    // TCU core instances
    // -----------------------------------------------------------------------

    for (genvar block_idx = 0; block_idx < BLOCK_SIZE; ++block_idx) begin : g_blocks
        VX_tcu_core #(
            .INSTANCE_ID (`SFORMATF(("%s-fused%0d", INSTANCE_ID, block_idx)))
        ) tcu_core (
            `SCOPE_IO_BIND (block_idx)
            .clk        (clk),
            .reset      (reset),
            .wg_valid   (wg_op_valid),
            .wg_op      (wg_op),
            .wg_fmt_s   (wg_fmt_s),
            .wg_a       (wg_a[block_idx]),
            .wg_b       (wg_b),
            .acc_if     (acc_if[block_idx]),
            .execute_if (core_execute_if[block_idx]),
            .result_if  (core_result_if[block_idx])
        );
    end

    // -----------------------------------------------------------------------
    // wgmma groups, and the commits of the instructions without a result, which
    // yield to the core results.
    // -----------------------------------------------------------------------

    VX_result_if #(
        .data_t (tcu_result_t)
    ) gather_result_if[BLOCK_SIZE]();

    for (genvar bi = 0; bi < BLOCK_SIZE; ++bi) begin : g_groups
        VX_tcu_groups #(
            .INSTANCE_ID (`SFORMATF(("%s-groups%0d", INSTANCE_ID, bi))),
            .BLOCK_ID    (bi)
        ) groups (
            .clk         (clk),
            .reset       (reset),
            .grp_valid   (seq_if[bi].grp_valid),
            .grp_wis     (seq_if[bi].grp_wis),
            .grp_number  (seq_if[bi].grp_number),
            .done_valid  (acc_if[bi].wr_valid && acc_if[bi].wr_last),
            .done_wis    (acc_if[bi].wr_wis),
            .wait_valid  (cmd_fire[bi] && (lane_data[bi].op_type == INST_TCU_WAIT)),
            .wait_wis    (wid_to_wis(lane_data[bi].header.wid)),
            .wait_n      (lane_data[bi].op_args.tcu.step_m[2:0]),
            .unlock_if   (unlock_if[bi])
        );

        reg          cmd_rsp_valid_r;
        tcu_header_t cmd_rsp_header_r;
        wire cmd_rsp_fire = cmd_rsp_valid_r && gather_result_if[bi].ready && ~core_result_if[bi].valid;
        assign cmd_ready[bi] = ~cmd_rsp_valid_r || cmd_rsp_fire;
        always @(posedge clk) begin
            if (reset) begin
                cmd_rsp_valid_r <= 1'b0;
            end else if (cmd_ready[bi]) begin
                cmd_rsp_valid_r <= cmd_fire[bi];
            end
            if (cmd_fire[bi]) begin
                cmd_rsp_header_r <= lane_data[bi].header;
            end
        end

        assign gather_result_if[bi].valid = core_result_if[bi].valid || cmd_rsp_valid_r;
        assign gather_result_if[bi].data  = core_result_if[bi].valid
            ? core_result_if[bi].data
            : tcu_result_t'({cmd_rsp_header_r, (NUM_LANES * `VX_CFG_XLEN)'(0)});
        assign core_result_if[bi].ready = gather_result_if[bi].ready;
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
