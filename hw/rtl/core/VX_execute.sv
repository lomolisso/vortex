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

module VX_execute import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter CORE_ID = 0
) (
    `SCOPE_IO_DECL

    input wire              clk,
    input wire              reset,

`ifdef PERF_ENABLE
    input sysmem_perf_t     sysmem_perf,
    input pipeline_perf_t   pipeline_perf,
`ifdef VX_CFG_EXT_TCU_ENABLE
    output tcu_perf_t       tcu_perf,
`endif
`endif

    // Per-block LSU client connections to VX_lsu_scheduler (at VX_core).
    // The dcache port (lsu_mem_if) lives at VX_core; execute exposes
    // only the LSU client interfaces.
    VX_lsu_sched_if.master lsu_client_if [`VX_CFG_NUM_LSU_BLOCKS],

    // Per LSU block, the release of warps stalled by an acquire AMO.
    VX_sched_unlock_if.master lsu_unlock_if [`VX_CFG_NUM_LSU_BLOCKS],
`ifdef VX_CFG_EXT_TCU_ENABLE
    // Per TCU block, the release of warps stalled by a wgmma wait_group.
    VX_sched_unlock_if.master tcu_unlock_if [`VX_CFG_NUM_TCU_BLOCKS],
`endif
    // Per LSU block, the retire of an mbarrier try_wait.
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0]               mbar_retire_valid,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][NW_WIDTH-1:0] mbar_retire_wid,
    // Per LSU block, the cp.async unit's local-memory port and wait_group release.
    VX_lsu_mem_if.master      cpa_lmem_if [`VX_CFG_NUM_LSU_BLOCKS],
    VX_sched_unlock_if.master cpa_unlock_if [`VX_CFG_NUM_LSU_BLOCKS],
    // Per LSU block and warp, a CTA fence has global writes to drain.
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_WARPS-1:0] lsu_warp_dirty,
    // Per LSU block and warp, no cp.async work left in the block's unit.
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_WARPS-1:0] cpa_idle,

    // dispatch interface
    VX_dispatch_if.slave    dispatch_if [NUM_EX_UNITS * `VX_CFG_ISSUE_WIDTH],

    // commit interface
    VX_commit_if.master     commit_if [NUM_EX_UNITS * `VX_CFG_ISSUE_WIDTH],

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dxa_req_bus_if.master dxa_req_bus_if,
    VX_txbar_bus_if.slave  dxa_txbar_bus_if,
`endif
`ifdef VX_CFG_EXT_DXA_ENABLE
    // each warp's CTA slot and the slots' generations, recorded by a DXA issue
    input wire [`VX_CFG_NUM_WARPS-1:0][NW_WIDTH-1:0] cta_warp_slot,
    input wire [`VX_CFG_NUM_WARPS-1:0][DXA_CTA_GEN_W-1:0] cta_slot_gen,
    // the DLMEM peer table's DXA read port, for cluster destinations
    output wire [NW_WIDTH-1:0]                       dxa_peer_rd_slot,
    input  dlmem_row_t                               dxa_peer_row,
    input wire [`VX_CFG_NUM_WARPS-1:0][`VX_CFG_LMEM_LOG_SIZE-1:0] dxa_peer_slot_base,
    input wire [`VX_CFG_LMEM_LOG_SIZE:0]             dxa_peer_stride,
`ifdef VX_CFG_EXT_TCU_ENABLE
    // each warp's CTA rank agrees with its warp id mod 4
    input wire [`VX_CFG_NUM_WARPS-1:0]               tcu_wg_rank_ok,
    // a CTA starts on this warp
    input wire                                       tcu_start_valid,
    input wire [NW_WIDTH-1:0]                        tcu_start_wid,
    // tensor micro-ops that leave issue
    input wire [`VX_CFG_ISSUE_WIDTH-1:0]             tcu_issue_valid,
    input wire [`VX_CFG_ISSUE_WIDTH-1:0][NW_WIDTH-1:0] tcu_issue_wid,
`endif
    // bulk_group operation progress from the socket DXA, and the waits' releases
    input wire                                       dxa_bg_compl_valid,
    input VX_dxa_pkg::dxa_bg_compl_t                 dxa_bg_compl,
    VX_sched_unlock_if.master                        bg_unlock_if,
    output wire [`VX_CFG_NUM_WARPS-1:0]              bg_rd_pending,
    output wire                                      bg_wr_pending,
`endif

`ifdef VX_CFG_EXT_TEX_ENABLE
    VX_tex_bus_if.master    tex_bus_if,
`endif


`ifdef VX_CFG_EXT_RASTER_ENABLE
    // FWD raster payload-stage write port (from the core-level distributor).
`endif

`ifdef VX_CFG_EXT_RTU_ENABLE
    VX_rtu_bus_if.master    rtu_bus_if,
    VX_sched_unlock_if.master sched_unlock_if,
`endif

    // scheduler interfaces
    VX_sched_csr_if.slave   sched_csr_if,
    VX_branch_ctl_if.master branch_ctl_if [`VX_CFG_NUM_ALU_BLOCKS],
    VX_warp_ctl_if.master   warp_ctl_if,

`ifdef VX_CFG_EXT_TCU_ENABLE
    // Tensor operand reads of the shared memory
    VX_sm_row_rd_if.master  tcu_row_if,
    // the accumulators at the register file
    VX_tcu_acc_if.master    tcu_acc_if [`VX_CFG_ISSUE_WIDTH],
`endif

    // DCR-CSR interface
    VX_dcr_csr_if           dcr_csr_if
);

`ifdef VX_CFG_EXT_F_ENABLE
    VX_fpu_csr_if fpu_csr_if[`VX_CFG_NUM_FPU_BLOCKS]();
`endif

    VX_alu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-alu", INSTANCE_ID)))
    ) alu_unit (
        .clk            (clk),
        .reset          (reset),
        .dispatch_if    (dispatch_if[EX_ALU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if      (commit_if[EX_ALU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .branch_ctl_if  (branch_ctl_if)
    );

    `SCOPE_IO_SWITCH (1);

    VX_lsu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-lsu", INSTANCE_ID))),
        .CORE_ID     (CORE_ID)
    ) lsu_unit (
        `SCOPE_IO_BIND  (0)
        .clk             (clk),
        .reset           (reset),
        .dispatch_if         (dispatch_if[EX_LSU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if           (commit_if[EX_LSU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .active_warps        (sched_csr_if.active_warps),
        .warp_dirty          (lsu_warp_dirty),
        .per_block_unlock_if (lsu_unlock_if),
        .mbar_retire_valid   (mbar_retire_valid),
        .mbar_retire_wid     (mbar_retire_wid),
        .per_block_cpa_lmem_if   (cpa_lmem_if),
        .per_block_cpa_unlock_if (cpa_unlock_if),
        .cpa_idle            (cpa_idle),
        .per_block_client_if (lsu_client_if)
    );

`ifdef VX_CFG_EXT_F_ENABLE
    VX_fpu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-fpu", INSTANCE_ID)))
    ) fpu_unit (
        .clk            (clk),
        .reset          (reset),
        .dispatch_if    (dispatch_if[EX_FPU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if      (commit_if[EX_FPU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .fpu_csr_if     (fpu_csr_if)
    );
`endif

`ifdef VX_CFG_EXT_TCU_ENABLE
    wire [`VX_CFG_NUM_WARPS-1:0][`VX_CFG_LMEM_LOG_SIZE-1:0] tcu_slot_base;
    for (genvar w = 0; w < `VX_CFG_NUM_WARPS; ++w) begin : g_tcu_slot_base
        assign tcu_slot_base[w] = dxa_peer_slot_base[cta_warp_slot[w]];
    end
    VX_tcu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-tcu", INSTANCE_ID)))
    ) tcu_unit (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .tcu_perf       (tcu_perf),
    `endif
        .tcu_row_if     (tcu_row_if),
        .tcu_slot_base  (tcu_slot_base),
        .tcu_wg_rank_ok (tcu_wg_rank_ok),
        .tcu_start_valid (tcu_start_valid),
        .tcu_start_wid  (tcu_start_wid),
        .tcu_issue_valid (tcu_issue_valid),
        .tcu_issue_wid  (tcu_issue_wid),
        .acc_if         (tcu_acc_if),
        .unlock_if      (tcu_unlock_if),
        .dispatch_if    (dispatch_if[EX_TCU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if      (commit_if[EX_TCU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH])
    );
`endif

    VX_sfu_unit #(
        .INSTANCE_ID (`SFORMATF(("%s-sfu", INSTANCE_ID))),
        .CORE_ID (CORE_ID)
    ) sfu_unit (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .sysmem_perf    (sysmem_perf),
        .pipeline_perf  (pipeline_perf),
    `endif
        .dispatch_if    (dispatch_if[EX_SFU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
        .commit_if      (commit_if[EX_SFU * `VX_CFG_ISSUE_WIDTH +: `VX_CFG_ISSUE_WIDTH]),
    `ifdef VX_CFG_EXT_F_ENABLE
        .fpu_csr_if     (fpu_csr_if),
    `endif
    `ifdef VX_CFG_EXT_DXA_ENABLE
        .dxa_req_bus_if (dxa_req_bus_if),
        .dxa_txbar_bus_if(dxa_txbar_bus_if),
    `endif
    `ifdef VX_CFG_EXT_DXA_ENABLE
        .cta_warp_slot  (cta_warp_slot),
        .cta_slot_gen   (cta_slot_gen),
        .dxa_peer_rd_slot (dxa_peer_rd_slot),
        .dxa_peer_row   (dxa_peer_row),
        .dxa_peer_slot_base (dxa_peer_slot_base),
        .dxa_peer_stride (dxa_peer_stride),
        .dxa_bg_compl_valid (dxa_bg_compl_valid),
        .dxa_bg_compl   (dxa_bg_compl),
        .bg_unlock_if   (bg_unlock_if),
        .bg_rd_pending  (bg_rd_pending),
        .bg_wr_pending  (bg_wr_pending),
    `endif
    `ifdef VX_CFG_EXT_TEX_ENABLE
        .tex_bus_if     (tex_bus_if),
    `endif
    `ifdef VX_CFG_EXT_RTU_ENABLE
        .rtu_bus_if     (rtu_bus_if),
        .sched_unlock_if (sched_unlock_if),
    `endif
        .sched_csr_if   (sched_csr_if),
        .warp_ctl_if    (warp_ctl_if),
        .dcr_csr_if     (dcr_csr_if)
    );

endmodule
