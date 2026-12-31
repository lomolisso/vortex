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
`include "VX_cache_define.vh"

// One partition: its GPCs (VX_cluster), its L2 blocks (VX_l2_block) and the lanes
// between the switches at their ends (VX_noc_lanes); everything else is wired
// through without a register. Without the crossbars each GPC keeps its own L2 and
// there are no L2 blocks.
module VX_partition import VX_gpu_pkg::*, VX_tlb_pkg::*; #(
`ifdef VX_CFG_NOC_XBAR_ENABLE
    parameter HUB_REQ_DATAW = 1,
    parameter HUB_RSP_DATAW = 1,
`endif
    parameter PARTITION_ID = 0
) (
    `SCOPE_IO_DECL

    input  wire                 clk,
    input  wire                 reset,

`ifdef PERF_ENABLE
    input sysmem_perf_t         sysmem_perf,
`endif

    VX_dcr_bus_if.slave         dcr_bus_if [GPCS_PER_PARTITION],

`ifdef VX_CFG_NOC_XBAR_ENABLE
    VX_mem_bus_if.master        mem_bus_if [SLICES_PER_PARTITION * L2_MEM_PORTS],

    // System memory and I/O, one lane per slice in each direction.
    output wire [SLICES_PER_PARTITION-1:0] hub_req_valid,
    output wire [SLICES_PER_PARTITION-1:0] hub_req_head,
    output wire [SLICES_PER_PARTITION-1:0] hub_req_tail,
    output wire [SLICES_PER_PARTITION-1:0][HUB_REQ_DATAW-1:0] hub_req_data,
    input  wire [SLICES_PER_PARTITION-1:0] hub_req_ready,
    input  wire [SLICES_PER_PARTITION-1:0] hub_rsp_valid,
    input  wire [SLICES_PER_PARTITION-1:0][HUB_RSP_DATAW-1:0] hub_rsp_data,
    output wire [SLICES_PER_PARTITION-1:0] hub_rsp_ready,
`else
    VX_mem_bus_if.master        mem_bus_if [GPCS_PER_PARTITION * L2_MEM_PORTS],
`endif

    VX_kmu_bus_if.slave         kmu_bus_if [GPCS_PER_PARTITION],

`ifdef VX_CFG_EXT_RASTER_ENABLE
    VX_raster_launch_if.slave   raster_launch_if [GPCS_PER_PARTITION],
`endif

    input  wire                 gang_mode,
    input  wire [GPCS_PER_PARTITION-1:0] alloc_valid,
    input  wire [GANG_ID_W-1:0] alloc_gang,
    input  wire [GANG_EPOCH_W-1:0] alloc_epoch,
    input  wire [DLMEM_K_W-1:0] alloc_k,
    output wire [GPCS_PER_PARTITION-1:0] done_valid,
    output dlmem_cta_done_t [GPCS_PER_PARTITION-1:0] done_data,
    output wire [GPCS_PER_PARTITION-1:0][DLMEM_NUM_GANGS-1:0] rel_pend,

`ifdef VX_CFG_VM_ENABLE
    input  wire [`VX_CFG_XLEN-1:0] mmu_satp,
    VX_tlb_bus_if.master        dev_ptw_if [GPCS_PER_PARTITION],
    VX_mem_bus_if.slave         dev_ptw_mem_if [GPCS_PER_PARTITION],
    input  wire                 mmu_flush_req,
    output wire [GPCS_PER_PARTITION-1:0] mmu_flush_done,
`endif

    output wire [GPCS_PER_PARTITION-1:0] busy
);

`ifdef SCOPE
    localparam scope_cluster = 0;
    `SCOPE_IO_SWITCH (GPCS_PER_PARTITION);
`endif

    `HIER_ROW (("HIER VX_partition %0d in Vortex 0: %0d VX_cluster, %0d VX_l2_block",
        PARTITION_ID, GPCS_PER_PARTITION, (`VX_CFG_NOC_XBAR_ENABLED != 0) ? L2_BLOCKS_PER_PARTITION : 0))

`ifdef VX_CFG_NOC_XBAR_ENABLE
    // Every SM reaches every L2 slice of the partition: lanes from each CPC to each MP.
    localparam LANE_CPCS = VX_noc_lane_pkg::NUM_CPCS;
    localparam LANE_MPS  = VX_noc_lane_pkg::NUM_MPS;
    localparam CPC_LANES = VX_noc_lane_pkg::CPC_LANES;
    localparam MP_LANES  = VX_noc_lane_pkg::MP_LANES;

    VX_noc_lane_pkg::req_lane_t [LANE_CPCS-1:0][CPC_LANES-1:0] cpc_req;
    VX_noc_lane_pkg::rsp_lane_t [LANE_CPCS-1:0][CPC_LANES-1:0] cpc_rsp;
    VX_noc_lane_pkg::req_lane_t [LANE_MPS-1:0][MP_LANES-1:0]   mp_req;
    VX_noc_lane_pkg::rsp_lane_t [LANE_MPS-1:0][MP_LANES-1:0]   mp_rsp;
    wire [LANE_CPCS-1:0][CPC_LANES-1:0] cpc_rsp_credit;
    wire [LANE_MPS-1:0][MP_LANES-1:0]   mp_rsp_credit;
    wire [LANE_CPCS-1:0][CPC_LANES-1:0][VX_noc_lane_pkg::REQ_CREDITW-1:0] cpc_req_credit;
    wire [LANE_MPS-1:0][MP_LANES-1:0][VX_noc_lane_pkg::REQ_CREDITW-1:0]   mp_req_credit;

    wire [L2_BLOCKS_PER_PARTITION-1:0] block_busy;
    wire [GPCS_PER_PARTITION-1:0] gpc_busy;

    // The link between partitions: requests that arrive over it and their replies,
    // requests that leave through the slice they entered and what comes back.
    wire [SLICES_PER_PARTITION-1:0] link_req_valid;
    wire [SLICES_PER_PARTITION-1:0] link_req_head;
    wire [SLICES_PER_PARTITION-1:0] link_req_tail;
    VX_noc_pkg::noc_req_flit_t [SLICES_PER_PARTITION-1:0] link_req_flit;
    wire [SLICES_PER_PARTITION-1:0] link_req_ready;
    wire [SLICES_PER_PARTITION-1:0] link_rsp_valid;
    wire [SLICES_PER_PARTITION-1:0] link_rsp_head;
    wire [SLICES_PER_PARTITION-1:0] link_rsp_tail;
    VX_noc_pkg::noc_rsp_flit_t [SLICES_PER_PARTITION-1:0] link_rsp_flit;
    wire [SLICES_PER_PARTITION-1:0] link_rsp_ready;
    wire [SLICES_PER_PARTITION-1:0] link_fwd_valid;
    wire [SLICES_PER_PARTITION-1:0] link_fwd_head;
    wire [SLICES_PER_PARTITION-1:0] link_fwd_tail;
    VX_noc_pkg::noc_req_flit_t [SLICES_PER_PARTITION-1:0] link_fwd_flit;
    wire [SLICES_PER_PARTITION-1:0] link_fwd_ready;
    wire [SLICES_PER_PARTITION-1:0] link_lrsp_valid;
    wire [SLICES_PER_PARTITION-1:0] link_lrsp_head;
    wire [SLICES_PER_PARTITION-1:0] link_lrsp_tail;
    VX_noc_pkg::noc_rsp_flit_t [SLICES_PER_PARTITION-1:0] link_lrsp_flit;
    wire [SLICES_PER_PARTITION-1:0] link_lrsp_ready;

    // There is one partition so far: the slices' side of the link ends here.
    `STATIC_ASSERT(NUM_PARTITIONS == 1, ("the link between partitions is not built"))
    assign link_req_valid  = '0;
    assign link_req_head   = '0;
    assign link_req_tail   = '0;
    assign link_req_flit   = '0;
    assign link_rsp_ready  = '1;
    assign link_fwd_ready  = '1;
    assign link_lrsp_valid = '0;
    assign link_lrsp_head  = '0;
    assign link_lrsp_tail  = '0;
    assign link_lrsp_flit  = '0;
    `UNUSED_VAR ({link_req_ready, link_rsp_valid, link_rsp_head, link_rsp_tail, link_rsp_flit})
    `UNUSED_VAR ({link_fwd_valid, link_fwd_head, link_fwd_tail, link_fwd_flit, link_lrsp_ready})

`ifdef PERF_ENABLE
    cache_perf_t [SLICES_PER_PARTITION-1:0] slice_perf;
    cache_perf_t  l2_perf;
    `PERF_CACHE_ADD (l2_perf, slice_perf, SLICES_PER_PARTITION)
    sysmem_perf_t part_sysmem_perf;
    always @(*) begin
        part_sysmem_perf = sysmem_perf;
        part_sysmem_perf.l2cache = l2_perf;
    end
`endif

    wire [LANE_CPCS-1:0][CPC_LANES-1:0] cpc_req_valid, cpc_req_head, cpc_req_tail;
    wire [LANE_CPCS-1:0][CPC_LANES-1:0][VX_noc_lane_pkg::REQ_BEATW-1:0] cpc_req_data;
    wire [LANE_CPCS-1:0][CPC_LANES-1:0] cpc_rsp_valid, cpc_rsp_head, cpc_rsp_tail;
    wire [LANE_CPCS-1:0][CPC_LANES-1:0][VX_noc_lane_pkg::RSP_BEATW-1:0] cpc_rsp_data;
    wire [LANE_MPS-1:0][MP_LANES-1:0] mp_req_valid, mp_req_head, mp_req_tail;
    wire [LANE_MPS-1:0][MP_LANES-1:0][VX_noc_lane_pkg::REQ_BEATW-1:0] mp_req_data;
    wire [LANE_MPS-1:0][MP_LANES-1:0] mp_rsp_valid, mp_rsp_head, mp_rsp_tail;
    wire [LANE_MPS-1:0][MP_LANES-1:0][VX_noc_lane_pkg::RSP_BEATW-1:0] mp_rsp_data;

    for (genvar c = 0; c < LANE_CPCS; ++c) begin : g_cpc_lanes
        for (genvar l = 0; l < CPC_LANES; ++l) begin : g_lane
            assign {cpc_req_valid[c][l], cpc_req_head[c][l], cpc_req_tail[c][l], cpc_req_data[c][l]} = cpc_req[c][l];
            assign cpc_rsp[c][l] = {cpc_rsp_valid[c][l], cpc_rsp_head[c][l], cpc_rsp_tail[c][l], cpc_rsp_data[c][l]};
        end
    end
    for (genvar m = 0; m < LANE_MPS; ++m) begin : g_mp_lanes
        for (genvar l = 0; l < MP_LANES; ++l) begin : g_lane
            assign mp_req[m][l] = {mp_req_valid[m][l], mp_req_head[m][l], mp_req_tail[m][l], mp_req_data[m][l]};
            assign {mp_rsp_valid[m][l], mp_rsp_head[m][l], mp_rsp_tail[m][l], mp_rsp_data[m][l]} = mp_rsp[m][l];
        end
    end

    VX_noc_lanes #(
        .NUM_CPCS  (LANE_CPCS),
        .NUM_MPS   (LANE_MPS),
        .LANES     (VX_noc_lane_pkg::LANES),
        .STAGES    (`VX_CFG_NOC_STAGES_LANE),
        .REQ_BEATW (VX_noc_lane_pkg::REQ_BEATW),
        .RSP_BEATW (VX_noc_lane_pkg::RSP_BEATW),
        .REQ_CREDITW (VX_noc_lane_pkg::REQ_CREDITW),
        .CLK_DIV   (`VX_CFG_NOC_LINK_CLK_DIV),
        .CLK_MUL   (`VX_CFG_NOC_LINK_CLK_MUL)
    ) lanes (
        .clk            (clk),
        .reset          (reset),
        .cpc_req_valid  (cpc_req_valid),
        .cpc_req_head   (cpc_req_head),
        .cpc_req_tail   (cpc_req_tail),
        .cpc_req_data   (cpc_req_data),
        .cpc_req_credit (cpc_req_credit),
        .mp_req_valid   (mp_req_valid),
        .mp_req_head    (mp_req_head),
        .mp_req_tail    (mp_req_tail),
        .mp_req_data    (mp_req_data),
        .mp_req_credit  (mp_req_credit),
        .mp_rsp_valid   (mp_rsp_valid),
        .mp_rsp_head    (mp_rsp_head),
        .mp_rsp_tail    (mp_rsp_tail),
        .mp_rsp_data    (mp_rsp_data),
        .mp_rsp_credit  (mp_rsp_credit),
        .cpc_rsp_valid  (cpc_rsp_valid),
        .cpc_rsp_head   (cpc_rsp_head),
        .cpc_rsp_tail   (cpc_rsp_tail),
        .cpc_rsp_data   (cpc_rsp_data),
        .cpc_rsp_credit (cpc_rsp_credit),
        `UNUSED_PIN     (req_beat),
        `UNUSED_PIN     (rsp_beat)
    );

    for (genvar b = 0; b < L2_BLOCKS_PER_PARTITION; ++b) begin : g_l2_blocks
        // sv2v cannot resolve a slice of a port array as a modport binding.
        VX_mem_bus_if #(
            .DATA_SIZE (L2_SECTOR_SIZE),
            .TAG_WIDTH (L2_MEM_TAG_WIDTH)
        ) block_mem_bus_if[SLICES_PER_L2_BLOCK * L2_MEM_PORTS]();

        for (genvar m = 0; m < SLICES_PER_L2_BLOCK * L2_MEM_PORTS; ++m) begin : g_mem
            `ASSIGN_VX_MEM_BUS_IF (mem_bus_if[b * SLICES_PER_L2_BLOCK * L2_MEM_PORTS + m], block_mem_bus_if[m]);
        end

        VX_l2_block #(
            .INSTANCE_ID   (`SFORMATF(("partition%0d", PARTITION_ID))),
            .PARTITION_ID  (PARTITION_ID),
            .L2_BLOCK_ID   (b),
            .HUB_REQ_DATAW (HUB_REQ_DATAW),
            .HUB_RSP_DATAW (HUB_RSP_DATAW)
        ) l2_block (
            .clk              (clk),
            .reset            (reset),
            .lane_req         (mp_req[b * MPS_PER_L2_BLOCK +: MPS_PER_L2_BLOCK]),
            .lane_req_credit  (mp_req_credit[b * MPS_PER_L2_BLOCK +: MPS_PER_L2_BLOCK]),
            .lane_rsp         (mp_rsp[b * MPS_PER_L2_BLOCK +: MPS_PER_L2_BLOCK]),
            .lane_rsp_credit  (mp_rsp_credit[b * MPS_PER_L2_BLOCK +: MPS_PER_L2_BLOCK]),
            .link_req_valid   (link_req_valid[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_req_head    (link_req_head[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_req_tail    (link_req_tail[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_req_flit    (link_req_flit[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_req_ready   (link_req_ready[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_rsp_valid   (link_rsp_valid[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_rsp_head    (link_rsp_head[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_rsp_tail    (link_rsp_tail[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_rsp_flit    (link_rsp_flit[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_rsp_ready   (link_rsp_ready[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_fwd_valid   (link_fwd_valid[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_fwd_head    (link_fwd_head[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_fwd_tail    (link_fwd_tail[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_fwd_flit    (link_fwd_flit[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_fwd_ready   (link_fwd_ready[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_lrsp_valid  (link_lrsp_valid[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_lrsp_head   (link_lrsp_head[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_lrsp_tail   (link_lrsp_tail[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_lrsp_flit   (link_lrsp_flit[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .link_lrsp_ready  (link_lrsp_ready[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .hub_req_valid    (hub_req_valid[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .hub_req_head     (hub_req_head[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .hub_req_tail     (hub_req_tail[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .hub_req_data     (hub_req_data[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .hub_req_ready    (hub_req_ready[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .hub_rsp_valid    (hub_rsp_valid[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .hub_rsp_data     (hub_rsp_data[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
            .hub_rsp_ready    (hub_rsp_ready[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
        `ifdef PERF_ENABLE
            .slice_perf       (slice_perf[b * SLICES_PER_L2_BLOCK +: SLICES_PER_L2_BLOCK]),
        `endif
            .mem_bus_if       (block_mem_bus_if),
            .busy             (block_busy[b])
        );
    end

    assign busy = gpc_busy | GPCS_PER_PARTITION'(| block_busy);
`endif

    for (genvar g = 0; g < GPCS_PER_PARTITION; ++g) begin : g_clusters

        localparam CLUSTER_ID = PARTITION_ID * GPCS_PER_PARTITION + g;

    `ifndef VX_CFG_NOC_XBAR_ENABLE
        // A GPC is its own SimX execution domain in H100 builds: its memory
        // buses leave it through a register stage, as in SimX.
        VX_mem_bus_if #(
            .DATA_SIZE (L2_SECTOR_SIZE),
            .TAG_WIDTH (L3_TAG_WIDTH)
        ) gpc_mem_bus_if[L2_MEM_PORTS]();

        for (genvar m = 0; m < L2_MEM_PORTS; ++m) begin : g_mem_boundary
            VX_gpc_boundary #(
                .DATA_SIZE (L2_SECTOR_SIZE),
                .TAG_WIDTH (L3_TAG_WIDTH)
            ) mem_boundary (
                .clk        (clk),
                .reset      (reset),
                .bus_in_if  (gpc_mem_bus_if[m]),
                .bus_out_if (mem_bus_if[g * L2_MEM_PORTS + m])
            );
        end
    `endif

    `ifdef VX_CFG_VM_ENABLE
        localparam PTW_MEM_DATA_SIZE = (PTW_ON_L2 != 0) ? `VX_CFG_L1_LINE_SIZE : L2_SECTOR_SIZE;
        localparam PTW_MEM_TAG_WIDTH = (PTW_ON_L2 != 0) ? L2_TAG_WIDTH : L3_TAG_WIDTH;

        VX_mem_bus_if #(
            .DATA_SIZE (PTW_MEM_DATA_SIZE),
            .TAG_WIDTH (PTW_MEM_TAG_WIDTH)
        ) gpc_ptw_mem_if();

        VX_gpc_boundary #(
            .DATA_SIZE (PTW_MEM_DATA_SIZE),
            .TAG_WIDTH (PTW_MEM_TAG_WIDTH)
        ) ptw_boundary (
            .clk        (clk),
            .reset      (reset),
            .bus_in_if  (dev_ptw_mem_if[g]),
            .bus_out_if (gpc_ptw_mem_if)
        );
    `endif

        // sv2v cannot resolve a slice of a port array as a modport binding, so
        // the cluster's array ports go through local arrays.
        VX_kmu_bus_if gpc_kmu_bus_if[1]();
        assign gpc_kmu_bus_if[0].valid = kmu_bus_if[g].valid;
        assign gpc_kmu_bus_if[0].kind  = kmu_bus_if[g].kind;
        assign gpc_kmu_bus_if[0].eop   = kmu_bus_if[g].eop;
        assign gpc_kmu_bus_if[0].dest  = kmu_bus_if[g].dest;
        assign gpc_kmu_bus_if[0].data  = kmu_bus_if[g].data;
        assign gpc_kmu_bus_if[0].pin   = kmu_bus_if[g].pin;
        assign kmu_bus_if[g].ready = gpc_kmu_bus_if[0].ready;

    `ifdef VX_CFG_EXT_RASTER_ENABLE
        VX_raster_launch_if gpc_raster_launch_if[1]();
        assign gpc_raster_launch_if[0].valid = raster_launch_if[g].valid;
        assign raster_launch_if[g].ready = gpc_raster_launch_if[0].ready;
    `endif

        VX_cluster #(
            .CLUSTER_ID (CLUSTER_ID),
            .INSTANCE_ID (`SFORMATF(("cluster%0d", CLUSTER_ID)))
        ) cluster (
            `SCOPE_IO_BIND (scope_cluster + g)

            .clk                (clk),
            .reset              (reset),

        `ifdef PERF_ENABLE
        `ifdef VX_CFG_NOC_XBAR_ENABLE
            .sysmem_perf        (part_sysmem_perf),
        `else
            .sysmem_perf        (sysmem_perf),
        `endif
        `endif

            .dcr_bus_if         (dcr_bus_if[g]),

        `ifdef VX_CFG_NOC_XBAR_ENABLE
            .lane_req           (cpc_req[g * CPCS_PER_GPC +: CPCS_PER_GPC]),
            .lane_req_credit    (cpc_req_credit[g * CPCS_PER_GPC +: CPCS_PER_GPC]),
            .lane_rsp           (cpc_rsp[g * CPCS_PER_GPC +: CPCS_PER_GPC]),
            .lane_rsp_credit    (cpc_rsp_credit[g * CPCS_PER_GPC +: CPCS_PER_GPC]),
        `else
            .mem_bus_if         (gpc_mem_bus_if),
        `endif

            .kmu_bus_if         (gpc_kmu_bus_if),

        `ifdef VX_CFG_EXT_RASTER_ENABLE
            .raster_launch_if   (gpc_raster_launch_if),
        `endif

            .gang_mode          (gang_mode),
            .alloc_valid        (alloc_valid[g]),
            .alloc_gang         (alloc_gang),
            .alloc_epoch        (alloc_epoch),
            .alloc_k            (alloc_k),
            .done_valid         (done_valid[g]),
            .done_data          (done_data[g]),
            .rel_pend           (rel_pend[g]),

        `ifdef VX_CFG_VM_ENABLE
            .mmu_satp           (mmu_satp),
            .dev_ptw_if         (dev_ptw_if[g]),
            .dev_ptw_mem_if     (gpc_ptw_mem_if),
            .mmu_flush_req      (mmu_flush_req),
            .mmu_flush_done     (mmu_flush_done[g]),
        `endif

        `ifdef VX_CFG_NOC_XBAR_ENABLE
            .busy               (gpc_busy[g])
        `else
            .busy               (busy[g])
        `endif
        );
    end

endmodule
