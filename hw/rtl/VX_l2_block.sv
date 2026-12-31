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

`ifdef VX_CFG_NOC_XBAR_ENABLE

// One L2 block of a partition: its memory partitions (VX_mp), wired through
// without a register, so the level adds no cycle.
module VX_l2_block import VX_gpu_pkg::*, VX_noc_pkg::*, VX_noc_lane_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter PARTITION_ID  = 0,
    parameter L2_BLOCK_ID   = 0,     // in the partition
    parameter HUB_REQ_DATAW = 1,
    parameter HUB_RSP_DATAW = 1,
    parameter NUM_SLICES    = SLICES_PER_L2_BLOCK
) (
    input  wire                 clk,
    input  wire                 reset,

    // The lanes of every CPC, to each memory partition.
    input  req_lane_t [MPS_PER_L2_BLOCK-1:0][MP_LANES-1:0] lane_req,
    output wire [MPS_PER_L2_BLOCK-1:0][MP_LANES-1:0][VX_noc_lane_pkg::REQ_CREDITW-1:0] lane_req_credit,
    output rsp_lane_t [MPS_PER_L2_BLOCK-1:0][MP_LANES-1:0] lane_rsp,
    input  wire [MPS_PER_L2_BLOCK-1:0][MP_LANES-1:0] lane_rsp_credit,

    // The link between partitions: requests that arrive over it and their replies,
    // requests that leave through the slice they entered and what comes back.
    input  wire [NUM_SLICES-1:0] link_req_valid,
    input  wire [NUM_SLICES-1:0] link_req_head,
    input  wire [NUM_SLICES-1:0] link_req_tail,
    input  noc_req_flit_t [NUM_SLICES-1:0] link_req_flit,
    output wire [NUM_SLICES-1:0] link_req_ready,
    output wire [NUM_SLICES-1:0] link_rsp_valid,
    output wire [NUM_SLICES-1:0] link_rsp_head,
    output wire [NUM_SLICES-1:0] link_rsp_tail,
    output noc_rsp_flit_t [NUM_SLICES-1:0] link_rsp_flit,
    input  wire [NUM_SLICES-1:0] link_rsp_ready,
    output wire [NUM_SLICES-1:0] link_fwd_valid,
    output wire [NUM_SLICES-1:0] link_fwd_head,
    output wire [NUM_SLICES-1:0] link_fwd_tail,
    output noc_req_flit_t [NUM_SLICES-1:0] link_fwd_flit,
    input  wire [NUM_SLICES-1:0] link_fwd_ready,
    input  wire [NUM_SLICES-1:0] link_lrsp_valid,
    input  wire [NUM_SLICES-1:0] link_lrsp_head,
    input  wire [NUM_SLICES-1:0] link_lrsp_tail,
    input  noc_rsp_flit_t [NUM_SLICES-1:0] link_lrsp_flit,
    output wire [NUM_SLICES-1:0] link_lrsp_ready,

    // System memory and I/O, one lane per slice in each direction.
    output wire [NUM_SLICES-1:0] hub_req_valid,
    output wire [NUM_SLICES-1:0] hub_req_head,
    output wire [NUM_SLICES-1:0] hub_req_tail,
    output wire [NUM_SLICES-1:0][HUB_REQ_DATAW-1:0] hub_req_data,
    input  wire [NUM_SLICES-1:0] hub_req_ready,
    input  wire [NUM_SLICES-1:0] hub_rsp_valid,
    input  wire [NUM_SLICES-1:0][HUB_RSP_DATAW-1:0] hub_rsp_data,
    output wire [NUM_SLICES-1:0] hub_rsp_ready,

`ifdef PERF_ENABLE
    output cache_perf_t [NUM_SLICES-1:0] slice_perf,
`endif

    VX_mem_bus_if.master        mem_bus_if [NUM_SLICES * L2_MEM_PORTS],

    output wire                 busy        // a packet is on its way
);

    `HIER_ROW (("HIER VX_l2_block %0d in VX_partition %0d: %0d VX_mp, %0d slices",
        PARTITION_ID * L2_BLOCKS_PER_PARTITION + L2_BLOCK_ID, PARTITION_ID, MPS_PER_L2_BLOCK, NUM_SLICES))

    wire [MPS_PER_L2_BLOCK-1:0] mp_busy;
    assign busy = (| mp_busy);

    for (genvar i = 0; i < MPS_PER_L2_BLOCK; ++i) begin : g_mps
        // sv2v cannot resolve a slice of a port array as a modport binding.
        VX_mem_bus_if #(
            .DATA_SIZE (L2_SECTOR_SIZE),
            .TAG_WIDTH (L2_MEM_TAG_WIDTH)
        ) mp_mem_bus_if[SLICES_PER_MP * L2_MEM_PORTS]();

        for (genvar m = 0; m < SLICES_PER_MP * L2_MEM_PORTS; ++m) begin : g_mem
            `ASSIGN_VX_MEM_BUS_IF (mem_bus_if[i * SLICES_PER_MP * L2_MEM_PORTS + m], mp_mem_bus_if[m]);
        end

        VX_mp #(
            .INSTANCE_ID   (INSTANCE_ID),
            .PARTITION_ID  (PARTITION_ID),
            .MP_ID         (L2_BLOCK_ID * MPS_PER_L2_BLOCK + i),
            .HUB_REQ_DATAW (HUB_REQ_DATAW),
            .HUB_RSP_DATAW (HUB_RSP_DATAW)
        ) mp (
            .clk              (clk),
            .reset            (reset),
            .lane_req         (lane_req[i]),
            .lane_req_credit  (lane_req_credit[i]),
            .lane_rsp         (lane_rsp[i]),
            .lane_rsp_credit  (lane_rsp_credit[i]),
            .link_req_valid   (link_req_valid[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_req_head    (link_req_head[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_req_tail    (link_req_tail[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_req_flit    (link_req_flit[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_req_ready   (link_req_ready[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_rsp_valid   (link_rsp_valid[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_rsp_head    (link_rsp_head[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_rsp_tail    (link_rsp_tail[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_rsp_flit    (link_rsp_flit[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_rsp_ready   (link_rsp_ready[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_fwd_valid   (link_fwd_valid[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_fwd_head    (link_fwd_head[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_fwd_tail    (link_fwd_tail[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_fwd_flit    (link_fwd_flit[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_fwd_ready   (link_fwd_ready[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_lrsp_valid  (link_lrsp_valid[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_lrsp_head   (link_lrsp_head[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_lrsp_tail   (link_lrsp_tail[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_lrsp_flit   (link_lrsp_flit[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .link_lrsp_ready  (link_lrsp_ready[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .hub_req_valid    (hub_req_valid[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .hub_req_head     (hub_req_head[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .hub_req_tail     (hub_req_tail[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .hub_req_data     (hub_req_data[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .hub_req_ready    (hub_req_ready[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .hub_rsp_valid    (hub_rsp_valid[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .hub_rsp_data     (hub_rsp_data[i * SLICES_PER_MP +: SLICES_PER_MP]),
            .hub_rsp_ready    (hub_rsp_ready[i * SLICES_PER_MP +: SLICES_PER_MP]),
        `ifdef PERF_ENABLE
            .slice_perf       (slice_perf[i * SLICES_PER_MP +: SLICES_PER_MP]),
        `endif
            .mem_bus_if       (mp_mem_bus_if),
            .busy             (mp_busy[i])
        );
    end

endmodule

`endif
