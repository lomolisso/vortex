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

// One LTC: its L2 slices and their memory controller's ports. A slice's request
// to system memory or I/O leaves on the hub's lane, not on the memory port;
// today's slice sends everything to memory.
module VX_ltc import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter PARTITION_ID  = 0,
    parameter LTC_ID        = 0,     // in the partition
    parameter HUB_REQ_DATAW = 1,
    parameter HUB_RSP_DATAW = 1,
    parameter NUM_SLICES    = SLICES_PER_LTC
) (
    input  wire                 clk,
    input  wire                 reset,

    // The crossbars' side.
    input  wire [NUM_SLICES-1:0] req_valid,
    input  wire [NUM_SLICES-1:0] req_head,
    input  wire [NUM_SLICES-1:0] req_tail,
    input  noc_req_flit_t [NUM_SLICES-1:0] req_flit,
    output wire [NUM_SLICES-1:0] req_ready,
    output wire [NUM_SLICES-1:0] rsp_valid,
    output wire [NUM_SLICES-1:0] rsp_head,
    output wire [NUM_SLICES-1:0] rsp_tail,
    output noc_rsp_flit_t [NUM_SLICES-1:0] rsp_flit,
    input  wire [NUM_SLICES-1:0] rsp_ready,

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

    VX_mem_bus_if.master        mem_bus_if [NUM_SLICES * L2_MEM_PORTS]
);

    `HIER_ROW (("HIER VX_ltc %0d in VX_mp %0d: %0d VX_l2_slice, %0d memory ports",
        PARTITION_ID * MPS_PER_PARTITION * LTCS_PER_MP + LTC_ID, PARTITION_ID * MPS_PER_PARTITION + LTC_ID / LTCS_PER_MP,
        NUM_SLICES, NUM_SLICES * L2_MEM_PORTS))

    for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_slices
        localparam SLICE = LTC_ID * NUM_SLICES + s;     // in the partition

        `HIER_ROW (("HIER VX_l2_slice %0d in VX_ltc %0d: %0d memory ports",
            PARTITION_ID * SLICES_PER_PARTITION + SLICE, PARTITION_ID * MPS_PER_PARTITION * LTCS_PER_MP + LTC_ID, L2_MEM_PORTS))

        VX_mem_bus_if #(
            .DATA_SIZE (L2_SECTOR_SIZE),
            .TAG_WIDTH (L2_MEM_TAG_WIDTH)
        ) slice_mem_bus_if[L2_MEM_PORTS]();

        for (genvar m = 0; m < L2_MEM_PORTS; ++m) begin : g_mem
            `ASSIGN_VX_MEM_BUS_IF (mem_bus_if[s * L2_MEM_PORTS + m], slice_mem_bus_if[m]);
        end

        VX_noc_l2_bank #(
            .INSTANCE_ID (`SFORMATF(("%s-l2s%0d", INSTANCE_ID, SLICE)))
        ) slice (
            .clk         (clk),
            .reset       (reset),
            .self        ('{part: NOC_PART_WIDTH'(PARTITION_ID), kind: NOC_SLICE, index: NOC_INDEX_WIDTH'(SLICE)}),
            .req_valid   ({link_req_valid[s], req_valid[s]}),
            .req_head    ({link_req_head[s], req_head[s]}),
            .req_tail    ({link_req_tail[s], req_tail[s]}),
            .req         ({link_req_flit[s], req_flit[s]}),
            .req_ready   ({link_req_ready[s], req_ready[s]}),
            .rsp_valid   ({link_rsp_valid[s], rsp_valid[s]}),
            .rsp_head    ({link_rsp_head[s], rsp_head[s]}),
            .rsp_tail    ({link_rsp_tail[s], rsp_tail[s]}),
            .rsp         ({link_rsp_flit[s], rsp_flit[s]}),
            .rsp_ready   ({link_rsp_ready[s], rsp_ready[s]}),
            .fwd_valid   (link_fwd_valid[s]),
            .fwd_head    (link_fwd_head[s]),
            .fwd_tail    (link_fwd_tail[s]),
            .fwd         (link_fwd_flit[s]),
            .fwd_ready   (link_fwd_ready[s]),
            .lrsp_valid  (link_lrsp_valid[s]),
            .lrsp_head   (link_lrsp_head[s]),
            .lrsp_tail   (link_lrsp_tail[s]),
            .lrsp        (link_lrsp_flit[s]),
            .lrsp_ready  (link_lrsp_ready[s]),
        `ifdef PERF_ENABLE
            .cache_perf  (slice_perf[s]),
        `endif
            .mem_bus_if  (slice_mem_bus_if)
        );
    end

    assign hub_req_valid = '0;
    assign hub_req_head  = '0;
    assign hub_req_tail  = '0;
    assign hub_req_data  = '0;
    assign hub_rsp_ready = '0;
    `UNUSED_VAR (hub_req_ready)
    `UNUSED_VAR (hub_rsp_valid)
    `UNUSED_VAR (hub_rsp_data)

endmodule

`endif
