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

// Flat-port testbench wrapper around VX_dxa_core.
// Exposes all interface signals as individual logic ports for Verilator
// and FPGA/ASIC synthesis.  Configured for a single-socket, single-unit
// cluster with one global-memory output port.

module VX_dxa_core_top import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter `STRING INSTANCE_ID    = "",
    parameter GMEM_OUT_PORTS  = `VX_CFG_NUM_DXA_CORES,
    parameter ENABLE          = 1,
    // gmem bus geometry: the SM port's lines
    parameter GMEM_LINE_SIZE  = DXA_GMEM_LINE_SIZE,
    parameter GMEM_TAG_WIDTH  = SOCKET_MEM_TAG_WIDTH,
    parameter GMEM_ADDR_WIDTH = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(GMEM_LINE_SIZE)
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] perf_transfers,
    output wire [PERF_CTR_BITS-1:0] perf_gmem_reads,
    output wire [PERF_CTR_BITS-1:0] perf_gmem_dedup,
    output wire [PERF_CTR_BITS-1:0] perf_lmem_writes,
    output wire [PERF_CTR_BITS-1:0] perf_gmem_latency,
`ifdef VX_CFG_EXT_DXA_ENABLE
    output wire [PERF_CTR_BITS-1:0] perf_tmap_hits,
    output wire [PERF_CTR_BITS-1:0] perf_tmap_misses,
`endif
`endif

    output wire busy,

    // -----------------------------------------------------------------------
    // DCR configuration bus (slave)
    // -----------------------------------------------------------------------
    input  wire                          dcr_req_valid,
    input  wire                          dcr_req_rw,
    input  wire [VX_DCR_ADDR_WIDTH-1:0]  dcr_req_addr,
    input  wire [VX_DCR_DATA_WIDTH-1:0]  dcr_req_data,
    output wire                          dcr_rsp_valid,
    output wire [VX_DCR_DATA_WIDTH-1:0]  dcr_rsp_data,

    // -----------------------------------------------------------------------
    // DXA request bus (slave, 1 socket)
    // -----------------------------------------------------------------------
    input  wire                          dxa_req_valid,
    input  wire [$bits(dxa_req_data_t)-1:0] dxa_req_data,
    output wire                          dxa_req_ready,

    // -----------------------------------------------------------------------
    // LMEM bank-write bus (master, SOCKET_SIZE ports)
    // -----------------------------------------------------------------------
    output wire [`VX_CFG_SOCKET_SIZE-1:0]                       lmem_req_valid,
    output wire [`VX_CFG_SOCKET_SIZE-1:0]                       lmem_req_rw,
    output wire [`VX_CFG_SOCKET_SIZE-1:0][DXA_LMEM_ADDR_W-1:0]  lmem_req_addr,
    output wire [`VX_CFG_SOCKET_SIZE-1:0][DXA_LMEM_WORD_SIZE*8-1:0] lmem_req_data,
    output wire [`VX_CFG_SOCKET_SIZE-1:0][DXA_LMEM_WORD_SIZE-1:0] lmem_req_byteen,
    output wire [`VX_CFG_SOCKET_SIZE-1:0][DXA_LMEM_ATTR_W-1:0]  lmem_req_attr,
    input  wire [`VX_CFG_SOCKET_SIZE-1:0]                       lmem_req_ready,
`ifdef VX_CFG_EXT_DXA_ENABLE
    // Bulk copies read local memory: their tags and responses.
    output wire [`VX_CFG_SOCKET_SIZE-1:0][DXA_LMEM_TAG_W-1:0]   lmem_req_tag,
    input  wire [`VX_CFG_SOCKET_SIZE-1:0]                       lmem_rsp_valid,
    input  wire [`VX_CFG_SOCKET_SIZE-1:0][DXA_LMEM_WORD_SIZE*8-1:0] lmem_rsp_data,
    input  wire [`VX_CFG_SOCKET_SIZE-1:0][DXA_LMEM_TAG_W-1:0]   lmem_rsp_tag,
    output wire [`VX_CFG_SOCKET_SIZE-1:0]                       lmem_rsp_ready,
    // Each requesting core's slot stride (cluster multicasts).
    input  wire [`VX_CFG_SOCKET_SIZE-1:0][`VX_CFG_LMEM_LOG_SIZE:0] slot_stride,
    // Packets for other SMs (cluster reductions), and bulk-group completion events.
    output wire [`VX_CFG_SOCKET_SIZE-1:0]                       row_out_valid,
    output wire [`VX_CFG_SOCKET_SIZE-1:0][VX_dlmem_pkg::DLMEM_LINE_DATAW-1:0] row_out_data,
    output wire [`VX_CFG_SOCKET_SIZE-1:0][DLMEM_CORE_W-1:0]     row_out_dst,
    input  wire [`VX_CFG_SOCKET_SIZE-1:0]                       row_out_ready,
    output wire [`VX_CFG_SOCKET_SIZE-1:0]                       bg_compl_valid,
    output wire [`VX_CFG_SOCKET_SIZE-1:0][$bits(dxa_bg_compl_t)-1:0] bg_compl,
`endif

    // -----------------------------------------------------------------------
    // Global memory bus (master, GMEM_OUT_PORTS ports)
    // Individual fields; widths from GMEM_LINE_SIZE / GMEM_TAG_WIDTH params.
    // -----------------------------------------------------------------------
    output wire [GMEM_OUT_PORTS-1:0]                            gmem_req_valid,
    output wire [GMEM_OUT_PORTS-1:0]                            gmem_req_rw,
    output wire [GMEM_OUT_PORTS-1:0][GMEM_LINE_SIZE-1:0]        gmem_req_byteen,
    output wire [GMEM_OUT_PORTS-1:0][GMEM_ADDR_WIDTH-1:0]       gmem_req_addr,
    output wire [GMEM_OUT_PORTS-1:0][MEM_ATTR_WIDTH-1:0]        gmem_req_attr,
    output wire [GMEM_OUT_PORTS-1:0][GMEM_LINE_SIZE*8-1:0]      gmem_req_data,
    output wire [GMEM_OUT_PORTS-1:0][GMEM_TAG_WIDTH-1:0]        gmem_req_tag,
    input  wire [GMEM_OUT_PORTS-1:0]                            gmem_req_ready,
    input  wire [GMEM_OUT_PORTS-1:0]                            gmem_rsp_valid,
    input  wire [GMEM_OUT_PORTS-1:0][GMEM_LINE_SIZE*8-1:0]      gmem_rsp_data,
    input  wire [GMEM_OUT_PORTS-1:0][GMEM_TAG_WIDTH-1:0]        gmem_rsp_tag,
    output wire [GMEM_OUT_PORTS-1:0]                            gmem_rsp_ready
);

    // -----------------------------------------------------------------------
    // Interface instances
    // -----------------------------------------------------------------------

    VX_dcr_bus_if dcr_bus_if();

    assign dcr_bus_if.req_valid      = dcr_req_valid;
    assign dcr_bus_if.req_data.rw    = dcr_req_rw;
    assign dcr_bus_if.req_data.addr  = dcr_req_addr;
    assign dcr_bus_if.req_data.data  = dcr_req_data;
    assign dcr_rsp_valid             = dcr_bus_if.rsp_valid;
    assign dcr_rsp_data              = dcr_bus_if.rsp_data.data;

    VX_dxa_req_bus_if req_bus_if[1]();

    assign req_bus_if[0].req_valid = dxa_req_valid;
    assign req_bus_if[0].req_data  = dxa_req_data;
    assign dxa_req_ready           = req_bus_if[0].req_ready;

    VX_mem_bus_if #(
        .DATA_SIZE   (DXA_LMEM_WORD_SIZE),
        .TAG_WIDTH   (DXA_LMEM_TAG_W),
        .ATTR_WIDTH (DXA_LMEM_ATTR_W),
        .ADDR_WIDTH  (DXA_LMEM_ADDR_W)
    ) lmem_bus_if[`VX_CFG_SOCKET_SIZE]();

    for (genvar i = 0; i < `VX_CFG_SOCKET_SIZE; i++) begin
        assign lmem_req_valid[i]         = lmem_bus_if[i].req_valid;
        assign lmem_req_rw[i]            = lmem_bus_if[i].req_data.rw;
        assign lmem_req_addr[i]          = lmem_bus_if[i].req_data.addr;
        assign lmem_req_data[i]          = lmem_bus_if[i].req_data.data;
        assign lmem_req_byteen[i]        = lmem_bus_if[i].req_data.byteen;
        assign lmem_req_attr[i]         = lmem_bus_if[i].req_data.attr;
        assign lmem_bus_if[i].req_ready  = lmem_req_ready[i];
    `ifdef VX_CFG_EXT_DXA_ENABLE
        assign lmem_req_tag[i]               = lmem_bus_if[i].req_data.tag;
        assign lmem_bus_if[i].rsp_valid      = lmem_rsp_valid[i];
        assign lmem_bus_if[i].rsp_data.data  = lmem_rsp_data[i];
        assign lmem_bus_if[i].rsp_data.tag   = lmem_rsp_tag[i];
        assign lmem_rsp_ready[i]             = lmem_bus_if[i].rsp_ready;
    `else
        assign lmem_bus_if[i].rsp_valid  = 1'b0;
        assign lmem_bus_if[i].rsp_data   = '0;
    `endif
    end

    VX_mem_bus_if #(
        .DATA_SIZE (GMEM_LINE_SIZE),
        .TAG_WIDTH (GMEM_TAG_WIDTH)
    ) gmem_bus_if[GMEM_OUT_PORTS]();

    for (genvar i = 0; i < GMEM_OUT_PORTS; i++) begin
        assign gmem_req_valid[i]           = gmem_bus_if[i].req_valid;
        assign gmem_req_rw[i]              = gmem_bus_if[i].req_data.rw;
        assign gmem_req_byteen[i]          = gmem_bus_if[i].req_data.byteen;
        assign gmem_req_addr[i]            = gmem_bus_if[i].req_data.addr;
        assign gmem_req_attr[i]           = gmem_bus_if[i].req_data.attr;
        assign gmem_req_data[i]            = gmem_bus_if[i].req_data.data;
        assign gmem_req_tag[i]             = gmem_bus_if[i].req_data.tag;
        assign gmem_bus_if[i].req_ready    = gmem_req_ready[i];
        assign gmem_bus_if[i].rsp_valid    = gmem_rsp_valid[i];
        assign gmem_bus_if[i].rsp_data.data= gmem_rsp_data[i];
        assign gmem_bus_if[i].rsp_data.tag = gmem_rsp_tag[i];
        assign gmem_rsp_ready[i]           = gmem_bus_if[i].rsp_ready;
    end

    // The memory model is the SM port: a request it takes is reported back.
    `STATIC_ASSERT (GMEM_OUT_PORTS == `VX_CFG_SOCKET_SIZE, ("one global-memory port per SM"))
    wire [`VX_CFG_SOCKET_SIZE-1:0] gmem_acc_valid, gmem_acc_amo;
    wire [`VX_CFG_SOCKET_SIZE-1:0][GMEM_TAG_WIDTH-UUID_WIDTH-1:0] gmem_acc_tag;
    for (genvar i = 0; i < GMEM_OUT_PORTS; i++) begin : g_gmem_acc
        mem_bus_attr_t acc_attr;
        assign acc_attr          = mem_bus_attr_t'(gmem_bus_if[i].req_data.attr);
        assign gmem_acc_valid[i] = gmem_bus_if[i].req_valid && gmem_bus_if[i].req_ready;
        assign gmem_acc_amo[i]   = acc_attr.amo.amo_valid;
        assign gmem_acc_tag[i]   = gmem_bus_if[i].req_data.tag.value;
        `UNUSED_VAR (acc_attr)
    end

    // -----------------------------------------------------------------------
    // DUT
    // -----------------------------------------------------------------------

`ifdef PERF_ENABLE
    dxa_perf_t dxa_perf;
    assign perf_transfers   = dxa_perf.transfers;
    assign perf_gmem_reads  = dxa_perf.gmem_reads;
    assign perf_gmem_dedup  = dxa_perf.gmem_dedup;
    assign perf_lmem_writes = dxa_perf.lmem_writes;
    assign perf_gmem_latency= dxa_perf.gmem_latency;
    `UNUSED_VAR (dxa_perf.noslot_stalls)
`ifdef VX_CFG_EXT_DXA_ENABLE
    assign perf_tmap_hits   = dxa_perf.tmap_hits;
    assign perf_tmap_misses = dxa_perf.tmap_misses;
`endif
`endif

    `UNUSED_PARAM (ENABLE)

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dlmem_bus_if #(
        .DATAW (VX_dlmem_pkg::DLMEM_LINE_DATAW),
        .DST_W (DLMEM_CORE_W)
    ) row_out_if[`VX_CFG_SOCKET_SIZE]();

    for (genvar i = 0; i < `VX_CFG_SOCKET_SIZE; ++i) begin : g_row_out
        assign row_out_if[i].ready = row_out_ready[i];
        assign row_out_valid[i]    = row_out_if[i].valid;
        assign row_out_data[i]     = row_out_if[i].data;
        assign row_out_dst[i]      = row_out_if[i].dst;
    end

    dxa_bg_compl_t [`VX_CFG_SOCKET_SIZE-1:0] bg_compl_w;
    assign bg_compl = bg_compl_w;
`endif

`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_tmap_l2_bus_if tmap_l2_bus_if[1]();

    VX_tmap_l2 #(
        .INSTANCE_ID (`SFORMATF(("%s-tmap-l2", INSTANCE_ID))),
        .NUM_PORTS   (1)
    ) tmap_l2 (
        .clk    (clk),
        .reset  (reset),
        .bus_if (tmap_l2_bus_if)
    );
`endif

    VX_dxa_core #(
        .INSTANCE_ID     (INSTANCE_ID),
        .NUM_REQS        (1)
    ) dxa_core (
        .clk               (clk),
        .reset             (reset),
    `ifdef PERF_ENABLE
        .dxa_perf          (dxa_perf),
    `endif
        .dcr_bus_if        (dcr_bus_if),
        .req_bus_if        (req_bus_if),
        .smem_bus_if       (lmem_bus_if),
        .gmem_bus_if       (gmem_bus_if),
    `ifdef VX_CFG_EXT_DXA_ENABLE
        .row_out_if        (row_out_if),
        .slot_stride       (slot_stride),
        .bg_compl_valid    (bg_compl_valid),
        .bg_compl          (bg_compl_w),
        .gmem_acc_valid    (gmem_acc_valid),
        .gmem_acc_amo      (gmem_acc_amo),
        .gmem_acc_tag      (gmem_acc_tag),
        .tmap_l2_bus_if    (tmap_l2_bus_if[0]),
    `endif
        .busy              (busy)
    );

endmodule
