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

module VX_mem_unit_top import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter LSU_WORD_WIDTH = LSU_WORD_SIZE * 8,
    parameter L1_MEM_ADDR_W  = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(DCACHE_MEM_DATA_SIZE)
) (
    // Clock
    input wire                                          clk,
    input wire                                          reset,

    // The launch's shared-memory split
    input smem_cfg_t                                    smem_cfg,

    // LSU memory request
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0]                   lsu_req_valid,
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0]                   lsu_req_rw,
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0] lsu_req_mask,
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0][LSU_WORD_SIZE-1:0] lsu_req_byteen,
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0][LSU_ADDR_WIDTH-1:0] lsu_req_addr,
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0][MEM_ATTR_WIDTH-1:0] lsu_req_user,
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0][LSU_WORD_WIDTH-1:0] lsu_req_data,
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][LSU_TAG_WIDTH-1:0] lsu_req_tag,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0]                   lsu_req_ready,

    // LSU memory response
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0]                   lsu_rsp_valid,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0] lsu_rsp_mask,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][`VX_CFG_NUM_LSU_LANES-1:0][LSU_WORD_WIDTH-1:0] lsu_rsp_data,
    output wire [`VX_CFG_NUM_LSU_BLOCKS-1:0][LSU_TAG_WIDTH-1:0] lsu_rsp_tag,
    input  wire [`VX_CFG_NUM_LSU_BLOCKS-1:0]                   lsu_rsp_ready,

    // L1 memory request
    output wire                                         mem_req_valid,
    output wire                                         mem_req_rw,
    output wire [DCACHE_MEM_DATA_SIZE-1:0]              mem_req_byteen,
    output wire [L1_MEM_ADDR_W-1:0]                     mem_req_addr,
    output wire [MEM_ATTR_WIDTH-1:0]                    mem_req_attr,
    output wire [DCACHE_MEM_DATA_SIZE*8-1:0]            mem_req_data,
    output wire [SM_L1_MEM_TAG_WIDTH-1:0]               mem_req_tag,
    input  wire                                         mem_req_ready,

    // L1 memory response
    input wire                                          mem_rsp_valid,
    input wire [DCACHE_MEM_DATA_SIZE*8-1:0]             mem_rsp_data,
    input wire [SM_L1_MEM_TAG_WIDTH-1:0]                mem_rsp_tag,
    output wire                                         mem_rsp_ready
);
    VX_lsu_mem_if #(
        .NUM_LANES (`VX_CFG_NUM_LSU_LANES),
        .DATA_SIZE (LSU_WORD_SIZE),
        .TAG_WIDTH (LSU_TAG_WIDTH)
    ) lsu_mem_if[`VX_CFG_NUM_LSU_BLOCKS]();

    // LSU memory request
    for (genvar i = 0; i < `VX_CFG_NUM_LSU_BLOCKS; ++i) begin : g_lsu_mem_req
        assign lsu_mem_if[i].req_valid = lsu_req_valid[i];
        assign lsu_mem_if[i].req_data.rw = lsu_req_rw[i];
        assign lsu_mem_if[i].req_data.mask = lsu_req_mask[i];
        assign lsu_mem_if[i].req_data.byteen = lsu_req_byteen[i];
        assign lsu_mem_if[i].req_data.addr = lsu_req_addr[i];
        assign lsu_mem_if[i].req_data.user = lsu_req_user[i];
        assign lsu_mem_if[i].req_data.data = lsu_req_data[i];
        assign lsu_mem_if[i].req_data.tag = lsu_req_tag[i];
        assign lsu_req_ready[i] = lsu_mem_if[i].req_ready;
    end

    // LSU memory response
    for (genvar i = 0; i < `VX_CFG_NUM_LSU_BLOCKS; ++i) begin : g_lsu_rsp
        assign lsu_rsp_valid[i] = lsu_mem_if[i].rsp_valid;
        assign lsu_rsp_mask[i] = lsu_mem_if[i].rsp_data.mask;
        assign lsu_rsp_data[i] = lsu_mem_if[i].rsp_data.data;
        assign lsu_rsp_tag[i] = lsu_mem_if[i].rsp_data.tag;
        assign lsu_mem_if[i].rsp_ready = lsu_rsp_ready[i];
    end

    VX_mem_bus_if #(
        .DATA_SIZE (DCACHE_MEM_DATA_SIZE),
        .TAG_WIDTH (SM_L1_MEM_TAG_WIDTH)
    ) mem_bus_if[1]();

    assign mem_req_valid  = mem_bus_if[0].req_valid;
    assign mem_req_rw     = mem_bus_if[0].req_data.rw;
    assign mem_req_byteen = mem_bus_if[0].req_data.byteen;
    assign mem_req_addr   = mem_bus_if[0].req_data.addr;
    assign mem_req_attr   = mem_bus_if[0].req_data.attr;
    assign mem_req_data   = mem_bus_if[0].req_data.data;
    assign mem_req_tag    = mem_bus_if[0].req_data.tag;
    assign mem_bus_if[0].req_ready = mem_req_ready;

    assign mem_bus_if[0].rsp_valid = mem_rsp_valid;
    assign mem_bus_if[0].rsp_data.tag  = mem_rsp_tag;
    assign mem_bus_if[0].rsp_data.data = mem_rsp_data;
    assign mem_rsp_ready = mem_bus_if[0].rsp_ready;

`ifdef PERF_ENABLE
    lmem_perf_t      lmem_perf;
    coalescer_perf_t coalescer_perf;
    cache_perf_t     dcache_perf;
    `UNUSED_VAR ({lmem_perf, coalescer_perf, dcache_perf})
`endif

    VX_dcr_flush_if dcr_flush_if();
    assign dcr_flush_if.req = 1'b0;
    `UNUSED_VAR (dcr_flush_if.done)

    wire mem_unit_empty;
    `UNUSED_VAR (mem_unit_empty)

    // Idle DLMEM endpoints: the egress takes every remote request, the ingress sends none.
    VX_lsu_mem_if #(
        .NUM_LANES (`VX_CFG_NUM_LSU_LANES),
        .DATA_SIZE (LSU_WORD_SIZE),
        .TAG_WIDTH (LSU_TAG_WIDTH)
    ) dlmem_remote_if[`VX_CFG_NUM_LSU_BLOCKS]();

    for (genvar i = 0; i < `VX_CFG_NUM_LSU_BLOCKS; ++i) begin : g_dlmem_remote
        assign dlmem_remote_if[i].req_ready = 1'b1;
        assign dlmem_remote_if[i].rsp_valid = 1'b0;
        assign dlmem_remote_if[i].rsp_data  = '0;
        `UNUSED_VAR (dlmem_remote_if[i].req_valid)
        `UNUSED_VAR (dlmem_remote_if[i].req_data)
        `UNUSED_VAR (dlmem_remote_if[i].rsp_ready)
    end

    VX_mem_bus_if #(
        .DATA_SIZE  (LMEM_INGRESS_DATA_SIZE),
        .TAG_WIDTH  (LSU_TAG_WIDTH),
        .ADDR_WIDTH (VX_dlmem_pkg::DLMEM_LMEM_AW - `CLOG2(LMEM_INGRESS_DATA_SIZE / LSU_WORD_SIZE))
    ) dlmem_lmem_if();

    assign dlmem_lmem_if.req_valid = 1'b0;
    assign dlmem_lmem_if.req_data  = '0;
    assign dlmem_lmem_if.rsp_ready = 1'b1;
    `UNUSED_VAR (dlmem_lmem_if.req_ready)
    `UNUSED_VAR (dlmem_lmem_if.rsp_valid)
    `UNUSED_VAR (dlmem_lmem_if.rsp_data)

    wire [2:0]                                      lmem_commit_valid;
    wire [2:0][NW_WIDTH-1:0]                        lmem_commit_wid;
    wire [2:0][`CLOG2(`VX_CFG_NUM_LSU_LANES+1)-1:0] lmem_commit_cnt;
    `UNUSED_VAR ({lmem_commit_valid, lmem_commit_wid, lmem_commit_cnt})
    // No try_wait retires; the waiter table's releases are left open.
    wire                         mbar_unlock_valid;
    wire [`VX_CFG_NUM_WARPS-1:0] mbar_unlock_mask;
    `UNUSED_VAR ({mbar_unlock_valid, mbar_unlock_mask})

    // No cp.async unit writes.
    VX_lsu_mem_if #(
        .NUM_LANES (`VX_CFG_NUM_LSU_LANES),
        .DATA_SIZE (LSU_WORD_SIZE),
        .TAG_WIDTH (LSU_TAG_WIDTH)
    ) cpa_lmem_if[`VX_CFG_NUM_LSU_BLOCKS]();
    for (genvar i = 0; i < `VX_CFG_NUM_LSU_BLOCKS; ++i) begin : g_cpa_lmem_if
        assign cpa_lmem_if[i].req_valid = 1'b0;
        assign cpa_lmem_if[i].req_data  = '0;
        assign cpa_lmem_if[i].rsp_ready = 1'b1;
        `UNUSED_VAR (cpa_lmem_if[i].req_ready)
        `UNUSED_VAR (cpa_lmem_if[i].rsp_valid)
        `UNUSED_VAR (cpa_lmem_if[i].rsp_data)
    end

    VX_mem_unit #(
        .INSTANCE_ID (INSTANCE_ID)
    ) mem_unit (
        .clk           (clk),
        .reset         (reset),
        .smem_cfg      (smem_cfg),
    `ifdef PERF_ENABLE
        .lmem_perf     (lmem_perf),
        .coalescer_perf(coalescer_perf),
    `endif
        .dlmem_remote_if (dlmem_remote_if),
        .dlmem_lmem_if (dlmem_lmem_if),
        .lmem_commit_valid (lmem_commit_valid),
        .lmem_commit_wid   (lmem_commit_wid),
        .lmem_commit_cnt   (lmem_commit_cnt),
        .mbar_retire_valid (`VX_CFG_NUM_LSU_BLOCKS'(0)),
        .mbar_retire_wid   ('0),
        .mbar_unlock_valid (mbar_unlock_valid),
        .mbar_unlock_mask  (mbar_unlock_mask),
        .cpa_lmem_if       (cpa_lmem_if),
        .empty         (mem_unit_empty),
        .lsu_mem_if    (lsu_mem_if),
        .dcr_flush_if  (dcr_flush_if),
    `ifdef PERF_ENABLE
        .dcache_perf   (dcache_perf),
    `endif
        .dcache_bus_if (mem_bus_if)
    );

endmodule
