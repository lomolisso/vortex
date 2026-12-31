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

// One L2 slice, made of a bank of the cache in hw/rtl/cache. The packet side is
// that of a slice of a partitioned GPU: index 0 faces the crossbars, index 1 the
// link to the other partitions, fwd carries what this slice sends there for its
// SMs and lrsp what comes back. This one is every line's home and uses index 0.
module VX_noc_l2_bank import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input  wire                 clk,
    input  wire                 reset,

    input  noc_node_t           self,

    input  wire [1:0]           req_valid,
    input  wire [1:0]           req_head,
    input  wire [1:0]           req_tail,
    input  noc_req_flit_t [1:0] req,
    output wire [1:0]           req_ready,

    output wire [1:0]           rsp_valid,
    output wire [1:0]           rsp_head,
    output wire [1:0]           rsp_tail,
    output noc_rsp_flit_t [1:0] rsp,
    input  wire [1:0]           rsp_ready,

    output wire                 fwd_valid,
    output wire                 fwd_head,
    output wire                 fwd_tail,
    output noc_req_flit_t       fwd,
    input  wire                 fwd_ready,

    input  wire                 lrsp_valid,
    input  wire                 lrsp_head,
    input  wire                 lrsp_tail,
    input  noc_rsp_flit_t       lrsp,
    output wire                 lrsp_ready,

`ifdef PERF_ENABLE
    output cache_perf_t         cache_perf,
`endif

    VX_mem_bus_if.master        mem_bus_if [L2_MEM_PORTS]
);
    localparam DATA_SIZE  = `VX_CFG_L1_LINE_SIZE;
    localparam SLICE_BITS = `CLOG2(NOC_PART_SLICES);

    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) req_bus_if();

    VX_mem_bus_if #(
        .DATA_SIZE (DATA_SIZE),
        .TAG_WIDTH (L2_TAG_WIDTH)
    ) core_bus_if[1]();

    VX_mem_bus_if #(
        .DATA_SIZE (L2_SECTOR_SIZE),
        .TAG_WIDTH (L2_MEM_TAG_WIDTH)
    ) bank_bus_if[L2_MEM_PORTS]();

    VX_link_to_mem #(
        .INSTANCE_ID (INSTANCE_ID),
        .DATA_SIZE   (DATA_SIZE),
        .TAG_WIDTH   (L2_TAG_WIDTH)
    ) port (
        .clk       (clk),
        .reset     (reset),
        .req_valid (req_valid[0]),
        .req_head  (req_head[0]),
        .req_tail  (req_tail[0]),
        .req_flit  (req[0]),
        .req_ready (req_ready[0]),
        .rsp_valid (rsp_valid[0]),
        .rsp_flit  (rsp[0]),
        .rsp_ready (rsp_ready[0]),
        .bus_if    (req_bus_if)
    );

    assign rsp_head[0] = 1'b1;
    assign rsp_tail[0] = 1'b1;

    assign req_ready[1] = 1'b0;
    assign rsp_valid[1] = 1'b0;
    assign rsp_head[1]  = 1'b0;
    assign rsp_tail[1]  = 1'b0;
    assign rsp[1]       = '0;
    assign fwd_valid    = 1'b0;
    assign fwd_head     = 1'b0;
    assign fwd_tail     = 1'b0;
    assign fwd          = '0;
    assign lrsp_ready   = 1'b0;
    `UNUSED_VAR (req_head[1])
    `UNUSED_VAR (req_tail[1])
    `UNUSED_VAR (req[1])
    `UNUSED_VAR (rsp_ready[1])
    `UNUSED_VAR (fwd_ready)
    `UNUSED_VAR (lrsp_head)
    `UNUSED_VAR (lrsp_tail)
    `UNUSED_VAR (lrsp)
    `RUNTIME_ASSERT(~(req_valid[1] || lrsp_valid), ("%t: *** %s: a packet of another partition", $time, INSTANCE_ID))

    `RUNTIME_ASSERT(~(req_valid[0] && req_head[0]) || req[0].hdr.dst == self, ("%t: *** %s: a request of another slice", $time, INSTANCE_ID))

    // Packets carry plain addresses. The slice and the memory below it work on a line's
    // place, whose low bits are the slice's index whatever function spreads the lines.
    // Lines of one slice differ above that index. The cache picks its set with the low
    // bits, so the index moves to the top while the line is inside.
    localparam IN_AW   = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(DATA_SIZE);
    localparam IN_LSB  = `CLOG2(NOC_LINE_SIZE / DATA_SIZE);
    localparam OUT_AW  = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(L2_SECTOR_SIZE);
    localparam OUT_LSB = `CLOG2(NOC_LINE_SIZE / L2_SECTOR_SIZE);

    function automatic logic [IN_AW-1:0] inner(input logic [IN_AW-1:0] addr);
        logic [IN_AW-1:0] line, offs;
        line = addr >> IN_LSB;
        offs = addr & IN_AW'((1 << IN_LSB) - 1);
        line = (line >> SLICE_BITS) | ((line & IN_AW'(NOC_PART_SLICES - 1)) << (IN_AW - IN_LSB - SLICE_BITS));
        return (line << IN_LSB) | offs;
    endfunction

    function automatic logic [OUT_AW-1:0] outer(input logic [OUT_AW-1:0] addr);
        logic [OUT_AW-1:0] line, offs;
        line = addr >> OUT_LSB;
        offs = addr & OUT_AW'((1 << OUT_LSB) - 1);
        line = ((line << SLICE_BITS) & (~OUT_AW'(0) >> OUT_LSB)) | (line >> (OUT_AW - OUT_LSB - SLICE_BITS));
        return (line << OUT_LSB) | offs;
    endfunction

    wire [IN_AW-1:0] place;
    VX_hash_place #(
        .DATA_SIZE (DATA_SIZE)
    ) hash_place (
        .addr_in  (req_bus_if.req_data.addr),
        .addr_out (place)
    );
    // A fence visits every slice, wherever it points.
    `RUNTIME_ASSERT(~req_bus_if.req_valid || req_bus_if.req_data.attr[MEM_ATTR_FLUSH_OFFS] || (32'(place >> IN_LSB) % NOC_PART_SLICES) == 32'(self.index), ("%t: *** %s: a line of another slice", $time, INSTANCE_ID))

`ifdef NOC_TEST_SLOW_SLICE
    // For the tests of the order between slices: the last slice takes a request
    // each NOC_TEST_SLOW_SLICE cycles.
    reg [31:0] slow_r;
    always @(posedge clk) begin
        slow_r <= (reset || slow_r == 32'(`NOC_TEST_SLOW_SLICE - 1)) ? '0 : slow_r + 32'd1;
    end
    wire open = (slow_r == '0) || (32'(self.index) != 32'(NOC_PART_SLICES - 1));
`else
    wire open = 1'b1;
`endif

    assign core_bus_if[0].req_data.rw     = req_bus_if.req_data.rw;
    assign core_bus_if[0].req_data.addr   = inner(place);
    assign core_bus_if[0].req_data.data   = req_bus_if.req_data.data;
    assign core_bus_if[0].req_data.byteen = req_bus_if.req_data.byteen;
    assign core_bus_if[0].req_data.attr   = req_bus_if.req_data.attr;
    assign core_bus_if[0].req_data.tag    = req_bus_if.req_data.tag;
    assign core_bus_if[0].req_valid = req_bus_if.req_valid && open;
    assign req_bus_if.req_ready     = core_bus_if[0].req_ready && open;
    assign req_bus_if.rsp_valid     = core_bus_if[0].rsp_valid;
    assign req_bus_if.rsp_data      = core_bus_if[0].rsp_data;
    assign core_bus_if[0].rsp_ready = req_bus_if.rsp_ready;

    for (genvar i = 0; i < L2_MEM_PORTS; ++i) begin : g_mem
        assign mem_bus_if[i].req_data.rw     = bank_bus_if[i].req_data.rw;
        assign mem_bus_if[i].req_data.addr   = outer(bank_bus_if[i].req_data.addr);
        assign mem_bus_if[i].req_data.data   = bank_bus_if[i].req_data.data;
        assign mem_bus_if[i].req_data.byteen = bank_bus_if[i].req_data.byteen;
        assign mem_bus_if[i].req_data.attr   = bank_bus_if[i].req_data.attr;
        assign mem_bus_if[i].req_data.tag    = bank_bus_if[i].req_data.tag;
        assign mem_bus_if[i].req_valid  = bank_bus_if[i].req_valid;
        assign bank_bus_if[i].req_ready = mem_bus_if[i].req_ready;
        assign bank_bus_if[i].rsp_valid = mem_bus_if[i].rsp_valid;
        assign bank_bus_if[i].rsp_data  = mem_bus_if[i].rsp_data;
        assign mem_bus_if[i].rsp_ready  = bank_bus_if[i].rsp_ready;
    end

    VX_cache_wrap #(
        .INSTANCE_ID    (INSTANCE_ID),
        .CACHE_SIZE     (`VX_CFG_L2_SIZE / NOC_PART_SLICES),
        .LINE_SIZE      (`VX_CFG_L2_LINE_SIZE),
        .SECTOR_SIZE    (L2_SECTOR_SIZE),
        .NUM_BANKS      (L2_NUM_BANKS),
        .NUM_WAYS       (`VX_CFG_L2_NUM_WAYS),
        .WORD_SIZE      (L2_WORD_SIZE),
        .NUM_REQS       (L2_NUM_REQS),
        .MEM_PORTS      (L2_MEM_PORTS),
        .CRSQ_SIZE      (`VX_CFG_L2_CRSQ_SIZE),
        .MSHR_SIZE      (`VX_CFG_L2_MSHR_SIZE),
        .MRSQ_SIZE      (`VX_CFG_L2_MRSQ_SIZE),
        .MREQ_SIZE      (`VX_CFG_L2_MREQ_SIZE),
        .LATENCY        (`VX_CFG_L2_LATENCY),
        .TAG_WIDTH      (L2_TAG_WIDTH),
        .WRITE_ENABLE   (1),
        .WRITEBACK      (`VX_CFG_L2_WRITEBACK),
        .DIRTY_BYTES    (`VX_CFG_L2_DIRTYBYTES),
        .REPL_POLICY    (`VX_CFG_L2_REPL_POLICY),
        .CORE_OUT_BUF   (3),
        .MEM_OUT_BUF    (3),
        .NC_ENABLE      (1),
        .PASSTHRU       (0),
        .IS_LLC         (L2_IS_LLC),
        .SHARED_LEVEL   (1),    // every requester of a line meets here
        .AMO_ENABLE     (`VX_CFG_EXT_A_ENABLED)
    ) bank (
        .clk            (clk),
        .reset          (reset),
    `ifdef PERF_ENABLE
        .cache_perf     (cache_perf),
    `endif
        .core_bus_if    (core_bus_if),
        .mem_bus_if     (bank_bus_if)
    );

endmodule
