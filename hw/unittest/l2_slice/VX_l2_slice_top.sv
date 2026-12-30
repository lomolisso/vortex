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

// VX_l2_slice with ports a C++ bench can fill: headers as the bits that
// sw/common/packet_ref.h packs, everything in whole words, the memory port
// always a line wide.
module VX_l2_slice_top import VX_noc_pkg::*, VX_l2_pkg::*; #(
    localparam REQ_WORDS = 5,
    localparam RSP_WORDS = 5,
    localparam NUM_INFO  = 11,
    localparam NUM_PERF  = $bits(l2_perf_t) / $bits(l2_ctr_t)
) (
    input  wire                                 clk,
    input  wire                                 reset,

    output wire [NUM_INFO-1:0][31:0]            info,
    input  wire [7:0]                           self_part,
    input  wire [7:0]                           self_index,

    input  wire [1:0]                           req_valid,
    input  wire [1:0]                           req_head,
    input  wire [1:0]                           req_tail,
    input  wire [1:0][REQ_WORDS*32-1:0]         req_hdr,
    input  wire [1:0][NOC_SECTOR_BITS-1:0]      req_data,
    input  wire [1:0][63:0]                     req_trace,
    output wire [1:0]                           req_ready,

    output wire [1:0]                           rsp_valid,
    output wire [1:0]                           rsp_head,
    output wire [1:0]                           rsp_tail,
    output wire [1:0][RSP_WORDS*32-1:0]         rsp_hdr,
    output wire [1:0][NOC_LINE_BITS-1:0]        rsp_data,
    output wire [1:0][63:0]                     rsp_trace,
    input  wire [1:0]                           rsp_ready,

    output wire                                 fwd_valid,
    output wire                                 fwd_head,
    output wire                                 fwd_tail,
    output wire [REQ_WORDS*32-1:0]              fwd_hdr,
    output wire [NOC_SECTOR_BITS-1:0]           fwd_data,
    output wire [63:0]                          fwd_trace,
    input  wire                                 fwd_ready,

    input  wire                                 lrsp_valid,
    input  wire                                 lrsp_head,
    input  wire                                 lrsp_tail,
    input  wire [RSP_WORDS*32-1:0]              lrsp_hdr,
    input  wire [NOC_LINE_BITS-1:0]             lrsp_data,
    input  wire [63:0]                          lrsp_trace,
    output wire                                 lrsp_ready,

    output wire                                 mem_req_valid,
    output wire                                 mem_req_head,
    output wire                                 mem_req_tail,
    output wire [REQ_WORDS*32-1:0]              mem_req_hdr,
    output wire [NOC_LINE_BITS-1:0]             mem_req_data,
    output wire [NOC_LINE_SIZE-1:0]             mem_req_bytes,
    output wire [63:0]                          mem_req_trace,
    input  wire                                 mem_req_ready,

    input  wire                                 mem_rsp_valid,
    input  wire [RSP_WORDS*32-1:0]              mem_rsp_hdr,
    input  wire [NOC_LINE_BITS-1:0]             mem_rsp_data,
    output wire                                 mem_rsp_ready,

    output wire [L2_LANES-1:0]                  commit_valid,
    output wire [L2_LANES-1:0][63:0]            commit_trace,
    output wire [L2_LANES-1:0][7:0]             commit_smask,
    output wire [L2_LANES-1:0]                  commit_fail,

    output wire [NUM_PERF-1:0][63:0]            perf
);
    `STATIC_ASSERT($bits(noc_req_hdr_t) <= REQ_WORDS * 32, ("request header too wide"))
    `STATIC_ASSERT($bits(noc_rsp_hdr_t) <= RSP_WORDS * 32, ("reply header too wide"))

    assign info = {
        32'($bits(noc_rsp_hdr_t)), 32'($bits(noc_req_hdr_t)), 32'(L2_MEM_BYTES), 32'(L2_WAYS), 32'(L2_SETS),
        32'(L2_LANES), 32'(NOC_SMLINE_WIDTH), 32'(NOC_GROUP_SIZE), 32'(NOC_PART_SLICES), 32'(NOC_PART_SMS),
        32'(NOC_PARTITIONS)
    };

    noc_node_t self;
    assign self.part  = NOC_PART_WIDTH'(self_part);
    assign self.kind  = NOC_SLICE;
    assign self.index = NOC_INDEX_WIDTH'(self_index);
    `UNUSED_VAR ({self_part, self_index})

    noc_req_flit_t [1:0] req;
    noc_rsp_flit_t [1:0] rsp;
    noc_req_flit_t       fwd;
    noc_rsp_flit_t       lrsp;
    l2_mem_req_t         mem_req;
    l2_mem_rsp_t         mem_rsp;

    for (genvar i = 0; i < 2; ++i) begin : g_sides
        assign req[i].trace = $bits(req[i].trace)'(req_trace[i]);
        assign req[i].hdr   = noc_req_hdr_t'(req_hdr[i][$bits(noc_req_hdr_t)-1:0]);
        assign req[i].data  = req_data[i];
        assign rsp_hdr[i]   = (RSP_WORDS*32)'(rsp[i].hdr);
        assign rsp_data[i]  = rsp[i].data;
        assign rsp_trace[i] = 64'(rsp[i].trace);
    end
    `UNUSED_VAR ({req_hdr, req_trace, lrsp_hdr, lrsp_trace, mem_rsp_hdr, mem_rsp_data})

    assign fwd_hdr       = (REQ_WORDS*32)'(fwd.hdr);
    assign fwd_data      = fwd.data;
    assign fwd_trace     = 64'(fwd.trace);

    assign lrsp.trace    = $bits(lrsp.trace)'(lrsp_trace);
    assign lrsp.hdr      = noc_rsp_hdr_t'(lrsp_hdr[$bits(noc_rsp_hdr_t)-1:0]);
    assign lrsp.data     = lrsp_data;

    assign mem_req_hdr   = (REQ_WORDS*32)'(mem_req.hdr);
    assign mem_req_data  = NOC_LINE_BITS'(mem_req.data);
    assign mem_req_bytes = NOC_LINE_SIZE'(mem_req.byteen);
    assign mem_req_trace = 64'(mem_req.trace);

    assign mem_rsp.hdr   = noc_rsp_hdr_t'(mem_rsp_hdr[$bits(noc_rsp_hdr_t)-1:0]);
    assign mem_rsp.data  = mem_rsp_data[L2_MEM_BYTES*8-1:0];

    l2_commit_t [L2_LANES-1:0] commit;
    for (genvar l = 0; l < L2_LANES; ++l) begin : g_commits
        assign commit_valid[l] = commit[l].valid;
        assign commit_trace[l] = 64'(commit[l].trace);
        assign commit_smask[l] = 8'(commit[l].smask);
        assign commit_fail[l]  = commit[l].sc_fail;
    end

    l2_perf_t counters;
    wire [NUM_PERF-1:0][$bits(l2_ctr_t)-1:0] counter_list = counters;
    for (genvar i = 0; i < NUM_PERF; ++i) begin : g_perf
        assign perf[i] = 64'(counter_list[i]);
    end

    VX_l2_slice slice (
        .clk           (clk),
        .reset         (reset),
        .self          (self),
        .req_valid     (req_valid),
        .req_head      (req_head),
        .req_tail      (req_tail),
        .req           (req),
        .req_ready     (req_ready),
        .rsp_valid     (rsp_valid),
        .rsp_head      (rsp_head),
        .rsp_tail      (rsp_tail),
        .rsp           (rsp),
        .rsp_ready     (rsp_ready),
        .fwd_valid     (fwd_valid),
        .fwd_head      (fwd_head),
        .fwd_tail      (fwd_tail),
        .fwd           (fwd),
        .fwd_ready     (fwd_ready),
        .lrsp_valid    (lrsp_valid),
        .lrsp_head     (lrsp_head),
        .lrsp_tail     (lrsp_tail),
        .lrsp          (lrsp),
        .lrsp_ready    (lrsp_ready),
        .mem_req_valid (mem_req_valid),
        .mem_req_head  (mem_req_head),
        .mem_req_tail  (mem_req_tail),
        .mem_req       (mem_req),
        .mem_req_ready (mem_req_ready),
        .mem_rsp_valid (mem_rsp_valid),
        .mem_rsp       (mem_rsp),
        .mem_rsp_ready (mem_rsp_ready),
        .perf          (counters),
        .commit        (commit)
    );

endmodule
