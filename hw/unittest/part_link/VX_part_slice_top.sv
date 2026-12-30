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

// One slice with its ends of the partition links and the wires that come to
// it. A C++ bench takes as many of these as the GPU has slices and connects
// each one's link_out to the other end's link_in. The ports are those of
// VX_l2_slice_top, without the inputs that the links drive.
module VX_part_slice_top import VX_noc_pkg::*, VX_l2_pkg::*, VX_part_pkg::*; #(
    localparam REQ_WORDS  = 5,
    localparam RSP_WORDS  = 5,
    localparam NUM_INFO   = 11,
    localparam NUM_PERF   = $bits(l2_perf_t) / $bits(l2_ctr_t),
    localparam NUM_PART   = $bits(part_perf_t) / $bits(part_ctr_t),
    localparam LINK_BITS  = $bits(part_wires_t),
    localparam LINK_WORDS = (LINK_BITS + 31) / 32,
    localparam NUM_SETTING = 9
) (
    input  wire                                     clk,
    input  wire                                     reset,

    output wire [NUM_INFO-1:0][31:0]                info,
    output wire [NUM_SETTING-1:0][31:0]             setting,
    input  wire [7:0]                               self_part,
    input  wire [7:0]                               self_index,

    input  wire                                     req_valid,
    input  wire                                     req_head,
    input  wire                                     req_tail,
    input  wire [REQ_WORDS*32-1:0]                  req_hdr,
    input  wire [NOC_SECTOR_BITS-1:0]               req_data,
    input  wire [63:0]                              req_trace,
    output wire [1:0]                               req_ready,

    output wire [1:0]                               rsp_valid,
    output wire [1:0]                               rsp_head,
    output wire [1:0]                               rsp_tail,
    output wire [1:0][RSP_WORDS*32-1:0]             rsp_hdr,
    output wire [1:0][NOC_LINE_BITS-1:0]            rsp_data,
    output wire [1:0][63:0]                         rsp_trace,
    input  wire                                     rsp_ready,

    output wire                                     fwd_valid,
    output wire                                     fwd_head,
    output wire                                     fwd_tail,
    output wire [REQ_WORDS*32-1:0]                  fwd_hdr,
    output wire [NOC_SECTOR_BITS-1:0]               fwd_data,
    output wire [63:0]                              fwd_trace,
    output wire                                     lrsp_ready,

    output wire                                     mem_req_valid,
    output wire                                     mem_req_head,
    output wire                                     mem_req_tail,
    output wire [REQ_WORDS*32-1:0]                  mem_req_hdr,
    output wire [NOC_LINE_BITS-1:0]                 mem_req_data,
    output wire [NOC_LINE_SIZE-1:0]                 mem_req_bytes,
    output wire [63:0]                              mem_req_trace,
    input  wire                                     mem_req_ready,

    input  wire                                     mem_rsp_valid,
    input  wire [RSP_WORDS*32-1:0]                  mem_rsp_hdr,
    input  wire [NOC_LINE_BITS-1:0]                 mem_rsp_data,
    output wire                                     mem_rsp_ready,

    output wire [L2_LANES-1:0]                      commit_valid,
    output wire [L2_LANES-1:0][63:0]                commit_trace,
    output wire [L2_LANES-1:0][7:0]                 commit_smask,
    output wire [L2_LANES-1:0]                      commit_fail,

    output wire [PART_LINKS-1:0][LINK_WORDS*32-1:0] link_out,
    input  wire [PART_LINKS-1:0][LINK_WORDS*32-1:0] link_in,

    output wire [NUM_PERF-1:0][63:0]                perf,
    output wire [NUM_PART-1:0][63:0]                part_perf
);
    assign setting = {
        32'(LINK_BITS), 32'(PART_LINKS), 32'(`VX_CFG_PARTLINK_RSP_BYTES),
        32'(PART_RSP_STAGES), 32'(PART_RSP_SER), 32'(PART_RSP_CREDITS),
        32'(PART_REQ_STAGES), 32'(PART_REQ_SER), 32'(PART_REQ_CREDITS)
    };

    wire           link_req_valid, link_req_head, link_req_tail;
    wire           lrsp_valid, fwd_ready, link_rsp_ready;
    noc_req_flit_t link_req, fwd;
    noc_rsp_flit_t link_rsp, lrsp;

    assign fwd.trace      = $bits(fwd.trace)'(fwd_trace);
    assign fwd.hdr        = noc_req_hdr_t'(fwd_hdr[$bits(noc_req_hdr_t)-1:0]);
    assign fwd.data       = fwd_data;
    assign link_rsp.trace = $bits(link_rsp.trace)'(rsp_trace[1]);
    assign link_rsp.hdr   = noc_rsp_hdr_t'(rsp_hdr[1][$bits(noc_rsp_hdr_t)-1:0]);
    assign link_rsp.data  = rsp_data[1];

    VX_l2_slice_top slice (
        .clk           (clk),
        .reset         (reset),
        .info          (info),
        .self_part     (self_part),
        .self_index    (self_index),
        .req_valid     ({link_req_valid, req_valid}),
        .req_head      ({link_req_head, req_head}),
        .req_tail      ({link_req_tail, req_tail}),
        .req_hdr       ({(REQ_WORDS*32)'(link_req.hdr), req_hdr}),
        .req_data      ({link_req.data, req_data}),
        .req_trace     ({64'(link_req.trace), req_trace}),
        .req_ready     (req_ready),
        .rsp_valid     (rsp_valid),
        .rsp_head      (rsp_head),
        .rsp_tail      (rsp_tail),
        .rsp_hdr       (rsp_hdr),
        .rsp_data      (rsp_data),
        .rsp_trace     (rsp_trace),
        .rsp_ready     ({link_rsp_ready, rsp_ready}),
        .fwd_valid     (fwd_valid),
        .fwd_head      (fwd_head),
        .fwd_tail      (fwd_tail),
        .fwd_hdr       (fwd_hdr),
        .fwd_data      (fwd_data),
        .fwd_trace     (fwd_trace),
        .fwd_ready     (fwd_ready),
        .lrsp_valid    (lrsp_valid),
        .lrsp_head     (1'b1),
        .lrsp_tail     (1'b1),
        .lrsp_hdr      ((RSP_WORDS*32)'(lrsp.hdr)),
        .lrsp_data     (lrsp.data),
        .lrsp_trace    (64'(lrsp.trace)),
        .lrsp_ready    (lrsp_ready),
        .mem_req_valid (mem_req_valid),
        .mem_req_head  (mem_req_head),
        .mem_req_tail  (mem_req_tail),
        .mem_req_hdr   (mem_req_hdr),
        .mem_req_data  (mem_req_data),
        .mem_req_bytes (mem_req_bytes),
        .mem_req_trace (mem_req_trace),
        .mem_req_ready (mem_req_ready),
        .mem_rsp_valid (mem_rsp_valid),
        .mem_rsp_hdr   (mem_rsp_hdr),
        .mem_rsp_data  (mem_rsp_data),
        .mem_rsp_ready (mem_rsp_ready),
        .commit_valid  (commit_valid),
        .commit_trace  (commit_trace),
        .commit_smask  (commit_smask),
        .commit_fail   (commit_fail),
        .perf          (perf)
    );

    part_wires_t [PART_LINKS-1:0] leaves, comes, arrives;
    for (genvar k = 0; k < PART_LINKS; ++k) begin : g_wires
        assign link_out[k] = (LINK_WORDS*32)'(leaves[k]);
        assign comes[k]    = part_wires_t'(link_in[k][LINK_BITS-1:0]);
        VX_part_wires wires (
            .clk   (clk),
            .reset (reset),
            .from  (comes[k]),
            .to    (arrives[k])
        );
    end
    `UNUSED_VAR (link_in)

    part_perf_t counters;
    wire [NUM_PART-1:0][$bits(part_ctr_t)-1:0] counter_list = counters;
    for (genvar i = 0; i < NUM_PART; ++i) begin : g_perf
        assign part_perf[i] = 64'(counter_list[i]);
    end

    VX_part_port #(
        .INSTANCE_ID ("links")
    ) port (
        .clk        (clk),
        .reset      (reset),
        .part       (NOC_PART_WIDTH'(self_part)),
        .fwd_valid  (fwd_valid),
        .fwd_head   (fwd_head),
        .fwd_tail   (fwd_tail),
        .fwd        (fwd),
        .fwd_ready  (fwd_ready),
        .req_valid  (link_req_valid),
        .req_head   (link_req_head),
        .req_tail   (link_req_tail),
        .req        (link_req),
        .req_ready  (req_ready[1]),
        .rsp_valid  (rsp_valid[1]),
        .rsp        (link_rsp),
        .rsp_ready  (link_rsp_ready),
        .lrsp_valid (lrsp_valid),
        .lrsp       (lrsp),
        .lrsp_ready (lrsp_ready),
        .link_out   (leaves),
        .link_in    (arrives),
        .perf       (counters)
    );

endmodule
