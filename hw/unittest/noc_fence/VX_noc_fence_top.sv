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

// VX_noc_fence_join with the fields of its packets as ports.
module VX_noc_fence_top import VX_gpu_pkg::*, VX_noc_pkg::*; (
    input  wire         clk,
    input  wire         reset,
    output wire [31:0]  homes,
    output wire [31:0]  entries,
    output wire [31:0]  part_slices,

    input  wire         in_valid,
    input  wire         in_head,
    input  wire         in_tail,
    input  wire [3:0]   in_op,
    input  wire [15:0]  in_part,
    input  wire [15:0]  in_slice,
    input  wire [15:0]  in_index,       // the SM asking
    input  wire [11:0]  in_tag,
    input  wire [3:0]   in_smask,
    input  wire [31:0]  in_trace,
    input  wire [31:0]  in_data,
    output wire         in_ready,

    output wire         out_valid,
    output wire         out_head,
    output wire         out_tail,
    output wire [3:0]   out_op,
    output wire [15:0]  out_part,
    output wire [15:0]  out_slice,
    output wire [15:0]  out_dst,
    output wire [15:0]  out_index,
    output wire [11:0]  out_tag,
    output wire [3:0]   out_smask,
    output wire [31:0]  out_trace,
    output wire [31:0]  out_data,
    input  wire         out_ready,

    input  wire         rsp_valid,
    input  wire         rsp_ack,
    input  wire [11:0]  rsp_tag,
    input  wire [3:0]   rsp_smask,
    input  wire [31:0]  rsp_data,
    output wire         rsp_ready,

    output wire         sm_valid,
    output wire [3:0]   sm_op,
    output wire [15:0]  sm_index,
    output wire [11:0]  sm_tag,
    output wire [3:0]   sm_smask,
    output wire [31:0]  sm_data,
    output wire [31:0]  sm_trace,
    input  wire         sm_ready,

    output wire         busy
);
    assign homes       = 32'(`VX_CFG_NUM_SLICES);
    assign entries     = 32'(`VX_CFG_NOC_FENCES);
    assign part_slices = 32'(NOC_PART_SLICES);

    `UNUSED_VAR ({in_part, in_slice, in_index})   // wider than the fields of a small shape

    noc_req_flit_t in_flit, out_flit;
    noc_rsp_flit_t rsp_flit, sm_flit;
    noc_node_t     self;

    assign self.part  = '0;
    assign self.kind  = NOC_SM;
    assign self.index = NOC_INDEX_WIDTH'(in_index);

    always @(*) begin
        in_flit = '0;
        in_flit.trace          = NOC_TRACE_WIDTH'(in_trace);
        in_flit.hdr.op         = noc_req_op_e'(in_op);
        in_flit.hdr.rqst       = self;
        in_flit.hdr.ret        = self;
        in_flit.hdr.dst.kind   = NOC_SLICE;
        in_flit.hdr.dst.index  = NOC_INDEX_WIDTH'(in_slice);
        in_flit.hdr.home.part  = NOC_PART_WIDTH'(in_part);
        in_flit.hdr.home.slice = NOC_INDEX_WIDTH'(in_slice);
        in_flit.hdr.tag        = NOC_TAG_WIDTH'(in_tag);
        in_flit.hdr.smask      = in_smask;
        in_flit.data           = NOC_SECTOR_BITS'(in_data);
        rsp_flit = '0;
        rsp_flit.hdr.op        = rsp_ack ? NOC_ACK : NOC_DATA;
        rsp_flit.hdr.dst       = self;
        rsp_flit.hdr.tag       = NOC_TAG_WIDTH'(rsp_tag);
        rsp_flit.hdr.smask     = rsp_smask;
        rsp_flit.data          = NOC_LINE_BITS'(rsp_data);
    end

    VX_noc_fence_join #(
        .INSTANCE_ID ("join")
    ) join_i (
        .clk           (clk),
        .reset         (reset),
        .in_valid      (in_valid),
        .in_head       (in_head),
        .in_tail       (in_tail),
        .in_flit       (in_flit),
        .in_ready      (in_ready),
        .in_rsp_valid  (sm_valid),
        .in_rsp_flit   (sm_flit),
        .in_rsp_ready  (sm_ready),
        .out_valid     (out_valid),
        .out_head      (out_head),
        .out_tail      (out_tail),
        .out_flit      (out_flit),
        .out_ready     (out_ready),
        .out_rsp_valid (rsp_valid),
        .out_rsp_flit  (rsp_flit),
        .out_rsp_ready (rsp_ready),
        .busy          (busy)
    );

    assign out_op    = out_flit.hdr.op;
    assign out_part  = 16'(out_flit.hdr.home.part);
    assign out_slice = 16'(out_flit.hdr.home.slice);
    assign out_dst   = 16'(out_flit.hdr.dst.index);
    assign out_index = 16'(out_flit.hdr.ret.index);
    assign out_tag   = 12'(out_flit.hdr.tag);
    assign out_smask = out_flit.hdr.smask;
    assign out_trace = 32'(out_flit.trace);
    assign out_data  = 32'(out_flit.data);

    assign sm_op     = sm_flit.hdr.op;
    assign sm_index  = 16'(sm_flit.hdr.dst.index);
    assign sm_tag    = 12'(sm_flit.hdr.tag);
    assign sm_smask  = sm_flit.hdr.smask;
    assign sm_data   = 32'(sm_flit.data);
    assign sm_trace  = 32'(sm_flit.trace);
    `UNUSED_VAR (out_flit)
    `UNUSED_VAR (sm_flit)
endmodule
