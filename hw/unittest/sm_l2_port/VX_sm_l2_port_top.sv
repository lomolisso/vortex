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

// VX_sm_l2_port with plain pins and no L2: source 1 is the copy engine.
module VX_sm_l2_port_top import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter NUM_SRCS = 3,
    parameter SM_ID    = NUM_TOTAL_CORES - 1,
    localparam TAGV    = 10,
    localparam TAG_W   = UUID_WIDTH + TAGV
) (
    input  wire                                    clk,
    input  wire                                    reset,

    input  wire [NUM_SRCS-1:0]                     src_valid,
    input  wire [NUM_SRCS-1:0][3:0]                src_op,      // noc_req_op_e
    input  wire [NUM_SRCS-1:0][63:0]               src_line,
    input  wire [NUM_SRCS-1:0][NOC_LINE_SIZE-1:0]  src_byteen,
    input  wire [NUM_SRCS-1:0][NOC_LINE_BITS-1:0]  src_data,
    input  wire [NUM_SRCS-1:0][31:0]               src_hart,
    input  wire [NUM_SRCS-1:0][7:0]                src_aop,
    input  wire [NUM_SRCS-1:0]                     src_unsigned,
    input  wire [NUM_SRCS-1:0]                     src_io,
    input  wire [NUM_SRCS-1:0][15:0]               src_tag,
    output wire [NUM_SRCS-1:0]                     src_ready,

    output wire                                    req_valid,
    output wire                                    req_head,
    output wire                                    req_tail,
    output wire [7:0]                              req_op,
    output wire [7:0]                              req_rqst_part,
    output wire [7:0]                              req_rqst_index,
    output wire                                    req_ret_self,    // ret is rqst, both an SM
    output wire                                    req_no_dst,      // dst and home are empty
    output wire [31:0]                             req_tag,
    output wire [63:0]                             req_addr,
    output wire [7:0]                              req_smask,
    output wire [7:0]                              req_bytes,
    output wire [7:0]                              req_scope,
    output wire [7:0]                              req_rest,        // ackw and hint
    output wire [7:0]                              req_aop,
    output wire [7:0]                              req_esize,
    output wire [7:0]                              req_ekind,
    output wire [7:0]                              req_warp,
    output wire [7:0]                              req_thread,
    output wire [7:0]                              req_first,
    output wire [7:0]                              req_last,
    output wire [6:0]                              uuid_bits,
    output wire [63:0]                             req_trace,
    output wire [NOC_SECTOR_BITS-1:0]              req_data,
    input  wire                                    req_ready,

    input  wire                                    rsp_valid,
    input  wire [31:0]                             rsp_tag,
    input  wire [7:0]                              rsp_smask,
    input  wire [NOC_LINE_BITS-1:0]                rsp_data,
    output wire                                    rsp_ready,

    output wire [NUM_SRCS-1:0]                     ans_valid,
    output wire [NUM_SRCS-1:0][15:0]               ans_tag,
    output wire [NUM_SRCS-1:0][63:0]               ans_trace,
    output wire [NUM_SRCS-1:0][NOC_LINE_BITS-1:0]  ans_data,
    input  wire [NUM_SRCS-1:0]                     ans_ready,

    output wire                                    acc_valid,
    output wire                                    acc_amo,
    output wire [15:0]                             acc_tag,
    output wire                                    empty
);
    VX_mem_bus_if #(
        .DATA_SIZE (NOC_LINE_SIZE),
        .TAG_WIDTH (TAG_W)
    ) src_bus_if[NUM_SRCS]();

    for (genvar i = 0; i < NUM_SRCS; ++i) begin : g_src
        mem_bus_attr_t attr;
        always @(*) begin
            attr = '0;
            attr.is_flush         = (src_op[i] inside {NOC_FENCE, NOC_FLUSH});
            attr.is_fence         = (src_op[i] == NOC_FENCE);
            attr.amo.amo_valid    = (src_op[i] == NOC_AT_RET);
            attr.amo.amo_op       = amo_op_e'(src_aop[i]);
            attr.amo.amo_unsigned = src_unsigned[i];
            attr.is_addr_io       = src_io[i];
            attr.amo.hart_id      = HART_ID_WIDTH'(src_hart[i]);
        end
        assign src_bus_if[i].req_valid          = src_valid[i];
        assign src_bus_if[i].req_data.rw        = (src_op[i] == NOC_WR);
        assign src_bus_if[i].req_data.addr      = $bits(src_bus_if[i].req_data.addr)'(src_line[i]);
        assign src_bus_if[i].req_data.byteen    = src_byteen[i];
        assign src_bus_if[i].req_data.data      = src_data[i];
        assign src_bus_if[i].req_data.attr      = attr;
        assign src_bus_if[i].req_data.tag.value = TAGV'(src_tag[i]);
        assign src_bus_if[i].req_data.tag.uuid  = UUID_WIDTH'({src_line[i][23:0], src_tag[i]});
        assign src_ready[i] = src_bus_if[i].req_ready;

        assign ans_valid[i] = src_bus_if[i].rsp_valid;
        assign ans_tag[i]   = 16'(src_bus_if[i].rsp_data.tag.value);
        assign ans_trace[i] = 64'(src_bus_if[i].rsp_data.tag.uuid);
        assign ans_data[i]  = src_bus_if[i].rsp_data.data;
        assign src_bus_if[i].rsp_ready = ans_ready[i];
    end

    noc_req_flit_t req_flit;
    noc_rsp_flit_t rsp_flit;

    assign req_op         = 8'(req_flit.hdr.op);
    assign req_rqst_part  = 8'(req_flit.hdr.rqst.part);
    assign req_rqst_index = 8'(req_flit.hdr.rqst.index);
    assign req_ret_self   = (req_flit.hdr.ret == req_flit.hdr.rqst) && (req_flit.hdr.rqst.kind == NOC_SM);
    assign req_no_dst     = (req_flit.hdr.dst == '0) && (req_flit.hdr.home == '0);
    assign req_tag        = 32'(req_flit.hdr.tag);
    assign req_addr       = 64'(req_flit.hdr.addr);
    assign req_smask      = 8'(req_flit.hdr.smask);
    assign req_bytes      = 8'(req_flit.hdr.bytes);
    assign req_scope      = 8'(req_flit.hdr.scope);
    assign req_rest       = 8'({req_flit.hdr.ackw, req_flit.hdr.hint});
    assign req_aop        = 8'(req_flit.hdr.aux.aop);
    assign req_esize      = 8'(req_flit.hdr.aux.esize);
    assign req_ekind      = 8'(req_flit.hdr.aux.ekind);
    assign req_warp       = 8'(req_flit.hdr.aux.warp);
    assign req_thread     = 8'(req_flit.hdr.aux.thread);
    assign req_first      = 8'(req_flit.hdr.aux.first);
    assign req_last       = 8'(req_flit.hdr.aux.last);
    assign uuid_bits      = 7'(UUID_WIDTH);
`ifdef SIMULATION
    assign req_trace      = 64'(req_flit.trace);
`else
    assign req_trace      = '0;
`endif
    assign req_data       = req_flit.data;

    always @(*) begin
        rsp_flit = '0;
        rsp_flit.hdr.op        = NOC_DATA;
        rsp_flit.hdr.dst.part  = NOC_PART_WIDTH'(SM_ID / NOC_PART_SMS);
        rsp_flit.hdr.dst.kind  = NOC_SM;
        rsp_flit.hdr.dst.index = NOC_INDEX_WIDTH'(SM_ID % NOC_PART_SMS);
        rsp_flit.hdr.tag       = NOC_TAG_WIDTH'(rsp_tag);
        rsp_flit.hdr.smask     = NOC_SECTORS'(rsp_smask);
        rsp_flit.data          = rsp_data;
    end

    wire [TAGV-1:0] acc_tag_w;
    assign acc_tag = 16'(acc_tag_w);

    `UNUSED_VAR (src_line)
    `UNUSED_VAR (src_hart)
    `UNUSED_VAR (src_aop)
    `UNUSED_VAR (src_tag)
    `UNUSED_VAR (rsp_tag)
    `UNUSED_VAR (rsp_smask)

    VX_sm_l2_port #(
        .INSTANCE_ID   ("sm-l2-port"),
        .NUM_SRCS      (NUM_SRCS),
        .TMA_SRC       (1),
        .SRC_TAG_WIDTH (TAG_W),
        .SM_ID         (SM_ID),
        .ENTRIES       (`VX_CFG_SM_L2_ENTRIES)
    ) port (
        .clk           (clk),
        .reset         (reset),
        .src_bus_if    (src_bus_if),
        .req_valid     (req_valid),
        .req_head      (req_head),
        .req_tail      (req_tail),
        .req_flit      (req_flit),
        .req_ready     (req_ready),
        .rsp_valid     (rsp_valid),
        .rsp_flit      (rsp_flit),
        .rsp_ready     (rsp_ready),
        .tma_acc_valid (acc_valid),
        .tma_acc_amo   (acc_amo),
        .tma_acc_tag   (acc_tag_w),
        .empty         (empty)
    );

endmodule
