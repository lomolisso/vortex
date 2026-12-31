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

// The hub with the lanes of N slices, and its memory bus.
module VX_hub_top import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*, VX_hub_pkg::*; #(
    parameter  N     = `VX_CFG_NUM_SLICES,
    localparam BITS  = L2_MEM_BYTES * 8,
    localparam TAGS  = 32
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire [N-1:0]                 req_valid,
    input  wire [N-1:0]                 req_head,
    input  wire [N-1:0]                 req_tail,
    input  wire [N-1:0]                 req_write,
    input  wire [7:0]                   req_smask [N],
    input  wire [31:0]                  req_line [N],
    input  wire [7:0]                   req_index [N],
    input  wire [BITS-1:0]              req_block [N],
    input  wire [63:0]                  req_byteen [N],
    output wire [N-1:0]                 req_ready,

    output wire [N-1:0]                 rsp_valid,
    output wire [N-1:0]                 rsp_ack,
    output wire [7:0]                   rsp_smask [N],
    output wire [15:0]                  rsp_tag [N],
    output wire [BITS-1:0]              rsp_block [N],
    input  wire [N-1:0]                 rsp_ready,

    output wire                         bus_valid,
    output wire                         bus_write,
    output wire                         bus_io,
    output wire [63:0]                  bus_addr,           // counted in blocks
    output wire [TAGS-1:0]              bus_tag,
    output wire [BITS-1:0]              bus_block,
    output wire [63:0]                  bus_byteen,
    input  wire                         bus_ready,
    input  wire                         back_valid,
    input  wire [TAGS-1:0]              back_tag,
    input  wire [BITS-1:0]              back_block,
    output wire                         back_ready
);
    req_lane_t [N-1:0] near_req, far_req;
    rsp_lane_t [N-1:0] near_rsp, far_rsp;
    wire [N-1:0] near_req_credit, far_req_credit, near_rsp_credit, far_rsp_credit;

    for (genvar i = 0; i < N; ++i) begin : g_slices
        l2_mem_req_t req;
        l2_mem_rsp_t rsp;
        always @(*) begin
            req = '0;
            req.hdr.op    = req_write[i] ? NOC_WR : NOC_RD;
            req.hdr.addr  = NOC_ADDR_WIDTH'(req_line[i]);
            req.hdr.smask = NOC_SECTORS'(req_smask[i]);
            req.hdr.tag   = NOC_TAG_WIDTH'({req_index[i][L2_IOW-1:0], L2_MEM_IO});
            req.byteen    = L2_MEM_BYTES'(req_byteen[i]);
            req.data      = req_block[i];
        end
        `UNUSED_VAR ({req_smask[i], req_index[i]})

        assign rsp_ack[i]   = (rsp.hdr.op == NOC_ACK);
        assign rsp_smask[i] = 8'(rsp.hdr.smask);
        assign rsp_tag[i]   = 16'(rsp.hdr.tag);
        assign rsp_block[i] = rsp.data;
        `UNUSED_VAR (rsp)

        VX_hub_port port (
            .clk             (clk),
            .reset           (reset),
            .req_valid       (req_valid[i]),
            .req_head        (req_head[i]),
            .req_tail        (req_tail[i]),
            .req_data        (req),
            .req_ready       (req_ready[i]),
            .rsp_valid       (rsp_valid[i]),
            .rsp_data        (rsp),
            .rsp_ready       (rsp_ready[i]),
            .lane_req        (near_req[i]),
            .lane_req_credit (near_req_credit[i]),
            .lane_rsp        (near_rsp[i]),
            .lane_rsp_credit (near_rsp_credit[i])
        );
    end

    VX_hub_lanes #(
        .NUM_LANES (N)
    ) lanes (
        .clk             (clk),
        .reset           (reset),
        .near_req        (near_req),
        .near_req_credit (near_req_credit),
        .near_rsp        (near_rsp),
        .near_rsp_credit (near_rsp_credit),
        .far_req         (far_req),
        .far_req_credit  (far_req_credit),
        .far_rsp         (far_rsp),
        .far_rsp_credit  (far_rsp_credit)
    );

    VX_mem_bus_if #(
        .DATA_SIZE (L2_SECTOR_SIZE),
        .TAG_WIDTH (L2_MEM_TAG_WIDTH)
    ) bus_if();

    VX_hub #(
        .NUM_LANES (N)
    ) hub (
        .clk             (clk),
        .reset           (reset),
        .lane_req        (far_req),
        .lane_req_credit (far_req_credit),
        .lane_rsp        (far_rsp),
        .lane_rsp_credit (far_rsp_credit),
        .mem_bus_if      (bus_if)
    );

    assign bus_valid  = bus_if.req_valid;
    assign bus_write  = bus_if.req_data.rw;
    assign bus_io     = bus_if.req_data.attr[MEM_ATTR_IO_OFFS];
    assign bus_addr   = 64'(bus_if.req_data.addr);
    assign bus_tag    = TAGS'(bus_if.req_data.tag.value);
    assign bus_block  = bus_if.req_data.data;
    assign bus_byteen = 64'(bus_if.req_data.byteen);
    `UNUSED_VAR (bus_if.req_data)
    assign bus_if.req_ready = bus_ready;

    assign bus_if.rsp_valid          = back_valid;
    assign bus_if.rsp_data.tag.uuid  = '0;
    assign bus_if.rsp_data.tag.value = $bits(bus_if.rsp_data.tag.value)'(back_tag);
    assign bus_if.rsp_data.data      = back_block;
    assign back_ready = bus_if.rsp_ready;

    `STATIC_ASSERT($bits(bus_if.rsp_data.tag.value) <= TAGS, ("a wider tag than the bench's"))
    `UNUSED_VAR (back_tag)

endmodule
