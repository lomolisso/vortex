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

// From the memory packets of an L2 slice to a memory bus of the same width. A
// packet names its blocks of a line through smask: a write brings one flit per
// block, lowest first, and gets one ACK for all of them once the bus has taken
// the last; a read is one flit and gets one flit per block, in the bus's order.
module VX_noc_mem_bus import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter MEM_BYTES = 64,
    parameter PKT_TAGW  = 12,       // of a packet's tag, the rest is zero
    parameter TAG_WIDTH = UUID_WIDTH + 1,   // of the bus
    parameter ACKS      = 4
) (
    input  wire                     clk,
    input  wire                     reset,

    input  wire                     req_valid,
    input  wire                     req_head,
    input  wire                     req_tail,
    input  noc_req_hdr_t            req_hdr,
    input  wire [MEM_BYTES-1:0]     req_byteen,
    input  wire [MEM_BYTES*8-1:0]   req_data,
    input  wire [`UP(UUID_WIDTH)-1:0] req_uuid,
    output wire                     req_ready,

    output wire                     rsp_valid,
    output noc_rsp_hdr_t            rsp_hdr,
    output wire [MEM_BYTES*8-1:0]   rsp_data,
    input  wire                     rsp_ready,

    VX_mem_bus_if.master            mem_bus_if
);
    localparam BLOCKS   = NOC_LINE_SIZE / MEM_BYTES;
    localparam SECTORS  = NOC_SECTORS / BLOCKS;
    localparam BLOCKW   = `LOG2UP(BLOCKS);
    localparam BUS_AW   = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(MEM_BYTES);
    localparam VALUEW   = TAG_WIDTH - UUID_WIDTH;

    `STATIC_ASSERT(MEM_BYTES <= NOC_LINE_SIZE && MEM_BYTES >= NOC_SECTOR_SIZE, ("a block is one sector to one line"))
    `STATIC_ASSERT(SECTORS + BLOCKW + PKT_TAGW <= VALUEW, ("the bus's tag is too narrow"))
    `STATIC_ASSERT(PKT_TAGW <= NOC_TAG_WIDTH, ("a packet's tag has fewer bits"))

    wire [BLOCKS-1:0][SECTORS-1:0] smask = req_hdr.smask;
    wire is_write = (req_hdr.op == NOC_WR);

    // Blocks of the packet that the bus has taken.
    reg  [BLOCKS-1:0] done_r;
    wire [BLOCKS-1:0] todo;
    for (genvar b = 0; b < BLOCKS; ++b) begin : g_todo
        assign todo[b] = (| smask[b]) && ~done_r[b];
    end
    wire [BLOCKS-1:0] lowest = todo & (~todo + BLOCKS'(1));
    wire              last   = (todo == lowest);

    logic [BLOCKW-1:0] block;
    always @(*) begin
        block = '0;
        for (integer b = 0; b < BLOCKS; ++b) begin
            if (lowest[b])
                block = BLOCKW'(b);
        end
    end

    wire ack_full;
    wire take = req_valid && mem_bus_if.req_ready && ~(is_write && last && ack_full);

    always @(posedge clk) begin
        if (reset) begin
            done_r <= '0;
        end else if (take) begin
            done_r <= last ? '0 : (done_r | lowest);
        end
    end

    assign req_ready = take && (is_write || last);

    mem_bus_attr_t attr;
    logic [NOC_MEM_ADDR-1:0] address;
    always @(*) begin
        address = NOC_MEM_ADDR'({req_hdr.addr, {`CLOG2(NOC_LINE_SIZE){1'b0}}}) | (NOC_MEM_ADDR'(block) << `CLOG2(MEM_BYTES));
        attr = '0;
        attr.is_addr_io = noc_is_io(address);
    end

    assign mem_bus_if.req_valid           = req_valid && ~(is_write && last && ack_full);
    assign mem_bus_if.req_data.rw         = is_write;
    assign mem_bus_if.req_data.addr       = BUS_AW'(address >> `CLOG2(MEM_BYTES));
    assign mem_bus_if.req_data.data       = req_data;
    assign mem_bus_if.req_data.byteen     = is_write ? req_byteen : '1;
    assign mem_bus_if.req_data.attr       = attr;
    assign mem_bus_if.req_data.tag.uuid   = UUID_WIDTH'(req_uuid);
    assign mem_bus_if.req_data.tag.value  = VALUEW'({smask[block], block, req_hdr.tag[PKT_TAGW-1:0]});

    wire                 ack_empty, ack_pop;
    wire [PKT_TAGW-1:0]  ack_tag;

    VX_fifo_queue #(
        .DATAW   (PKT_TAGW),
        .DEPTH   (ACKS),
        .OUT_REG (1)
    ) acks (
        .clk      (clk),
        .reset    (reset),
        .push     (req_ready && is_write && last),
        .pop      (ack_pop),
        .data_in  (req_hdr.tag[PKT_TAGW-1:0]),
        .data_out (ack_tag),
        .empty    (ack_empty),
        .full     (ack_full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    noc_rsp_hdr_t ack_hdr, data_hdr;
    wire [SECTORS-1:0] rsp_sectors = mem_bus_if.rsp_data.tag.value[PKT_TAGW + BLOCKW +: SECTORS];
    wire [BLOCKW-1:0]  rsp_block   = mem_bus_if.rsp_data.tag.value[PKT_TAGW +: BLOCKW];

    always @(*) begin
        ack_hdr = '0;
        ack_hdr.op  = NOC_ACK;
        ack_hdr.tag = NOC_TAG_WIDTH'(ack_tag);
        data_hdr = '0;
        data_hdr.op    = NOC_DATA;
        data_hdr.tag   = NOC_TAG_WIDTH'(mem_bus_if.rsp_data.tag.value[PKT_TAGW-1:0]);
        data_hdr.smask = (BLOCKS == 1) ? NOC_SECTORS'(rsp_sectors)
                                           : (NOC_SECTORS'(rsp_sectors) << (rsp_block * SECTORS));
    end

    // An ACK carries no data, so the arbiter sees headers only.
    wire from_ack;
    VX_stream_arb #(
        .NUM_INPUTS (2),
        .DATAW      ($bits(noc_rsp_hdr_t)),
        .ARBITER    ("R")
    ) answers (
        .clk       (clk),
        .reset     (reset),
        .valid_in  ({~ack_empty, mem_bus_if.rsp_valid}),
        .data_in   ({ack_hdr, data_hdr}),
        .ready_in  ({ack_pop, mem_bus_if.rsp_ready}),
        .valid_out (rsp_valid),
        .data_out  (rsp_hdr),
        .ready_out (rsp_ready),
        .sel_out   (from_ack)
    );
    assign rsp_data = mem_bus_if.rsp_data.data;

    `UNUSED_VAR (from_ack)
    `UNUSED_VAR (req_hdr)
    `UNUSED_VAR (mem_bus_if.rsp_data.tag)
    `RUNTIME_ASSERT(~req_valid || req_hdr.op == NOC_RD || is_write, ("%t: *** %s: a packet that memory does not know", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~req_valid || (| req_hdr.smask), ("%t: *** %s: a packet without sectors", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~req_valid || req_head == (done_r == '0 || ~is_write), ("%t: *** %s: head and blocks disagree", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~req_valid || req_tail == (last || ~is_write), ("%t: *** %s: tail and blocks disagree", $time, INSTANCE_ID))

endmodule
