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

// The L2's end of a memory port: a request packet becomes one request of the
// bus, the bus's answer becomes a reply packet. What the reply needs travels
// through the L2 in the bus tag, so requests of any SM may mix here.
module VX_link_to_mem import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter DATA_SIZE = 64,       // bytes; whole sectors, at most a packet's line
    parameter TAG_WIDTH = UUID_WIDTH + 1
) (
    input  wire             clk,
    input  wire             reset,

    input  wire             req_valid,
    input  wire             req_head,
    input  wire             req_tail,
    input  noc_req_flit_t   req_flit,
    output wire             req_ready,

    output wire             rsp_valid,
    output noc_rsp_flit_t   rsp_flit,
    input  wire             rsp_ready,

    VX_mem_bus_if.master    bus_if
);
    localparam SECTORS     = DATA_SIZE / NOC_SECTOR_SIZE;
    localparam PLACES      = NOC_LINE_SIZE / DATA_SIZE;
    localparam PLACE_BITS  = `CLOG2(PLACES);
    localparam TAG_VALUEW  = TAG_WIDTH - UUID_WIDTH;
    localparam SECTOR_IDXW = `CLOG2(NOC_SECTORS);

    typedef struct packed {
        logic [NOC_TAG_WIDTH-1:0] tag;
        noc_node_t                ret;
        logic [NOC_SECTORS-1:0]   smask;
    } open_t;

    `STATIC_ASSERT(TAG_VALUEW >= $bits(open_t), ("a bus tag of %0d bits does not hold the reply's %0d", TAG_VALUEW, $bits(open_t)))

    noc_req_hdr_t hdr;
    assign hdr = req_flit.hdr;

    // The packet's flits before its last wait here.

    reg  [NOC_LEN_WIDTH-1:0] seq_r;
    reg  [NOC_SECTORS-1:0][NOC_SECTOR_BITS-1:0] sectors_r;
    reg  [NOC_LINE_SIZE-1:0] mask_r;

    wire req_fire = req_valid && req_ready;
    wire has_mask = noc_has_mask_flit(hdr.op, hdr.bytes);
    wire [SECTOR_IDXW-1:0] sector = noc_kth_sector(hdr.smask, seq_r - NOC_LEN_WIDTH'(has_mask));

    always @(posedge clk) begin
        if (reset) begin
            seq_r <= '0;
        end else if (req_fire) begin
            seq_r <= req_tail ? '0 : (seq_r + NOC_LEN_WIDTH'(1));
        end
        if (req_fire && ~req_tail) begin
            if (has_mask && req_head) begin
                mask_r <= NOC_LINE_SIZE'(req_flit.data);
            end else begin
                sectors_r[sector] <= req_flit.data;
            end
        end
    end

    wire [NOC_SECTORS-1:0][NOC_SECTOR_BITS-1:0] line_data;
    for (genvar s = 0; s < NOC_SECTORS; ++s) begin : g_line_data
        assign line_data[s] = (sector == SECTOR_IDXW'(s)) ? req_flit.data : sectors_r[s];
    end

    wire has_bytes = noc_has_payload(hdr.op);
    wire is_atomic = (hdr.op == NOC_AT_RET);
    wire [NOC_LINE_SIZE-1:0] line_mask = ~has_bytes ? '1
                                       : has_mask   ? mask_r
                                       : noc_byte_mask(hdr.smask, hdr.bytes, hdr.aux.first, hdr.aux.last);

    // The part of the line that this port carries.

    wire [SECTOR_IDXW-1:0] first_sector = noc_kth_sector(hdr.smask, '0);
    wire [NOC_LINE_BITS-1:0] line_bits = line_data;
    wire [DATA_SIZE*8-1:0] data;
    wire [DATA_SIZE-1:0]   byteen;
    if (PLACES > 1) begin : g_place
        wire [PLACE_BITS-1:0] place = first_sector[SECTOR_IDXW-1 -: PLACE_BITS];
        assign data   = line_bits[place * (DATA_SIZE * 8) +: DATA_SIZE * 8];
        assign byteen = line_mask[place * DATA_SIZE +: DATA_SIZE];
        assign bus_if.req_data.addr = ($bits(bus_if.req_data.addr))'({hdr.addr, place});
        wire [NOC_SECTORS-1:0] here = NOC_SECTORS'({SECTORS{1'b1}}) << (32'(place) * SECTORS);
        `RUNTIME_ASSERT(~req_valid || (hdr.smask & ~here) == '0, ("%t: *** %s: sectors %b do not fit a port of %0d bytes", $time, INSTANCE_ID, hdr.smask, DATA_SIZE))
    end else begin : g_no_place
        assign data   = line_bits;
        assign byteen = line_mask;
        assign bus_if.req_data.addr = ($bits(bus_if.req_data.addr))'(hdr.addr);
    end

`ifdef VX_CFG_EXT_ZACAS_ENABLE
    wire [`VX_CFG_XLEN-1:0] amo_cmp;
`ifdef VX_CFG_H100_SM_ENABLE
    // The atomic unit reads it from the data.
    assign amo_cmp = '0;
`else
    // An element starts at `first`, its comparand in the other half of the sector.
    localparam OPERAND_BITS = `CLOG2(NOC_SECTOR_SIZE / 4);
    wire [OPERAND_BITS-1:0] cmp_word = (hdr.aux.first[NOC_BYTE_WIDTH-1:2]) ^ OPERAND_BITS'(NOC_SECTOR_SIZE / 8);
    wire [NOC_SECTOR_SIZE/4-1:0][31:0] cmp_sector = line_data[first_sector];
    wire is_dword = (hdr.aux.esize == 2'd2);
    wire [63:0] cmp_pair = {is_dword ? cmp_sector[cmp_word | OPERAND_BITS'(1)] : 32'd0, cmp_sector[cmp_word]};
    assign amo_cmp = `VX_CFG_XLEN'(cmp_pair) & {`VX_CFG_XLEN{is_atomic && (hdr.aux.aop == 5'(AMO_OP_CAS))}};
    `UNUSED_VAR (cmp_pair)
`endif
`endif

    localparam CID_WIDTH = `UP(`CLOG2(NUM_TOTAL_CORES));
    wire [CID_WIDTH-1:0] cid = CID_WIDTH'(32'(hdr.rqst.part) * NOC_PART_SMS + 32'(hdr.rqst.index));

    mem_bus_attr_t attr;
    always @(*) begin
        attr = '0;
        attr.is_flush   = (hdr.op == NOC_FENCE) || (hdr.op == NOC_FLUSH);
        attr.is_fence   = (hdr.op == NOC_FENCE);
        // An I/O request goes around the cache, which a fence must not do wherever it points.
        attr.is_addr_io = ~attr.is_flush && noc_is_io({hdr.addr, first_sector, NOC_BYTE_WIDTH'(0)});
        attr.amo.hart_id = (HART_ID_WIDTH'(cid) << (NW_BITS + NT_BITS))
                         | (HART_ID_WIDTH'(hdr.aux.warp) << NT_BITS)
                         | HART_ID_WIDTH'(hdr.aux.thread);
        attr.amo.amo_valid = is_atomic;
        if (is_atomic) begin
            attr.amo.amo_op       = amo_op_e'(hdr.aux.aop);
            attr.amo.amo_unsigned = (hdr.aux.ekind == NOC_ELEM_UNSIGNED);
        `ifdef VX_CFG_EXT_ZACAS_ENABLE
            attr.amo.amo_cmp      = amo_cmp;
        `endif
        end
    end

    open_t req_open, rsp_open;
    assign req_open.tag   = hdr.tag;
    assign req_open.ret   = hdr.ret;
    assign req_open.smask = hdr.smask;

    assign bus_if.req_valid       = req_valid && req_tail;
    assign bus_if.req_data.rw     = (hdr.op == NOC_WR);
    assign bus_if.req_data.data   = data;
    assign bus_if.req_data.byteen = byteen;
    assign bus_if.req_data.attr   = attr;
    assign bus_if.req_data.tag.value = TAG_VALUEW'(req_open);
    assign req_ready = bus_if.req_ready || ~req_tail;

    // Reply: one flit of a whole line, the port's data in every place.

    assign rsp_open = open_t'(bus_if.rsp_data.tag.value);

    noc_rsp_hdr_t rsp_hdr;
    always @(*) begin
        rsp_hdr = '0;
        rsp_hdr.op    = (rsp_open.smask != '0) ? NOC_DATA : NOC_ACK;
        rsp_hdr.dst   = rsp_open.ret;
        rsp_hdr.tag   = rsp_open.tag;
        rsp_hdr.smask = rsp_open.smask;
    end

    assign rsp_valid     = bus_if.rsp_valid;
    assign rsp_flit.hdr  = rsp_hdr;
    assign rsp_flit.data = {PLACES{bus_if.rsp_data.data}};
    assign bus_if.rsp_ready = rsp_ready;

`ifdef SIMULATION
    assign bus_if.req_data.tag.uuid = UUID_WIDTH'(req_flit.trace);
    assign rsp_flit.trace = NOC_TRACE_WIDTH'(bus_if.rsp_data.tag.uuid);
`else
    assign bus_if.req_data.tag.uuid = '0;
    `UNUSED_VAR (bus_if.rsp_data.tag.uuid)
`endif
    `UNUSED_VAR (req_flit)
    `UNUSED_VAR (hdr)
    `UNUSED_VAR (cid)

    `RUNTIME_ASSERT(~req_valid || (hdr.op inside {NOC_RD, NOC_WR, NOC_AT_RET, NOC_FENCE, NOC_FLUSH}), ("%t: *** %s: no such operation at this L2: %0d", $time, INSTANCE_ID, hdr.op))
    `RUNTIME_ASSERT(~req_valid || (req_head == (seq_r == '0) && req_tail == (seq_r == noc_req_len(hdr.op, hdr.smask, hdr.bytes) - NOC_LEN_WIDTH'(1))), ("%t: *** %s: a packet of the wrong length", $time, INSTANCE_ID))

endmodule
