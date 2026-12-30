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

// The SM's end of a memory port: a request of the bus becomes a packet of
// 32-byte flits, a reply packet becomes the bus's answer. The packet's flits
// follow each other out of the bus's own request, which is held until the last
// has left, so nothing is stored here.
module VX_mem_to_link import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter DATA_SIZE = 64,       // bytes; whole sectors, at most a packet's line
    parameter TAG_WIDTH = UUID_WIDTH + 1,
    parameter CORE_BASE = 0,        // the SMs behind this port
    parameter CORES     = 1
) (
    input  wire             clk,
    input  wire             reset,

    VX_mem_bus_if.slave     bus_if,

    output wire             req_valid,
    output wire             req_head,
    output wire             req_tail,
    output noc_req_flit_t   req_flit,
    input  wire             req_ready,

    // The request at the bus must reach the L2 behind all earlier ones.
    output wire             req_fence,

    input  wire             rsp_valid,
    input  noc_rsp_flit_t   rsp_flit,
    output wire             rsp_ready
);
    localparam SECTORS     = DATA_SIZE / NOC_SECTOR_SIZE;
    localparam PLACES      = NOC_LINE_SIZE / DATA_SIZE;     // of the bus's data in a line
    localparam PLACE_BITS  = `CLOG2(PLACES);
    localparam PLACE_WIDTH = `UP(PLACE_BITS);
    localparam TAG_VALUEW  = TAG_WIDTH - UUID_WIDTH;
    localparam CID_WIDTH   = `UP(`CLOG2(NUM_TOTAL_CORES));
    localparam PART        = CORE_BASE / NOC_PART_SMS;

    `STATIC_ASSERT(SECTORS * NOC_SECTOR_SIZE == DATA_SIZE && PLACES * DATA_SIZE == NOC_LINE_SIZE,
        ("a port of %0d bytes holds no whole sectors of one line", DATA_SIZE))
    `STATIC_ASSERT(TAG_VALUEW <= NOC_TAG_WIDTH, ("a tag of %0d bits does not fit the packet's", TAG_VALUEW))
    `STATIC_ASSERT((CORE_BASE + CORES - 1) / NOC_PART_SMS == PART, ("the SMs of a port lie in one partition"))

    mem_bus_attr_t attr;
    assign attr = bus_if.req_data.attr;

    wire is_atomic = `VX_CFG_EXT_A_ENABLED && attr.amo.amo_valid;
    assign req_fence = bus_if.req_valid && attr.is_flush;

    wire [PLACE_WIDTH-1:0] place;
    if (PLACES > 1) begin : g_place
        assign place = bus_if.req_data.addr[PLACE_BITS-1:0];
    end else begin : g_no_place
        assign place = '0;
    end

    // The bytes sent, where they lie in the line.

    wire [DATA_SIZE*8-1:0] bus_data;
    wire [3:0] bytes_sent = 4'($countones(bus_if.req_data.byteen & {DATA_SIZE{is_atomic}}));
    wire is_dword = bytes_sent[3];

`ifdef VX_CFG_EXT_ZACAS_ENABLE
`ifdef VX_CFG_H100_SM_ENABLE
    // Already there.
    assign bus_data = bus_if.req_data.data;
    `UNUSED_VAR (attr.amo.amo_cmp)
`else
    // The comparand takes the operand's place in the other half of its sector.
    wire is_cas = is_atomic && (attr.amo.amo_op == AMO_OP_CAS);
    for (genvar w = 0; w < DATA_SIZE / 4; ++w) begin : g_comparand
        wire [3:0] from = bus_if.req_data.byteen[(w ^ (NOC_SECTOR_SIZE / 8)) * 4 +: 4];
        wire high = (w % 2 != 0) && (& bus_if.req_data.byteen[((w - (w % 2)) ^ (NOC_SECTOR_SIZE / 8)) * 4 +: 4]);
        assign bus_data[w * 32 +: 32] = ~(is_cas && (| from)) ? bus_if.req_data.data[w * 32 +: 32]
                                      : high ? 32'(64'(attr.amo.amo_cmp) >> 32) : 32'(attr.amo.amo_cmp);
    end
`endif
`else
    assign bus_data = bus_if.req_data.data;
`endif

    wire [NOC_LINE_SIZE-1:0] line_mask;
    for (genvar i = 0; i < PLACES; ++i) begin : g_line_mask
        assign line_mask[i * DATA_SIZE +: DATA_SIZE] = bus_if.req_data.byteen & {DATA_SIZE{place == PLACE_WIDTH'(i)}};
    end
    noc_byte_code_t code;
    assign code = noc_code_bytes(line_mask);

    wire has_bytes = bus_if.req_data.rw || is_atomic;

    // The SM that asks: the hart's, or the port's first where a unit behind the
    // port puts something else into the hart field.
    wire [31:0] hart_id = 32'(attr.amo.hart_id);
    wire [CID_WIDTH-1:0] hart_cid = CID_WIDTH'(hart_id >> (NW_BITS + NT_BITS));
    wire hart_here = (32'(hart_cid) - 32'(CORE_BASE)) < 32'(CORES);
    wire [CID_WIDTH-1:0] cid = hart_here ? hart_cid : CID_WIDTH'(CORE_BASE);

    noc_req_hdr_t hdr;
    noc_home_t    home;
    noc_node_t    self, dst;
    wire [NOC_ADDR_WIDTH-1:0] line = NOC_ADDR_WIDTH'(bus_if.req_data.addr >> PLACE_BITS);

    assign self.part  = NOC_PART_WIDTH'(PART);
    assign self.kind  = NOC_SM;
    assign self.index = NOC_INDEX_WIDTH'(CORE_BASE % NOC_PART_SMS);

    VX_addr_map addr_map (
        .line (line),
        .home (home)
    );

    VX_noc_route route (
        .self  (self),
        .home  (home),
        .dst   (dst),
        `UNUSED_PIN (leave)
    );

    always @(*) begin
        hdr = '0;
        hdr.op         = NOC_RD;
        hdr.dst        = dst;
        hdr.rqst       = self;
        hdr.rqst.index = NOC_INDEX_WIDTH'(32'(cid) - (PART * NOC_PART_SMS));
        hdr.ret        = self;
        hdr.tag        = NOC_TAG_WIDTH'(bus_if.req_data.tag.value);
        hdr.home       = home;
        hdr.addr       = line;
        hdr.smask      = NOC_SECTORS'({SECTORS{1'b1}}) << (32'(place) * SECTORS);
        hdr.aux.warp   = NOC_WARP_WIDTH'((hart_id >> NT_BITS) & 32'(`VX_CFG_NUM_WARPS - 1));
        hdr.aux.thread = NOC_THREAD_WIDTH'(hart_id & 32'(`VX_CFG_NUM_THREADS - 1));
        if (attr.is_flush) begin
            hdr.op     = attr.is_fence ? NOC_FENCE : NOC_FLUSH;
            hdr.scope  = NOC_SCOPE_GPU;
        end else if (has_bytes) begin
            hdr.op        = is_atomic ? NOC_AT_RET : NOC_WR;
            hdr.smask     = code.smask;
            hdr.bytes     = code.bytes;
            hdr.aux.first = code.first;
            hdr.aux.last  = code.last;
            if (is_atomic) begin
                hdr.aux.aop   = 5'(attr.amo.amo_op);
                hdr.aux.esize = is_dword ? 2'd2 : 2'd1;
                hdr.aux.ekind = noc_amo_kind(5'(attr.amo.amo_op), attr.amo.amo_unsigned);
            end
        end
    end

    // The packet's flits: the mask if it needs one, then its sectors.

    reg  [NOC_LEN_WIDTH-1:0] seq_r;
    wire [NOC_LEN_WIDTH-1:0] len = noc_req_len(hdr.op, hdr.smask, hdr.bytes);
    wire has_mask = noc_has_mask_flit(hdr.op, hdr.bytes);

    assign req_valid = bus_if.req_valid;
    assign req_head  = (seq_r == '0);
    assign req_tail  = (seq_r == len - NOC_LEN_WIDTH'(1));
    assign bus_if.req_ready = req_ready && req_tail;

    always @(posedge clk) begin
        if (reset) begin
            seq_r <= '0;
        end else if (req_valid && req_ready) begin
            seq_r <= req_tail ? '0 : (seq_r + NOC_LEN_WIDTH'(1));
        end
    end

    wire [`CLOG2(NOC_SECTORS)-1:0] sector = noc_kth_sector(hdr.smask, seq_r - NOC_LEN_WIDTH'(has_mask));
    wire [NOC_LINE_BITS-1:0] line_data = {PLACES{bus_data}};

    assign req_flit.hdr  = hdr;
    assign req_flit.data = (has_mask && req_head) ? NOC_SECTOR_BITS'(line_mask)
                                                  : line_data[sector * NOC_SECTOR_BITS +: NOC_SECTOR_BITS];

    // Replies come whole on a 128-byte lane.

    wire [`CLOG2(NOC_SECTORS)-1:0] rsp_sector = noc_kth_sector(rsp_flit.hdr.smask, '0);
    wire [PLACE_WIDTH-1:0] rsp_place;
    if (PLACES > 1) begin : g_rsp_place
        assign rsp_place = rsp_sector[`CLOG2(NOC_SECTORS)-1 -: PLACE_BITS];
    end else begin : g_no_rsp_place
        assign rsp_place = '0;
    end

    assign bus_if.rsp_valid     = rsp_valid;
    assign bus_if.rsp_data.data = rsp_flit.data[rsp_place * (DATA_SIZE * 8) +: DATA_SIZE * 8];
    assign bus_if.rsp_data.tag.value = TAG_VALUEW'(rsp_flit.hdr.tag);
    assign rsp_ready = bus_if.rsp_ready;

`ifdef SIMULATION
    assign req_flit.trace = NOC_TRACE_WIDTH'(bus_if.req_data.tag.uuid);
    assign bus_if.rsp_data.tag.uuid = UUID_WIDTH'(rsp_flit.trace);
`else
    assign bus_if.rsp_data.tag.uuid = '0;
    `UNUSED_VAR (bus_if.req_data.tag.uuid)
`endif
    `UNUSED_VAR (rsp_flit)
    `UNUSED_VAR (rsp_sector)
    `UNUSED_VAR (attr)
    `UNUSED_VAR (bytes_sent)

    // What a packet does not carry must not be there, or follow from the rest.
    wire [NOC_MEM_ADDR-1:0] byte_addr = {line, noc_kth_sector(hdr.smask, '0), NOC_BYTE_WIDTH'(0)};
    // A fence covers all addresses and its own names nothing: a whole-line one at
    // address 0 has its second half in the I/O region.
    wire is_io = ~attr.is_flush && noc_is_io(byte_addr);
    `RUNTIME_ASSERT(~bus_if.req_valid || (hdr.smask == '0) || (attr.is_addr_io == is_io), ("%t: *** %s: the I/O property of 0x%0h does not follow from the address", $time, INSTANCE_ID, byte_addr))
    `RUNTIME_ASSERT(~bus_if.req_valid || ~(attr.is_addr_local || attr.is_addr_om), ("%t: *** %s: 0x%0h is not for the L2", $time, INSTANCE_ID, byte_addr))
    `RUNTIME_ASSERT(~bus_if.req_valid || ~attr.is_fence || attr.is_flush, ("%t: *** %s: a fence without its flush", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~bus_if.req_valid || ~is_atomic || (~bus_if.req_data.rw && bytes_sent inside {4'd4, 4'd8}), ("%t: *** %s: an atomic of %0d bytes", $time, INSTANCE_ID, bytes_sent))
`ifdef VX_CFG_EXT_DLMEM_ENABLE
    `RUNTIME_ASSERT(~bus_if.req_valid || ~(attr.is_addr_remote || attr.is_lacc || attr.is_fence_cta), ("%t: *** %s: an SM-to-SM or CTA request at the L2's port", $time, INSTANCE_ID))
`endif
`ifdef VX_CFG_H100_SM_ENABLE
    `RUNTIME_ASSERT(~bus_if.req_valid || ~(attr.is_inval || (is_atomic && attr.amo.amo_pair)), ("%t: *** %s: an L1 operation at the L2's port", $time, INSTANCE_ID))
`endif
    `RUNTIME_ASSERT(~rsp_valid || (rsp_flit.hdr.op == NOC_DATA && rsp_flit.hdr.dst == self), ("%t: *** %s: a reply at the wrong SM", $time, INSTANCE_ID))

endmodule
