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

// One SM's port to the L2, cycle for cycle sm_l2_port_ref::PortRef.
//
// The sources (the L1, the copy engine if there is one, and at one SM of a TPC
// the caches that serve several SMs) ask for whole or part of one line at a time. A request enters a queue of two, one per cycle, round robin over the
// sources, and leaves it as one packet of 32-byte flits: the byte mask if it
// needs one, then the sectors it touches. A request that gets an answer first
// takes an entry of a table, whose number is the packet's tag; while none is
// free, the queue waits. An answer is one flit of up to a line, which its source
// takes in one cycle; an answer that is not taken holds the lane.
//
// Where a line lives is not the SM's business: dst and home are left empty.
module VX_sm_l2_port import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_SRCS      = 1,
    parameter TMA_SRC       = 0,    // which source is the copy engine, 0: none
    parameter SRC_TAG_WIDTH = UUID_WIDTH + 1,
    parameter SM_ID         = 0,    // among all SMs
    parameter ENTRIES       = 256   // requests that wait for an answer
) (
    input  wire             clk,
    input  wire             reset,

    VX_mem_bus_if.slave     src_bus_if [NUM_SRCS],

    output wire             req_valid,
    output wire             req_head,
    output wire             req_tail,
    output noc_req_flit_t   req_flit,
    input  wire             req_ready,

    input  wire             rsp_valid,
    input  noc_rsp_flit_t   rsp_flit,
    output wire             rsp_ready,

    // Each request of the copy engine that the queue takes.
    output wire                                tma_acc_valid,
    output wire                                tma_acc_amo,
    output wire [SRC_TAG_WIDTH-UUID_WIDTH-1:0] tma_acc_tag,

    // No request and no answer, here or on its way.
    output wire             empty
);
    localparam SRC_W      = `LOG2UP(NUM_SRCS);
    localparam TAG_VALUEW = SRC_TAG_WIDTH - UUID_WIDTH;
    localparam ENTRY_W    = `CLOG2(ENTRIES);
    localparam REQ_DEPTH  = 2;
    localparam RSP_DEPTH  = 2;
    localparam SECT_W     = `CLOG2(NOC_SECTORS);

    `STATIC_ASSERT(`IS_POW2(ENTRIES) && ENTRIES >= 2, ("the port's table must have a power of two of entries"))
    `STATIC_ASSERT(ENTRY_W <= NOC_TAG_WIDTH, ("%0d entries do not fit the packet's tag", ENTRIES))
    `STATIC_ASSERT(SM_PORT_LINE_SIZE == NOC_LINE_SIZE, ("the L1's line must be the packet's"))
    `STATIC_ASSERT(TMA_SRC >= 0 && TMA_SRC < NUM_SRCS, ("no source %0d", TMA_SRC))

    typedef struct packed {
        logic                      rw;
        logic [NOC_ADDR_WIDTH-1:0] line;
        logic [NOC_LINE_SIZE-1:0]  byteen;
        logic [NOC_LINE_BITS-1:0]  data;
        mem_bus_attr_t             attr;
        logic [TAG_VALUEW-1:0]     tag;
        logic [UUID_WIDTH-1:0]     uuid;
    } ask_t;

    // What the answer needs of its request.
    typedef struct packed {
    `ifdef SIMULATION
        logic [NOC_SECTORS-1:0]    smask;
        logic [UUID_WIDTH-1:0]     uuid;
    `endif
        logic [SRC_W-1:0]          src;
        logic [TAG_VALUEW-1:0]     tag;
    } open_t;

    typedef struct packed {
        logic [SRC_W-1:0]          src;
        logic [TAG_VALUEW-1:0]     tag;
        logic [UUID_WIDTH-1:0]     uuid;
        noc_req_hdr_t              hdr;
        logic [NOC_LINE_SIZE-1:0]  mask;
        logic [NOC_LINE_BITS-1:0]  data;
    } packet_t;

    ///////////////////////////////////////////////////////////////////////////
    // One request per cycle, round robin.

    wire [NUM_SRCS-1:0] src_valid;
    ask_t [NUM_SRCS-1:0] src_ask;

    for (genvar i = 0; i < NUM_SRCS; ++i) begin : g_src
        assign src_valid[i]      = src_bus_if[i].req_valid;
        assign src_ask[i].rw     = src_bus_if[i].req_data.rw;
        assign src_ask[i].line   = NOC_ADDR_WIDTH'(src_bus_if[i].req_data.addr);
        assign src_ask[i].byteen = src_bus_if[i].req_data.byteen;
        assign src_ask[i].data   = src_bus_if[i].req_data.data;
        assign src_ask[i].attr   = mem_bus_attr_t'(src_bus_if[i].req_data.attr);
        assign src_ask[i].tag    = src_bus_if[i].req_data.tag.value;
        assign src_ask[i].uuid   = src_bus_if[i].req_data.tag.uuid;
        assign src_bus_if[i].req_ready = push && (push_src == SRC_W'(i));
    end

    wire [`CLOG2(REQ_DEPTH+1)-1:0] fifo_size;
    reg  [SRC_W-1:0] rr_last_r;
    reg  [SRC_W-1:0] push_src;
    reg              push;

    always @(*) begin
        push     = 1'b0;
        push_src = '0;
        for (integer k = NUM_SRCS; k >= 1; --k) begin
            if (src_valid[(32'(rr_last_r) + k) % NUM_SRCS] && (32'(fifo_size) < REQ_DEPTH)) begin
                push     = 1'b1;
                push_src = SRC_W'((32'(rr_last_r) + k) % NUM_SRCS);
            end
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            rr_last_r <= '0;
        end else if (push) begin
            rr_last_r <= push_src;
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Each source's request as a packet, before the choice between them: the
    // coding of the bytes does not wait for the arbiter.

    noc_node_t self;
    assign self.part  = NOC_PART_WIDTH'(SM_ID / NOC_PART_SMS);
    assign self.kind  = NOC_SM;
    assign self.index = NOC_INDEX_WIDTH'(SM_ID % NOC_PART_SMS);

    packet_t [NUM_SRCS-1:0] src_pkt;

    for (genvar i = 0; i < NUM_SRCS; ++i) begin : g_packet
        ask_t ask;
        noc_byte_code_t code;
        assign ask  = src_ask[i];
        assign code = noc_code_bytes(ask.byteen);

        wire is_atomic = `VX_CFG_EXT_A_ENABLED && ask.attr.amo.amo_valid;
        wire has_bytes = ask.rw || is_atomic;
        `UNUSED_VAR (ask)
        // An atomic has 4 or 8 bytes, aligned: 8 fill both words of a doubleword.
        wire [NOC_LINE_SIZE/8-1:0] both_words;
        for (genvar w = 0; w < NOC_LINE_SIZE / 8; ++w) begin : g_word
            assign both_words[w] = ask.byteen[w * 8] && ask.byteen[w * 8 + 4];
        end

        always @(*) begin
            src_pkt[i] = '0;
            src_pkt[i].src  = SRC_W'(i);
            src_pkt[i].tag  = ask.tag;
            src_pkt[i].uuid = ask.uuid;
            src_pkt[i].mask = ask.byteen;
            src_pkt[i].data = ask.data;
            src_pkt[i].hdr.op         = NOC_RD;
            src_pkt[i].hdr.rqst       = self;
            src_pkt[i].hdr.ret        = self;
            src_pkt[i].hdr.addr       = ask.line;
            src_pkt[i].hdr.smask      = code.smask;
            src_pkt[i].hdr.aux.warp   = NOC_WARP_WIDTH'((32'(ask.attr.amo.hart_id) >> NT_BITS) & 32'(`VX_CFG_NUM_WARPS - 1));
            src_pkt[i].hdr.aux.thread = NOC_THREAD_WIDTH'(32'(ask.attr.amo.hart_id) & 32'(`VX_CFG_NUM_THREADS - 1));
            if (ask.attr.is_flush) begin
                src_pkt[i].hdr.op     = ask.attr.is_fence ? NOC_FENCE : NOC_FLUSH;
                src_pkt[i].hdr.scope  = NOC_SCOPE_GPU;
                src_pkt[i].hdr.smask  = '1;
            end else if (has_bytes) begin
                src_pkt[i].hdr.op        = is_atomic ? NOC_AT_RET : NOC_WR;
                src_pkt[i].hdr.bytes     = code.bytes;
                src_pkt[i].hdr.aux.first = code.first;
                src_pkt[i].hdr.aux.last  = code.last;
                if (is_atomic) begin
                    src_pkt[i].hdr.aux.aop   = 5'(ask.attr.amo.amo_op);
                    src_pkt[i].hdr.aux.esize = (| both_words) ? 2'd2 : 2'd1;
                    src_pkt[i].hdr.aux.ekind = noc_amo_kind(5'(ask.attr.amo.amo_op), ask.attr.amo.amo_unsigned);
                end
            end
        end
    end

    packet_t in_pkt;
    assign in_pkt = src_pkt[push_src];

    packet_t pkt;
    wire     fifo_empty;
    wire     pop;

    VX_fifo_queue #(
        .DATAW ($bits(packet_t)),
        .DEPTH (REQ_DEPTH)
    ) req_fifo (
        .clk      (clk),
        .reset    (reset),
        .push     (push),
        .pop      (pop),
        .data_in  (in_pkt),
        .data_out (pkt),
        .empty    (fifo_empty),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_full),
        .size     (fifo_size)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Its flits. The first one takes the table's entry.

    reg  [NOC_LEN_WIDTH-1:0] seq_r;
    reg  [ENTRY_W-1:0]       entry_r;
    wire [ENTRY_W-1:0]       entry_next;
    wire                     table_full, table_empty;

    wire has_answer = !(pkt.hdr.op inside {NOC_WR, NOC_AT});
    wire has_mask   = noc_has_mask_flit(pkt.hdr.op, pkt.hdr.bytes);
    wire [NOC_LEN_WIDTH-1:0] len = noc_req_len(pkt.hdr.op, pkt.hdr.smask, pkt.hdr.bytes);
    wire req_fire = req_valid && req_ready;
    wire acquire  = req_fire && req_head && has_answer;

    assign req_head  = (seq_r == '0);
    assign req_tail  = (seq_r == len - NOC_LEN_WIDTH'(1));
    assign req_valid = ~fifo_empty && ~(req_head && has_answer && table_full);
    assign pop       = req_fire && req_tail;

    always @(posedge clk) begin
        if (reset) begin
            seq_r <= '0;
        end else if (req_fire) begin
            seq_r <= req_tail ? '0 : (seq_r + NOC_LEN_WIDTH'(1));
        end
        if (acquire) begin
            entry_r <= entry_next;
        end
    end

    wire [SECT_W-1:0] sector = noc_kth_sector(pkt.hdr.smask, seq_r - NOC_LEN_WIDTH'(has_mask));

    always @(*) begin
        req_flit.hdr     = pkt.hdr;
        req_flit.hdr.tag = has_answer ? NOC_TAG_WIDTH'(req_head ? entry_next : entry_r) : '0;
        req_flit.data    = (has_mask && req_head) ? NOC_SECTOR_BITS'(pkt.mask)
                                                  : pkt.data[sector * NOC_SECTOR_BITS +: NOC_SECTOR_BITS];
    `ifdef SIMULATION
        req_flit.trace   = NOC_TRACE_WIDTH'(pkt.uuid);
    `endif
    end

    ///////////////////////////////////////////////////////////////////////////
    // Answers: a queue, then a register while the table is read.

    noc_rsp_flit_t buf_flit, ans_r;
    wire buf_valid;
    reg  ans_valid_r;
    wire ans_taken;
    wire load = buf_valid && (~ans_valid_r || ans_taken);

    VX_elastic_buffer #(
        .DATAW ($bits(noc_rsp_flit_t)),
        .SIZE  (RSP_DEPTH)
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (rsp_valid),
        .ready_in  (rsp_ready),
        .data_in   (rsp_flit),
        .data_out  (buf_flit),
        .ready_out (load),
        .valid_out (buf_valid)
    );

    VX_allocator #(
        .SIZE (ENTRIES)
    ) allocator (
        .clk          (clk),
        .reset        (reset),
        .acquire_en   (acquire),
        .acquire_addr (entry_next),
        .release_en   (load),
        .release_addr (ENTRY_W'(buf_flit.hdr.tag)),
        .empty        (table_empty),
        .full         (table_full)
    );

    open_t open_in, open_out;
    assign open_in.src = pkt.src;
    assign open_in.tag = pkt.tag;
`ifdef SIMULATION
    assign open_in.smask = pkt.hdr.smask;
    assign open_in.uuid  = pkt.uuid;
`endif

    VX_ram #(
        .DATAW   ($bits(open_t)),
        .SIZE    (ENTRIES),
        .PORTS   ("1R1W"),
        .LATENCY (1)
    ) open_table (
        .clk      (clk),
        .reset    (reset),
        .read     (load),
        .raddr    (ENTRY_W'(buf_flit.hdr.tag)),
        `UNUSED_PIN (rd_ready),
        .rdata    (open_out),
        .write    (acquire),
        .wmask    (1'b1),
        .waddr    (entry_next),
        .wdata    (open_in),
        `UNUSED_PIN (wr_ready)
    );

    always @(posedge clk) begin
        if (reset) begin
            ans_valid_r <= 1'b0;
        end else begin
            ans_valid_r <= load || (ans_valid_r && ~ans_taken);
        end
        if (load) begin
            ans_r <= buf_flit;
        end
    end

    wire [NUM_SRCS-1:0] src_rsp_ready;
    // Holds every answer: safe only while no taker, nor the SM-to-SM network it sends into, waits for one.
    assign ans_taken = ans_valid_r && src_rsp_ready[open_out.src];

    for (genvar i = 0; i < NUM_SRCS; ++i) begin : g_answer
        assign src_bus_if[i].rsp_valid          = ans_valid_r && (open_out.src == SRC_W'(i));
        assign src_bus_if[i].rsp_data.data      = ans_r.data;
        assign src_bus_if[i].rsp_data.tag.value = open_out.tag;
    `ifdef SIMULATION
        assign src_bus_if[i].rsp_data.tag.uuid  = open_out.uuid;
    `else
        assign src_bus_if[i].rsp_data.tag.uuid  = '0;
    `endif
        assign src_rsp_ready[i] = src_bus_if[i].rsp_ready;
    end

    ///////////////////////////////////////////////////////////////////////////

    if (TMA_SRC != 0) begin : g_tma_acc
        assign tma_acc_valid = push && (push_src == SRC_W'(TMA_SRC));
        assign tma_acc_amo   = src_ask[TMA_SRC].attr.amo.amo_valid;
        assign tma_acc_tag   = src_ask[TMA_SRC].tag;
    end else begin : g_no_tma_acc
        assign tma_acc_valid = 1'b0;
        assign tma_acc_amo   = 1'b0;
        assign tma_acc_tag   = '0;
    end

    assign empty = fifo_empty && table_empty && ~buf_valid && ~ans_valid_r;

    // What a packet does not carry must not be there, or follow from the rest.
    ask_t ask;
    noc_byte_code_t code;
    assign ask  = src_ask[push_src];
    assign code = noc_code_bytes(ask.byteen);
    wire is_atomic = `VX_CFG_EXT_A_ENABLED && ask.attr.amo.amo_valid;
    wire [7:0] atomic_bytes = 8'($countones(ask.byteen));
    `UNUSED_VAR (pkt.uuid)
    `UNUSED_VAR (buf_flit)
    `UNUSED_VAR (ans_r)
    `UNUSED_VAR (ask)
    `UNUSED_VAR (code)
    `UNUSED_VAR (is_atomic)
    `UNUSED_VAR (atomic_bytes)
    wire [NOC_MEM_ADDR-1:0] byte_addr = {ask.line, noc_kth_sector(code.smask, '0), NOC_BYTE_WIDTH'(0)};
    `RUNTIME_ASSERT(~push || ask.attr.is_flush || (ask.attr.is_addr_io == noc_is_io(byte_addr)), ("%t: *** %s: the I/O property of 0x%0h does not follow from the address", $time, INSTANCE_ID, byte_addr))
    `RUNTIME_ASSERT(~push || ask.attr.is_flush || (code.smask != '0), ("%t: *** %s: a request for no byte of 0x%0h", $time, INSTANCE_ID, byte_addr))
    `RUNTIME_ASSERT(~push || ~(ask.attr.is_addr_local || ask.attr.is_addr_om), ("%t: *** %s: 0x%0h is not for the L2", $time, INSTANCE_ID, byte_addr))
    `RUNTIME_ASSERT(~push || ~ask.attr.is_fence || ask.attr.is_flush, ("%t: *** %s: a fence without its flush", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~push || ~is_atomic || (~ask.rw && atomic_bytes inside {8'd4, 8'd8}), ("%t: *** %s: an atomic of %0d bytes", $time, INSTANCE_ID, atomic_bytes))
    `RUNTIME_ASSERT(~push || ~(ask.attr.is_addr_remote || ask.attr.is_lacc || ask.attr.is_fence_cta), ("%t: *** %s: an SM-to-SM or CTA request at the L2's port", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~push || ~(ask.attr.is_inval || (is_atomic && ask.attr.amo.amo_pair)), ("%t: *** %s: an L1 operation at the L2's port", $time, INSTANCE_ID))
    // A push finds its place by its header, not by this table: it needs a taker of its own.
    `RUNTIME_ASSERT(~rsp_valid || (rsp_flit.hdr.op == NOC_DATA && rsp_flit.hdr.dst == self), ("%t: *** %s: a reply that this port did not ask for", $time, INSTANCE_ID))
`ifdef SIMULATION
    `RUNTIME_ASSERT(~ans_valid_r || (ans_r.hdr.smask == open_out.smask), ("%t: *** %s: a reply with sectors %b for a request of %b", $time, INSTANCE_ID, ans_r.hdr.smask, open_out.smask))
`endif

endmodule
