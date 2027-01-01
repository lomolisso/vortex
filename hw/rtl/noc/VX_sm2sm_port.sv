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

// An SM's port on the network between SMs. Its requests, its TMA copies' lines
// and its answers become packets of flits on one link; arriving flits
// become whole requests and answers again. Requests are class 0 and answers
// class 1, and neither waits for the other except for a turn on the wires.
//
// The core's requests and the lines of its TPC's TMA engine take turns packet
// by packet. A packet's flits come straight out of the register that offers it,
// which is held until the last has left.
module VX_sm2sm_port import VX_gpu_pkg::*, VX_noc_pkg::*, VX_sm2sm_pkg::*, VX_dlmem_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter CORE_ID = 0
) (
    input  wire             clk,
    input  wire             reset,

    // From the SM; dst is the target's index in the GPC.
    VX_dlmem_bus_if.slave   req_in_if,      // dlmem_req_pkt_t
`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_dlmem_bus_if.slave   line_in_if,     // dlmem_line_pkt_t
`endif
    VX_dlmem_bus_if.slave   rsp_in_if,      // dlmem_rsp_pkt_t

    // To the SM.
    VX_dlmem_bus_if.master  req_out_if,     // dlmem_arr_pkt_t
    VX_dlmem_bus_if.master  rsp_out_if,     // dlmem_rsp_pkt_t

    output sm2sm_flit_t     up_flit,
    input  sm2sm_credit_t   up_credit,
    input  sm2sm_flit_t     dn_flit,
    output sm2sm_credit_t   dn_credit,

    output wire             empty
);
    localparam C            = SM2SM_CLASSES;
    localparam SECTOR_WORDS = NOC_SECTOR_SIZE / LSU_WORD_SIZE;
    localparam SWORD_BITS   = `CLOG2(SECTOR_WORDS);
    localparam WORD_BITS    = LSU_WORD_SIZE * 8;
    localparam GPC_BASE     = CORE_ID / SMS_PER_GPC * SMS_PER_GPC;
    localparam PART         = CORE_ID / NOC_PART_SMS;
    localparam CID_WIDTH    = `UP(`CLOG2(NUM_TOTAL_CORES));

    `STATIC_ASSERT (DLMEM_LINE_SIZE == NOC_LINE_SIZE, ("a packet's bytes lie in one line"))
    `STATIC_ASSERT (DLMEM_LMEM_AW <= NOC_BAR_WIDTH, ("an mbarrier's word address of %0d bits does not fit the packet's %0d", DLMEM_LMEM_AW, NOC_BAR_WIDTH))
    // The highest bit of a request's tag says that it names a CTA slot.
    `STATIC_ASSERT (DLMEM_TAG_W < NOC_TAG_WIDTH && DLMEM_ACK_W < NOC_TAG_WIDTH, ("an SM-to-SM tag of %0d bits does not fit the packet's %0d", DLMEM_TAG_W, NOC_TAG_WIDTH))
    `STATIC_ASSERT (NW_BITS <= NOC_WARP_WIDTH && NT_BITS <= NOC_THREAD_WIDTH, ("a hart's warp and thread do not fit the packet"))

    function automatic noc_node_t node(input logic [DLMEM_CORE_W-1:0] core);
        node.part  = NOC_PART_WIDTH'(PART);
        node.kind  = NOC_SM;
        node.index = NOC_INDEX_WIDTH'(GPC_BASE % NOC_PART_SMS + 32'(core));
    endfunction

    function automatic logic [DLMEM_CORE_W-1:0] core_of(input logic [NOC_INDEX_WIDTH-1:0] index);
        return DLMEM_CORE_W'(32'(index) - (GPC_BASE % NOC_PART_SMS));
    endfunction

    ///////////////////////////////////////////////////////////////////////////
    // Requests out

    dlmem_req_pkt_t req;
    assign req = dlmem_req_pkt_t'(req_in_if.data);

    // An access of one lane is one run of bytes in one sector.
    wire [DLMEM_LINE_BITS-1:0] req_word = req.addr[DLMEM_LINE_BITS-1:0];
    wire [DLMEM_WA-1:0] req_first, req_last;
    VX_priority_encoder #(
        .N (LSU_WORD_SIZE)
    ) first_sel (
        .data_in    (req.byteen),
        `UNUSED_PIN (onehot_out),
        .index_out  (req_first),
        `UNUSED_PIN (valid_out)
    );
    assign req_last = req_first + DLMEM_WA'($countones(req.byteen) - 1);

    noc_sm_req_hdr_t word_hdr;
    always @(*) begin
        word_hdr            = '0;
        word_hdr.op         = (req.op == DLMEM_OP_LD) ? NOC_SM_RD
                            : (req.op == DLMEM_OP_ST) ? NOC_SM_WR
                            : req.mbar_valid          ? NOC_SM_AT : NOC_SM_AT_RET;
        word_hdr.dst        = node(req_in_if.dst);
        word_hdr.rqst       = node(req.src);
        word_hdr.ret        = node(req.src);
        word_hdr.tag        = NOC_TAG_WIDTH'(req.tag);
        word_hdr.smline     = NOC_SMLINE_WIDTH'(req.addr >> DLMEM_LINE_BITS);
        word_hdr.bar_valid  = req.mbar_valid;
        word_hdr.bar        = NOC_BAR_WIDTH'(req.mbar_addr);
        word_hdr.smask      = NOC_SECTORS'(1) << req_word[DLMEM_LINE_BITS-1:SWORD_BITS];
        word_hdr.bytes      = NOC_BYTES_RUN;
        // With an mbarrier the write tells the target alone.
        word_hdr.ackw       = (word_hdr.op == NOC_SM_WR) && ~req.mbar_valid;
        word_hdr.aux.aop    = 5'(req.amo_op);
        word_hdr.aux.esize  = (& req.byteen) ? 2'd2 : 2'd1;
        word_hdr.aux.ekind  = noc_amo_kind(5'(req.amo_op), req.amo_unsigned);
        word_hdr.aux.warp   = NOC_WARP_WIDTH'((32'(req.hart_id) >> NT_BITS) & 32'(`VX_CFG_NUM_WARPS - 1));
        word_hdr.aux.thread = NOC_THREAD_WIDTH'(32'(req.hart_id) & 32'(`VX_CFG_NUM_THREADS - 1));
        word_hdr.aux.first  = {req_word[SWORD_BITS-1:0], req_first};
        word_hdr.aux.last   = {req_word[SWORD_BITS-1:0], req_last};
    end

    // The comparand of a compare-and-swap lies at the operand's place in the
    // other half of its sector.
    wire [SECTOR_WORDS-1:0][WORD_BITS-1:0] word_data;
    for (genvar w = 0; w < SECTOR_WORDS; ++w) begin : g_word_data
    `ifdef VX_CFG_EXT_ZACAS_ENABLE
        assign word_data[w] = (req_word[SWORD_BITS-1] == 1'(w / (SECTOR_WORDS / 2))) ? req.data : req.amo_cmp;
    `else
        assign word_data[w] = req.data;
    `endif
    end

    wire             req_valid, req_head, req_tail, req_ready;
    noc_sm_req_hdr_t req_hdr;
    wire [SM2SM_FLIT_BITS-1:0] req_data;

`ifdef VX_CFG_EXT_DXA_ENABLE
    dlmem_line_pkt_t line;
    assign line = dlmem_line_pkt_t'(line_in_if.data);

    noc_byte_code_t line_code;
    assign line_code = noc_code_bytes(line.byteen);

    noc_sm_req_hdr_t line_hdr;
    always @(*) begin
        line_hdr           = '0;
        line_hdr.op        = line.is_amo ? NOC_SM_AT : NOC_SM_WR;
        line_hdr.dst       = node(line_in_if.dst);
        line_hdr.rqst      = node(line.src);
        line_hdr.ret       = node(line.src);
        line_hdr.tag       = {1'b1, (NOC_TAG_WIDTH-1)'(line.slot)};
        line_hdr.smline    = NOC_SMLINE_WIDTH'(line.line);
        line_hdr.bar_valid = 1'b1;
        line_hdr.bar       = NOC_BAR_WIDTH'(line.mbar_addr);
        line_hdr.smask     = line_code.smask;
        line_hdr.bytes     = line_code.bytes;
        line_hdr.aux.first = line_code.first;
        line_hdr.aux.last  = line_code.last;
        if (line.is_amo) begin
            line_hdr.aux.aop    = 5'(line.amo_op);
            line_hdr.aux.esize  = (line_code.last - line_code.first == NOC_BYTE_WIDTH'(7)) ? 2'd2 : 2'd1;
            line_hdr.aux.ekind  = noc_amo_kind(5'(line.amo_op), line.amo_unsigned);
            line_hdr.aux.warp   = NOC_WARP_WIDTH'((32'(line.hart_id) >> NT_BITS) & 32'(`VX_CFG_NUM_WARPS - 1));
            line_hdr.aux.thread = NOC_THREAD_WIDTH'(32'(line.hart_id) & 32'(`VX_CFG_NUM_THREADS - 1));
        end
    end

    // A line's flits: the mask if it needs one, then its blocks.
    reg  [NOC_LEN_WIDTH-1:0] seq_r;
    wire [NOC_LEN_WIDTH-1:0] len = sm2sm_req_len(line_hdr.op, line_hdr.smask, line_hdr.bytes);
    wire has_mask = noc_has_mask_flit(line_hdr.op, line_hdr.bytes);
    wire [SM2SM_BLOCK_WIDTH-1:0] block = sm2sm_kth_block(line_hdr.smask, seq_r - NOC_LEN_WIDTH'(has_mask));

    // After a packet the other source goes first. An open packet is the line's.
    reg  last_line_r;
    wire open     = (seq_r != '0);
    wire sel_line = open || (last_line_r ? ~req_in_if.valid : line_in_if.valid);

    assign req_valid = sel_line ? line_in_if.valid : req_in_if.valid;
    assign req_head  = ~open;
    assign req_tail  = ~sel_line || (seq_r == len - NOC_LEN_WIDTH'(1));
    assign req_hdr   = sel_line ? line_hdr : word_hdr;
    assign req_data  = ~sel_line               ? {SM2SM_FLIT_SECTORS{word_data}}
                     : (has_mask && ~open)     ? SM2SM_FLIT_BITS'(line.byteen)
                     : line.data[block * SM2SM_FLIT_BITS +: SM2SM_FLIT_BITS];
    assign req_in_if.ready  = req_ready && ~sel_line;
    assign line_in_if.ready = req_ready && sel_line && req_tail;

    always @(posedge clk) begin
        if (reset) begin
            seq_r       <= '0;
            last_line_r <= 1'b1;
        end else if (req_valid && req_ready) begin
            seq_r       <= req_tail ? '0 : (seq_r + NOC_LEN_WIDTH'(1));
            last_line_r <= sel_line;
        end
    end

    `RUNTIME_ASSERT (~line_in_if.valid || (line.byteen != '0), ("%t: *** %s: a line packet without a byte", $time, INSTANCE_ID))
`else
    assign req_valid = req_in_if.valid;
    assign req_head  = 1'b1;
    assign req_tail  = 1'b1;
    assign req_hdr   = word_hdr;
    assign req_data  = {SM2SM_FLIT_SECTORS{word_data}};
    assign req_in_if.ready = req_ready;
`endif

    `RUNTIME_ASSERT (~req_in_if.valid || (req.op inside {DLMEM_OP_LD, DLMEM_OP_ST, DLMEM_OP_AMO}), ("%t: *** %s: no such operation: %0d", $time, INSTANCE_ID, req.op))
    wire [LSU_WORD_SIZE:0] req_run = ((LSU_WORD_SIZE + 1)'(1) << $countones(req.byteen)) - (LSU_WORD_SIZE + 1)'(1);
    `RUNTIME_ASSERT (~req_in_if.valid || ({1'b0, req.byteen} == (req_run << req_first)), ("%t: *** %s: byte enables %b are not one run", $time, INSTANCE_ID, req.byteen))

    ///////////////////////////////////////////////////////////////////////////
    // Answers out

    dlmem_rsp_pkt_t rsp;
    assign rsp = dlmem_rsp_pkt_t'(rsp_in_if.data);

    noc_sm_rsp_hdr_t rsp_hdr;
    always @(*) begin
        rsp_hdr       = '0;
        rsp_hdr.op    = rsp.ack ? NOC_ACK : NOC_DATA;
        rsp_hdr.dst   = node(rsp_in_if.dst);
        // An acknowledgement's count and phase also spread the paths they take.
        rsp_hdr.tag   = rsp.ack ? NOC_TAG_WIDTH'({rsp.data[DLMEM_ACK_W-1:0], rsp.tag[0]}) : NOC_TAG_WIDTH'(rsp.tag);
        rsp_hdr.smask = NOC_SECTORS'(~rsp.ack);
    end

    ///////////////////////////////////////////////////////////////////////////
    // The link

    sm2sm_body_t req_body, rsp_body;
    always @(*) begin
        req_body      = '0;
        req_body.hdr  = SM2SM_HDR_WIDTH'(req_hdr) << (SM2SM_HDR_WIDTH - SM2SM_REQ_HDR_WIDTH);
        req_body.data = req_data;
        rsp_body      = '0;
        rsp_body.hdr  = SM2SM_HDR_WIDTH'(rsp_hdr) << (SM2SM_HDR_WIDTH - SM2SM_RSP_HDR_WIDTH);
        rsp_body.data = {(SM2SM_FLIT_SECTORS * SECTOR_WORDS){rsp.data}};
    end

    wire tx_empty;

    VX_link_tx #(
        .INSTANCE_ID (`SFORMATF(("%s-tx", INSTANCE_ID))),
        .DATAW       (SM2SM_BODY_WIDTH),
        .CLASSES     (C),
        .CREDITS     ({C{16'(SM2SM_DEPTH)}}),
        .MAX_LEN     ({16'(SM2SM_RSP_MAX_LEN), 16'(SM2SM_REQ_MAX_LEN)}),
        .CLASS_WIDTH (NOC_CLASS_WIDTH)
    ) tx (
        .clk         (clk),
        .reset       (reset),
        .in_valid    ({rsp_in_if.valid, req_valid}),
        .in_head     ({1'b1, req_head}),
        .in_tail     ({1'b1, req_tail}),
        .in_data     ({rsp_body, req_body}),
        .in_ready    ({rsp_in_if.ready, req_ready}),
        .empty       (tx_empty),
        .link_valid  (up_flit.valid),
        .link_class  (up_flit.cls),
        .link_head   (up_flit.head),
        .link_tail   (up_flit.tail),
        .link_data   (up_flit.body),
        .link_credit (up_credit)
    );

    wire         [C-1:0] rx_valid, rx_head, rx_tail, rx_ready;
    sm2sm_body_t [C-1:0] rx_body;

    VX_link_rx #(
        .INSTANCE_ID (`SFORMATF(("%s-rx", INSTANCE_ID))),
        .DATAW       (SM2SM_BODY_WIDTH),
        .CLASSES     (C),
        .CREDITS     ({C{16'(SM2SM_DEPTH)}}),
        .CLASS_WIDTH (NOC_CLASS_WIDTH)
    ) rx (
        .clk         (clk),
        .reset       (reset),
        .link_valid  (dn_flit.valid),
        .link_class  (dn_flit.cls),
        .link_head   (dn_flit.head),
        .link_tail   (dn_flit.tail),
        .link_data   (dn_flit.body),
        .link_credit (dn_credit),
        .out_valid   (rx_valid),
        .out_head    (rx_head),
        .out_tail    (rx_tail),
        .out_data    (rx_body),
        .out_ready   (rx_ready)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Requests in: one packet is gathered at a time.

    noc_sm_req_hdr_t rx_hdr, arr_hdr_r;
    assign rx_hdr = rx_body[0].hdr[SM2SM_HDR_WIDTH-1 -: SM2SM_REQ_HDR_WIDTH];

    reg  arr_valid_r;
    wire arr_taken = arr_valid_r && req_out_if.ready;
    wire rx_fire   = rx_valid[0] && rx_ready[0];
    assign rx_ready[0] = ~arr_valid_r || arr_taken;

    always @(posedge clk) begin
        if (reset) begin
            arr_valid_r <= 1'b0;
        end else if (rx_fire) begin
            arr_valid_r <= rx_tail[0];
        end else if (arr_taken) begin
            arr_valid_r <= 1'b0;
        end
        if (rx_fire) begin
            arr_hdr_r <= rx_hdr;
        end
    end

    wire [NOC_SECTOR_BITS-1:0] arr_sector;      // of a request that has one

`ifdef VX_CFG_EXT_DXA_ENABLE
    reg  [NOC_LEN_WIDTH-1:0] rx_seq_r;
    reg  [SM2SM_LINE_FLITS-1:0][SM2SM_FLIT_BITS-1:0] line_r;
    reg  [NOC_LINE_SIZE-1:0] mask_r;

    wire rx_has_mask = noc_has_mask_flit(rx_hdr.op, rx_hdr.bytes);
    wire [SM2SM_BLOCK_WIDTH-1:0] rx_block = sm2sm_kth_block(rx_hdr.smask, rx_seq_r - NOC_LEN_WIDTH'(rx_has_mask));

    always @(posedge clk) begin
        if (reset) begin
            rx_seq_r <= '0;
        end else if (rx_fire) begin
            rx_seq_r <= rx_tail[0] ? '0 : (rx_seq_r + NOC_LEN_WIDTH'(1));
        end
        if (rx_fire) begin
            if (rx_has_mask && rx_head[0]) begin
                mask_r <= NOC_LINE_SIZE'(rx_body[0].data);
            end else begin
                line_r[rx_block] <= rx_body[0].data;
            end
        end
    end
    wire [NOC_SECTORS-1:0][NOC_SECTOR_BITS-1:0] arr_sectors = line_r;
    assign arr_sector = arr_sectors[noc_kth_sector(arr_hdr_r.smask, '0)];

    `RUNTIME_ASSERT (~rx_valid[0] || (rx_head[0] == (rx_seq_r == '0) && rx_tail[0] == (rx_seq_r == sm2sm_req_len(rx_hdr.op, rx_hdr.smask, rx_hdr.bytes) - NOC_LEN_WIDTH'(1))), ("%t: *** %s: a packet of the wrong length", $time, INSTANCE_ID))
`else
    reg [NOC_SECTOR_BITS-1:0] sector_r;
    always @(posedge clk) begin
        if (rx_fire) begin
            sector_r <= rx_body[0].data[NOC_SECTOR_BITS-1:0];
        end
    end
    assign arr_sector = sector_r;

    `RUNTIME_ASSERT (~rx_valid[0] || (rx_head[0] && rx_tail[0]), ("%t: *** %s: a request of more than one flit", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~arr_valid_r || ~arr_hdr_r.tag[NOC_TAG_WIDTH-1], ("%t: *** %s: a TMA copy's packet without a TMA engine", $time, INSTANCE_ID))
`endif

    wire [SWORD_BITS-1:0] arr_word = arr_hdr_r.aux.first[NOC_BYTE_WIDTH-1:DLMEM_WA];
`ifdef VX_CFG_EXT_ZACAS_ENABLE
    // A comparand travels in the other half of the sector.
    wire [SWORD_BITS-1:0] arr_cmp_word = arr_word ^ SWORD_BITS'(SECTOR_WORDS / 2);
`endif
    wire [CID_WIDTH-1:0]  arr_cid  = CID_WIDTH'(32'(arr_hdr_r.rqst.part) * NOC_PART_SMS + 32'(arr_hdr_r.rqst.index));
    wire [NOC_LINE_SIZE-1:0] arr_mask;

    dlmem_arr_pkt_t arr;
    always @(*) begin
        arr                   = '0;
        arr.word.src          = core_of(arr_hdr_r.rqst.index);
        arr.word.op           = (arr_hdr_r.op == NOC_SM_RD) ? DLMEM_OP_LD
                              : (arr_hdr_r.op == NOC_SM_WR) ? DLMEM_OP_ST : DLMEM_OP_AMO;
        arr.word.addr         = {DLMEM_LINE_AW'(arr_hdr_r.smline), noc_kth_sector(arr_hdr_r.smask, '0), arr_word};
        arr.word.byteen       = arr_mask[{noc_kth_sector(arr_hdr_r.smask, '0), arr_word, DLMEM_WA'(0)} +: LSU_WORD_SIZE];
        arr.word.data         = arr_sector[arr_word * WORD_BITS +: WORD_BITS];
        arr.word.amo_op       = amo_op_e'(arr_hdr_r.aux.aop);
        arr.word.amo_unsigned = (arr_hdr_r.aux.ekind == NOC_ELEM_UNSIGNED);
        arr.word.hart_id      = (HART_ID_WIDTH'(arr_cid) << (NW_BITS + NT_BITS))
                              | (HART_ID_WIDTH'(arr_hdr_r.aux.warp) << NT_BITS)
                              | HART_ID_WIDTH'(arr_hdr_r.aux.thread);
    `ifdef VX_CFG_EXT_ZACAS_ENABLE
        arr.word.amo_cmp      = arr_sector[arr_cmp_word * WORD_BITS +: WORD_BITS];
    `endif
        arr.word.mbar_valid   = arr_hdr_r.bar_valid;
        arr.word.mbar_addr    = DLMEM_LMEM_AW'(arr_hdr_r.bar);
        arr.word.tag          = DLMEM_TAG_W'(arr_hdr_r.tag);
    `ifdef VX_CFG_EXT_DXA_ENABLE
        arr.from_tma          = arr_hdr_r.tag[NOC_TAG_WIDTH-1];
        arr.is_line           = (arr_hdr_r.op == NOC_SM_WR) && arr_hdr_r.bar_valid;
        arr.line_byteen       = arr_mask;
        arr.line_data         = line_r;
    `endif
    end

`ifdef VX_CFG_EXT_DXA_ENABLE
    assign arr_mask = (arr_hdr_r.bytes == NOC_BYTES_MASK) ? mask_r
                    : noc_byte_mask(arr_hdr_r.smask, arr_hdr_r.bytes, arr_hdr_r.aux.first, arr_hdr_r.aux.last);
`else
    assign arr_mask = noc_byte_mask(arr_hdr_r.smask, arr_hdr_r.bytes, arr_hdr_r.aux.first, arr_hdr_r.aux.last);
`endif

    assign req_out_if.valid = arr_valid_r;
    assign req_out_if.data  = arr;
    assign req_out_if.dst   = core_of(arr_hdr_r.dst.index);

    `RUNTIME_ASSERT (~rx_valid[0] || (rx_hdr.dst == node(DLMEM_CORE_W'(CORE_ID - GPC_BASE))), ("%t: *** %s: a request at the wrong SM", $time, INSTANCE_ID))

    ///////////////////////////////////////////////////////////////////////////
    // Answers in

    noc_sm_rsp_hdr_t rx_rsp_hdr;
    assign rx_rsp_hdr = rx_body[1].hdr[SM2SM_HDR_WIDTH-1 -: SM2SM_RSP_HDR_WIDTH];

    dlmem_rsp_pkt_t rx_rsp;
    always @(*) begin
        rx_rsp      = '0;
        rx_rsp.ack  = (rx_rsp_hdr.op == NOC_ACK);
        rx_rsp.tag  = rx_rsp.ack ? DLMEM_TAG_W'(rx_rsp_hdr.tag[0]) : DLMEM_TAG_W'(rx_rsp_hdr.tag);
        rx_rsp.data = rx_rsp.ack ? `VX_CFG_XLEN'(rx_rsp_hdr.tag[1 +: DLMEM_ACK_W]) : rx_body[1].data[`VX_CFG_XLEN-1:0];
    end

    VX_pipe_buffer #(
        .DATAW (DLMEM_CORE_W + DLMEM_RSP_DATAW)
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (rx_valid[1]),
        .ready_in  (rx_ready[1]),
        .data_in   ({core_of(rx_rsp_hdr.dst.index), rx_rsp}),
        .data_out  ({rsp_out_if.dst, rsp_out_if.data}),
        .valid_out (rsp_out_if.valid),
        .ready_out (rsp_out_if.ready)
    );

    `RUNTIME_ASSERT (~rx_valid[1] || (rx_head[1] && rx_tail[1] && rx_rsp_hdr.dst == node(DLMEM_CORE_W'(CORE_ID - GPC_BASE))), ("%t: *** %s: an answer of the wrong length or at the wrong SM", $time, INSTANCE_ID))

    assign empty = tx_empty && ~req_valid && ~rsp_in_if.valid
                && (rx_valid == '0) && ~arr_valid_r && ~rsp_out_if.valid;

    `UNUSED_VAR (rx_body)
    `UNUSED_VAR (rx_hdr)
    `UNUSED_VAR (rx_rsp_hdr)
    `UNUSED_VAR ({rx_head, rx_tail})
    `UNUSED_VAR (arr_hdr_r)
    `UNUSED_VAR (req)

endmodule
