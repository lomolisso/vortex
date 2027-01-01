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

// One SM's port to the L2, cycle for cycle sm_port_ref::SmEgressRef and
// SmIngressRef. Nothing else uses it: messages between SMs have a port of
// their own (VX_sm2sm_port).
//
// Egress: the L1TEX sources' line requests enter one in-order FIFO, one per
// cycle round robin over the sources. Its head has the link of EGRESS_BYTES /
// FLIT flits per cycle. A packet's header rides in the link's side field with
// its first flit: a write then sends its touched sectors and, when one is
// partial, the line's byte mask as one more flit; any other packet is one flit
// (a read's or a fence's header, an atomic's operand sector). The deserialiser
// at the far end rebuilds the request; a packet whose last flit is sent leaves
// once the output register takes it.
//
// Ingress: L2 replies pass their input register, then the ingress link's gate
// (VX_sm_ingress) and return to their source.
module VX_sm_port import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_SRCS      = 1,    // L1TEX sources: 0 the L1, 1 the TMA engine
    parameter SRC_TAG_WIDTH = UUID_WIDTH + 1,
    parameter LINE_SIZE     = SM_PORT_LINE_SIZE
) (
    input wire              clk,
    input wire              reset,

    VX_mem_bus_if.slave     src_bus_if [NUM_SRCS],
    VX_mem_bus_if.master    mem_bus_if,

    // Each request of source 1 (the TMA engine) the request FIFO takes.
    output wire                                tma_acc_valid,
    output wire                                tma_acc_amo,
    output wire [SRC_TAG_WIDTH-UUID_WIDTH-1:0] tma_acc_tag,

    output wire             empty
);
    localparam FLIT       = `VX_CFG_SM_EGRESS_BEAT;
    localparam FLIT_BITS  = FLIT * 8;
    localparam SECTORS    = LINE_SIZE / FLIT;
    localparam SECT_W     = `CLOG2(SECTORS + 1);
    localparam SIDX_W     = `LOG2UP(SECTORS);
    localparam UNITS      = `VX_CFG_SM_EGRESS_BYTES / FLIT;
    localparam ING_UNITS  = `VX_CFG_SM_INGRESS_BYTES / FLIT;
    localparam SRC_W      = `LOG2UP(NUM_SRCS);
    localparam LADDR_W    = `VX_CFG_MEM_ADDR_WIDTH - `CLOG2(LINE_SIZE);
    localparam MEM_TAG_W  = SRC_TAG_WIDTH + SECT_W + SRC_W;
    localparam CNT_W      = `CLOG2(SECTORS + 2);
    // The serialiser's skid: the packet on the link and the next one, so the
    // link never idles on its own ready loop.
    localparam REQ_DEPTH  = 2;
    // A packet's header: rw, line address, attributes, tag, the sectors it
    // names, whether a byte-mask flit follows, and an atomic's operand bytes.
    localparam HDR_W      = 1 + LADDR_W + MEM_ATTR_WIDTH + MEM_TAG_W + SECTORS + 1 + FLIT;
    localparam REQ_PAYLOAD = 1 + LADDR_W + LINE_SIZE * 8 + LINE_SIZE + MEM_ATTR_WIDTH + MEM_TAG_W;
    localparam LINK_W     = HDR_W + FLIT_BITS;

`ifndef DBG_TRACE_MEM
    `UNUSED_SPARAM (INSTANCE_ID)
`endif

    `STATIC_ASSERT (FLIT == `VX_CFG_DCACHE_SECTOR_SIZE, ("sm port: the flit must be the L1 sector"))
    `STATIC_ASSERT (UNITS >= 1 && `VX_CFG_SM_EGRESS_BYTES % FLIT == 0 && `VX_CFG_SM_INGRESS_BYTES % FLIT == 0,
        ("sm port: the egress and ingress must be whole flits"))
    `STATIC_ASSERT (LINE_SIZE % FLIT == 0, ("sm port: the line must be whole sectors"))
    `STATIC_ASSERT (LINE_SIZE <= FLIT_BITS, ("sm port: a line's byte mask must fit one flit"))
    `STATIC_ASSERT (NUM_SRCS >= 1 && NUM_SRCS <= 2, ("sm port: one L1 and at most one TMA source"))

    ///////////////////////////////////////////////////////////////////////////
    // Request-class sources.

    wire [NUM_SRCS-1:0]                  rs_valid;
    wire [NUM_SRCS-1:0][REQ_PAYLOAD-1:0] rs_payload;
    wire [NUM_SRCS-1:0]                  rs_ready;

    for (genvar i = 0; i < NUM_SRCS; ++i) begin : g_src
        wire [LINE_SIZE-1:0] be = src_bus_if[i].req_data.byteen;
        mem_bus_attr_t attr;
        assign attr = mem_bus_attr_t'(src_bus_if[i].req_data.attr);
        `UNUSED_VAR (attr)

        wire [SECTORS-1:0] touched;
        for (genvar s = 0; s < SECTORS; ++s) begin : g_sect
            assign touched[s] = (| be[s * FLIT +: FLIT]);
        end
        wire [SECT_W-1:0] n_touched;
        `POP_COUNT(n_touched, touched);

        wire is_rd = ~src_bus_if[i].req_data.rw && ~attr.is_fence && ~attr.amo.amo_valid;

        // Sectors the reply brings back (0: no reply, or one that carries no fill).
        wire [SECT_W-1:0] rsp_sect = is_rd ? ((n_touched != '0) ? n_touched : SECT_W'(SECTORS))
                                   : (attr.amo.amo_valid ? SECT_W'(1) : '0);

        wire [MEM_TAG_W-1:0] out_tag = {src_bus_if[i].req_data.tag.uuid, rsp_sect, SRC_W'(i),
                                        src_bus_if[i].req_data.tag.value};

        assign rs_valid[i]   = src_bus_if[i].req_valid;
        assign rs_payload[i] = REQ_PAYLOAD'({src_bus_if[i].req_data.rw,
                                             src_bus_if[i].req_data.addr,
                                             src_bus_if[i].req_data.data,
                                             src_bus_if[i].req_data.byteen,
                                             src_bus_if[i].req_data.attr,
                                             out_tag});
        assign src_bus_if[i].req_ready = rs_ready[i];
    end

    ///////////////////////////////////////////////////////////////////////////
    // Admission: one push per cycle, round robin over the sources.

    wire [`CLOG2(REQ_DEPTH+1)-1:0] req_size;
    wire req_room = (32'(req_size) < REQ_DEPTH);

    reg [`LOG2UP(NUM_SRCS)-1:0] rr_last_r;
    reg [`LOG2UP(NUM_SRCS)-1:0] push_idx;
    reg                         push_valid;
    always @(*) begin
        push_valid = 1'b0;
        push_idx   = '0;
        for (integer k = NUM_SRCS; k >= 1; --k) begin
            if (rs_valid[(32'(rr_last_r) + k) % NUM_SRCS] && req_room) begin
                push_valid = 1'b1;
                push_idx   = `LOG2UP(NUM_SRCS)'((32'(rr_last_r) + k) % NUM_SRCS);
            end
        end
    end

    for (genvar i = 0; i < NUM_SRCS; ++i) begin : g_ready
        assign rs_ready[i] = push_valid && (push_idx == `LOG2UP(NUM_SRCS)'(i));
    end

    if (NUM_SRCS > 1) begin : g_tma_acc
        mem_bus_attr_t acc_attr;
        assign acc_attr      = mem_bus_attr_t'(src_bus_if[1].req_data.attr);
        assign tma_acc_valid = rs_valid[1] && rs_ready[1];
        assign tma_acc_amo   = acc_attr.amo.amo_valid;
        assign tma_acc_tag   = src_bus_if[1].req_data.tag.value;
        `UNUSED_VAR (acc_attr)
    end else begin : g_tma_acc0
        assign tma_acc_valid = 1'b0;
        assign tma_acc_amo   = 1'b0;
        assign tma_acc_tag   = '0;
    end

    ///////////////////////////////////////////////////////////////////////////
    // Request FIFO.

    wire                   req_pop;
    wire                   req_empty;
    wire [REQ_PAYLOAD-1:0] req_head;

    VX_fifo_queue #(
        .DATAW (REQ_PAYLOAD),
        .DEPTH (REQ_DEPTH)
    ) req_fifo (
        .clk      (clk),
        .reset    (reset),
        .push     (push_valid),
        .pop      (req_pop),
        .data_in  (rs_payload[push_idx]),
        .data_out (req_head),
        .empty    (req_empty),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_full),
        .size     (req_size)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Serialiser: the request head's packet as flits.

    wire                  h_rw;
    wire [LADDR_W-1:0]    h_addr;
    wire [LINE_SIZE*8-1:0] h_data;
    wire [LINE_SIZE-1:0]  h_be;
    wire [MEM_ATTR_WIDTH-1:0] h_attr_bits;
    wire [MEM_TAG_W-1:0]  h_tag;
    assign {h_rw, h_addr, h_data, h_be, h_attr_bits, h_tag} = req_head;
    mem_bus_attr_t h_attr;
    assign h_attr = mem_bus_attr_t'(h_attr_bits);
    `UNUSED_VAR (h_attr)

    wire [SECTORS-1:0] h_touched, h_full;
    for (genvar s = 0; s < SECTORS; ++s) begin : g_hsect
        assign h_touched[s] = (| h_be[s * FLIT +: FLIT]);
        assign h_full[s]    = (& h_be[s * FLIT +: FLIT]);
    end
    wire [SECT_W-1:0] h_nt;
    `POP_COUNT(h_nt, h_touched);
    wire h_amo     = h_attr.amo.amo_valid;
    wire h_wr      = h_rw && ~h_amo;
    wire h_partial = h_wr && ((h_touched & ~h_full) != '0);

    reg [SIDX_W-1:0] h_amo_sect;
    always @(*) begin
        h_amo_sect = '0;
        for (integer s = SECTORS - 1; s >= 0; --s) begin
            if (h_touched[s]) h_amo_sect = SIDX_W'(s);
        end
    end

    wire [CNT_W-1:0] req_head_flits = h_wr ? `MAX(CNT_W'(h_nt) + CNT_W'(h_partial), CNT_W'(1)) : CNT_W'(1);
    wire [HDR_W-1:0] h_hdr = {h_rw, h_addr, h_attr_bits, h_tag, h_touched, h_partial,
                              h_be[h_amo_sect * FLIT +: FLIT]};

    // The sector the k-th data flit of a sector set carries.
    function automatic [SIDX_W-1:0] kth_sector(input [SECTORS-1:0] m, input [CNT_W-1:0] k);
        reg [CNT_W-1:0] c;
        kth_sector = '0;
        c = '0;
        for (integer s = 0; s < SECTORS; ++s) begin
            if (m[s]) begin
                if (c == k) kth_sector = SIDX_W'(s);
                c = c + CNT_W'(1);
            end
        end
    endfunction

    // Every flit of the head packet: data flits of the touched sectors, then
    // the byte mask; an atomic's operand sector.
    wire [SECTORS:0][LINK_W-1:0] req_flit;
    for (genvar k = 0; k <= SECTORS; ++k) begin : g_flit
        wire [FLIT_BITS-1:0] d = h_wr ? ((k < 32'(h_nt)) ? h_data[kth_sector(h_touched, CNT_W'(k)) * FLIT_BITS +: FLIT_BITS]
                                                         : FLIT_BITS'(h_be))
                               : (h_amo ? h_data[h_amo_sect * FLIT_BITS +: FLIT_BITS] : '0);
        assign req_flit[k] = {h_hdr, d};
    end

    reg [CNT_W-1:0] sent_r, sent_n;
    reg [UNITS-1:0] lk_valid;
    reg [UNITS-1:0][CNT_W-1:0] lk_idx;
    reg [UNITS-1:0][LINK_W-1:0] lk_data;

    always @(*) begin
        sent_n   = sent_r;
        lk_valid = '0;
        lk_idx   = '0;
        lk_data  = '0;
        for (integer u = 0; u < UNITS; ++u) begin
            if (~req_empty && (sent_n < req_head_flits)) begin
                lk_valid[u] = 1'b1;
                lk_idx[u]   = sent_n;
                lk_data[u]  = req_flit[sent_n];
                sent_n      = sent_n + CNT_W'(1);
            end
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Deserialiser: the far end of the link rebuilds each packet.

    reg [HDR_W-1:0]       rx_hdr_r;
    reg [LINE_SIZE*8-1:0] rx_data_r;
    reg [LINE_SIZE-1:0]   rx_be_r;

    reg [HDR_W-1:0]       rx_hdr_n;
    reg [LINE_SIZE*8-1:0] rx_data_n;
    reg [LINE_SIZE-1:0]   rx_be_n;

    wire                  rx_rw;
    wire [LADDR_W-1:0]    rx_addr;
    wire [MEM_ATTR_WIDTH-1:0] rx_attr_bits;
    wire [MEM_TAG_W-1:0]  rx_tag;
    wire [SECTORS-1:0]    rx_smask;
    wire                  rx_partial;
    wire [FLIT-1:0]       rx_sbe;
    assign {rx_rw, rx_addr, rx_attr_bits, rx_tag, rx_smask, rx_partial, rx_sbe} = rx_hdr_n;
    mem_bus_attr_t rx_attr;
    assign rx_attr = mem_bus_attr_t'(rx_attr_bits);
    `UNUSED_VAR (rx_attr)

    always @(*) begin
        reg [SECTORS-1:0] sm;
        reg [CNT_W-1:0] nt;
        reg wr, amo;
        `IGNORE_UNUSED_BEGIN
        mem_bus_attr_t at;
        `IGNORE_UNUSED_END
        sm        = '0;
        nt        = '0;
        wr        = 1'b0;
        amo       = 1'b0;
        at        = '0;
        rx_hdr_n  = rx_hdr_r;
        rx_data_n = rx_data_r;
        rx_be_n   = rx_be_r;
        for (integer u = 0; u < UNITS; ++u) begin
            if (lk_valid[u]) begin
                if (lk_idx[u] == '0) begin
                    rx_hdr_n = lk_data[u][FLIT_BITS +: HDR_W];
                end
                sm  = rx_hdr_n[FLIT + 1 +: SECTORS];
                at  = mem_bus_attr_t'(rx_hdr_n[MEM_TAG_W + SECTORS + 1 + FLIT +: MEM_ATTR_WIDTH]);
                amo = at.amo.amo_valid;
                wr  = rx_hdr_n[HDR_W-1] && ~amo;
                nt  = '0;
                for (integer s = 0; s < SECTORS; ++s) begin
                    nt = nt + CNT_W'(sm[s]);
                end
                if (wr && (lk_idx[u] < nt)) begin
                    rx_data_n[kth_sector(sm, lk_idx[u]) * FLIT_BITS +: FLIT_BITS] = lk_data[u][FLIT_BITS-1:0];
                end else if (wr) begin
                    rx_be_n = lk_data[u][LINE_SIZE-1:0];
                end else if (amo) begin
                    rx_data_n[kth_sector(sm, '0) * FLIT_BITS +: FLIT_BITS] = lk_data[u][FLIT_BITS-1:0];
                end
            end
        end
    end

    wire rx_wr  = rx_rw && ~rx_attr.amo.amo_valid;
    reg [LINE_SIZE-1:0] rx_byteen;
    always @(*) begin
        rx_byteen = '0;
        for (integer s = 0; s < SECTORS; ++s) begin
            if (rx_wr && rx_partial) begin
                rx_byteen[s * FLIT +: FLIT] = rx_be_n[s * FLIT +: FLIT];
            end else if (rx_attr.amo.amo_valid) begin
                rx_byteen[s * FLIT +: FLIT] = rx_smask[s] ? rx_sbe : '0;
            end else begin
                rx_byteen[s * FLIT +: FLIT] = {FLIT{rx_smask[s]}};
            end
        end
    end
    wire [REQ_PAYLOAD-1:0] rx_l2_req = {rx_rw, rx_addr, rx_data_n, rx_byteen, rx_attr_bits, rx_tag};

    wire out_buf_ready;

    assign req_pop = ~req_empty && (sent_n >= req_head_flits) && out_buf_ready;

    always @(posedge clk) begin
        if (reset) begin
            sent_r    <= '0;
            rr_last_r <= '0;
        end else begin
            sent_r    <= req_pop ? '0 : sent_n;
            if (push_valid) begin
                rr_last_r <= push_idx;
            end
        end
        rx_hdr_r  <= rx_hdr_n;
        rx_data_r <= rx_data_n;
        rx_be_r   <= rx_be_n;
    end

    ///////////////////////////////////////////////////////////////////////////
    // Output register toward the L2.

    wire                 l2_out_valid;
    wire [REQ_PAYLOAD-1:0] l2_out_data;
    wire                 l2_out_ready;
    wire                 eg_empty;

    VX_elastic_buffer #(
        .DATAW (REQ_PAYLOAD),
        .SIZE  (2)
    ) out_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (req_pop),
        .ready_in  (out_buf_ready),
        .data_in   (rx_l2_req),
        .data_out  (l2_out_data),
        .ready_out (l2_out_ready),
        .valid_out (l2_out_valid)
    );
    assign eg_empty = ~l2_out_valid;

    assign mem_bus_if.req_valid = l2_out_valid;
    assign {mem_bus_if.req_data.rw,
            mem_bus_if.req_data.addr,
            mem_bus_if.req_data.data,
            mem_bus_if.req_data.byteen,
            mem_bus_if.req_data.attr,
            mem_bus_if.req_data.tag} = l2_out_data;
    assign l2_out_ready = mem_bus_if.req_ready;

    ///////////////////////////////////////////////////////////////////////////
    // Ingress: L2 replies after their input register.

    wire                     fill_valid;
    wire [LINE_SIZE*8-1:0]   fill_data;
    wire [MEM_TAG_W-1:0]     fill_tag;
    wire                     fill_pass;
    wire                     ig_empty;

    VX_elastic_buffer #(
        .DATAW (LINE_SIZE * 8 + MEM_TAG_W),
        .SIZE  (2)
    ) in_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (mem_bus_if.rsp_valid),
        .ready_in  (mem_bus_if.rsp_ready),
        .data_in   ({mem_bus_if.rsp_data.data, mem_bus_if.rsp_data.tag}),
        .data_out  ({fill_data, fill_tag}),
        .ready_out (fill_pass),
        .valid_out (fill_valid)
    );
    assign ig_empty = ~fill_valid;

    wire [SECT_W-1:0]        fill_sect = fill_tag[SRC_TAG_WIDTH - UUID_WIDTH + SRC_W +: SECT_W];
    wire [SRC_W-1:0]         fill_src  = fill_tag[SRC_TAG_WIDTH - UUID_WIDTH +: SRC_W];
    wire [SRC_TAG_WIDTH-1:0] fill_stag = {fill_tag[MEM_TAG_W-1 -: UUID_WIDTH], fill_tag[SRC_TAG_WIDTH-UUID_WIDTH-1:0]};

    // Each source's replies leave through a registered buffer, so a pass never
    // waits on its sink combinationally.
    wire [NUM_SRCS-1:0] src_buf_ready;
    wire [NUM_SRCS-1:0] src_buf_valid;
    for (genvar i = 0; i < NUM_SRCS; ++i) begin : g_src_rsp
        VX_elastic_buffer #(
            .DATAW (LINE_SIZE * 8 + SRC_TAG_WIDTH),
            .SIZE  (2)
        ) rsp_buf (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (fill_pass && (fill_src == SRC_W'(i))),
            .ready_in  (src_buf_ready[i]),
            .data_in   ({fill_data, fill_stag}),
            .data_out  ({src_bus_if[i].rsp_data.data, src_bus_if[i].rsp_data.tag}),
            .ready_out (src_bus_if[i].rsp_ready),
            .valid_out (src_bus_if[i].rsp_valid)
        );
        assign src_buf_valid[i] = src_bus_if[i].rsp_valid;
    end
    wire fill_ready = src_buf_ready[fill_src];

    VX_sm_ingress #(
        .SECT_W (SECT_W),
        .UNITS  (ING_UNITS)
    ) ingress (
        .clk     (clk),
        .reset   (reset),
        .valid   (fill_valid),
        .sectors (fill_sect),
        .pass    (fill_pass),
        .ready   (fill_ready)
    );

    assign empty = req_empty && eg_empty && ig_empty && ~(| src_buf_valid);

`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (~reset && push_valid) begin
            `TRACE(3, ("%t: %s push: src=%0d\n", $time, INSTANCE_ID, push_idx))
        end
    end
`endif

endmodule

