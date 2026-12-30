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

// One slice's ends of the links between partitions. Requests whose home is
// elsewhere go out as the slice forwards them, and those of other partitions
// go to the slice's second input; its replies for other partitions go out, and
// theirs go to the crossbar's side of the slice. Which link a packet takes is
// VX_part_pkg's to say.
//
// sim/simx/mem/part_link.h is this design in C++, cycle for cycle.
module VX_part_port import VX_gpu_pkg::*, VX_noc_pkg::*, VX_part_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    input  wire                          clk,
    input  wire                          reset,
    input  wire [NOC_PART_WIDTH-1:0]     part,

    // The slice's ports of the same names.
    input  wire                          fwd_valid,
    input  wire                          fwd_head,
    input  wire                          fwd_tail,
    input  noc_req_flit_t                fwd,
    output wire                          fwd_ready,

    output wire                          req_valid,
    output wire                          req_head,
    output wire                          req_tail,
    output noc_req_flit_t                req,
    input  wire                          req_ready,

    input  wire                          rsp_valid,
    input  noc_rsp_flit_t                rsp,
    output wire                          rsp_ready,

    output wire                          lrsp_valid,
    output noc_rsp_flit_t                lrsp,
    input  wire                          lrsp_ready,

    output part_wires_t [PART_LINKS-1:0] link_out,
    input  part_wires_t [PART_LINKS-1:0] link_in

`ifdef PERF_ENABLE
    ,
    output part_perf_t                   perf
`endif
);
    localparam L = PART_LINKS;

    `STATIC_ASSERT(`IS_POW2(NOC_PARTITIONS), ("the partition count is a power of two"))
    `STATIC_ASSERT(`IS_POW2(PART_REQ_CREDITS) && (PART_REQ_CREDITS >= PART_REQ_MAX_LEN), ("%0d credits hold no request of %0d flits", PART_REQ_CREDITS, PART_REQ_MAX_LEN))
    `STATIC_ASSERT(`IS_POW2(PART_RSP_CREDITS) && (PART_RSP_CREDITS >= PART_RSP_BLOCKS), ("%0d credits hold no reply of %0d flits", PART_RSP_CREDITS, PART_RSP_BLOCKS))
    `STATIC_ASSERT((PART_REQ_SER % PART_REQ_CLK_MUL == 0) && (PART_REQ_STAGES % PART_REQ_CLK_MUL == 0), ("a request flit and the wires must take whole core cycles"))
    `STATIC_ASSERT((PART_RSP_SER % PART_RSP_CLK_MUL == 0) && (PART_RSP_STAGES % PART_RSP_CLK_MUL == 0), ("a reply flit and the wires must take whole core cycles"))

    ///////////////////////////////////////////////////////////////////////////
    // Out

    wire [L-1:0] fwd_to, rsp_to, fwd_taken, piece_taken;
    for (genvar k = 0; k < L; ++k) begin : g_to
        assign fwd_to[k] = fwd_valid && (part_link_of(part, fwd.hdr.dst.part) == PART_LINK_WIDTH'(k));
        assign rsp_to[k] = rsp_valid && (part_link_of(part, rsp.hdr.dst.part) == PART_LINK_WIDTH'(k));
    end
    assign fwd_ready = (| fwd_taken);

    `RUNTIME_ASSERT(~fwd_valid || (fwd.hdr.dst.part != part), ("%t: *** %s: a request that belongs here was sent away", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~rsp_valid || (rsp.hdr.dst.part != part), ("%t: *** %s: a reply to this partition was sent away", $time, INSTANCE_ID))

    // A narrow link carries the blocks that the reply has, one after the other.
    part_rsp_flit_t piece;
    wire piece_head, piece_tail;
    `ifdef SIMULATION
    assign piece.trace = rsp.trace;
    `endif
    assign piece.hdr = rsp.hdr;
    if (PART_RSP_BLOCKS > 1) begin : g_cut
        localparam S = NOC_SECTORS / PART_RSP_BLOCKS;
        reg                        cutting_r;
        reg [PART_RSP_BLOCKS-1:0]  uncut_r;
        wire [PART_RSP_BLOCKS-1:0] present, blocks, first, rest;
        for (genvar b = 0; b < PART_RSP_BLOCKS; ++b) begin : g_blocks
            assign present[b] = (rsp.hdr.op inside {NOC_DATA, NOC_PUSH}) && (| rsp.hdr.smask[b*S +: S]);
        end
        assign blocks = cutting_r ? uncut_r : present;
        assign first  = blocks & (~blocks + 1'b1);
        assign rest   = blocks & ~first;

        wire [PART_RSP_BLOCKS-1:0][PART_RSP_BITS-1:0] line = rsp.data;
        VX_onehot_mux #(
            .DATAW (PART_RSP_BITS),
            .N     (PART_RSP_BLOCKS)
        ) mux (
            .data_in  (line),
            .sel_in   (first),
            .data_out (piece.data)
        );

        assign piece_head = ~cutting_r;
        assign piece_tail = (rest == '0);
        always @(posedge clk) begin
            if (reset) begin
                cutting_r <= 1'b0;
            end else if (| piece_taken) begin
                cutting_r <= ~piece_tail;
            end
            if (| piece_taken) begin
                uncut_r <= rest;
            end
        end
    end else begin : g_whole
        assign piece_head = 1'b1;
        assign piece_tail = 1'b1;
        assign piece.data = rsp.data;
    end
    assign rsp_ready = (| piece_taken) && piece_tail;

    ///////////////////////////////////////////////////////////////////////////
    // Both ends of each link

    wire [L-1:0] req_in_valid, req_in_head, req_in_tail, req_in_ready;
    wire [L-1:0] rsp_in_valid, rsp_in_head, rsp_in_tail, rsp_in_ready;
    noc_req_flit_t [L-1:0]  req_in;
    part_rsp_flit_t [L-1:0] rsp_in;

    for (genvar k = 0; k < L; ++k) begin : g_links
        VX_link_tx #(
            .INSTANCE_ID ($sformatf("%s-req-tx%0d", INSTANCE_ID, k)),
            .DATAW       ($bits(noc_req_flit_t)),
            .SER         (PART_REQ_SER),
            .CLK_DIV     (PART_REQ_CLK_DIV),
            .CLK_MUL     (PART_REQ_CLK_MUL),
            .CREDITS     (16'(PART_REQ_CREDITS)),
            .MAX_LEN     (16'(PART_REQ_MAX_LEN))
        ) req_tx (
            .clk         (clk),
            .reset       (reset),
            .in_valid    (fwd_to[k]),
            .in_head     (fwd_head),
            .in_tail     (fwd_tail),
            .in_data     (fwd),
            .in_ready    (fwd_taken[k]),
            `UNUSED_PIN  (empty),
            .link_valid  (link_out[k].req.valid),
            .link_class  (link_out[k].req.cls),
            .link_head   (link_out[k].req.head),
            .link_tail   (link_out[k].req.tail),
            .link_data   (link_out[k].req.data),
            .link_credit (link_in[k].req_credit)
        );

        VX_link_tx #(
            .INSTANCE_ID ($sformatf("%s-rsp-tx%0d", INSTANCE_ID, k)),
            .DATAW       ($bits(part_rsp_flit_t)),
            .SER         (PART_RSP_SER),
            .CLK_DIV     (PART_RSP_CLK_DIV),
            .CLK_MUL     (PART_RSP_CLK_MUL),
            .CREDITS     (16'(PART_RSP_CREDITS)),
            .MAX_LEN     (16'(PART_RSP_BLOCKS))
        ) rsp_tx (
            .clk         (clk),
            .reset       (reset),
            .in_valid    (rsp_to[k]),
            .in_head     (piece_head),
            .in_tail     (piece_tail),
            .in_data     (piece),
            .in_ready    (piece_taken[k]),
            `UNUSED_PIN  (empty),
            .link_valid  (link_out[k].rsp.valid),
            .link_class  (link_out[k].rsp.cls),
            .link_head   (link_out[k].rsp.head),
            .link_tail   (link_out[k].rsp.tail),
            .link_data   (link_out[k].rsp.data),
            .link_credit (link_in[k].rsp_credit)
        );

        VX_link_rx #(
            .INSTANCE_ID ($sformatf("%s-req-rx%0d", INSTANCE_ID, k)),
            .DATAW       ($bits(noc_req_flit_t)),
            .SER         (PART_REQ_SER),
            .CLK_DIV     (PART_REQ_CLK_DIV),
            .CLK_MUL     (PART_REQ_CLK_MUL),
            .CREDITS     (16'(PART_REQ_CREDITS))
        ) req_rx (
            .clk         (clk),
            .reset       (reset),
            .link_valid  (link_in[k].req.valid),
            .link_class  (link_in[k].req.cls),
            .link_head   (link_in[k].req.head),
            .link_tail   (link_in[k].req.tail),
            .link_data   (link_in[k].req.data),
            .link_credit (link_out[k].req_credit),
            .out_valid   (req_in_valid[k]),
            .out_head    (req_in_head[k]),
            .out_tail    (req_in_tail[k]),
            .out_data    (req_in[k]),
            .out_ready   (req_in_ready[k])
        );

        VX_link_rx #(
            .INSTANCE_ID ($sformatf("%s-rsp-rx%0d", INSTANCE_ID, k)),
            .DATAW       ($bits(part_rsp_flit_t)),
            .SER         (PART_RSP_SER),
            .CLK_DIV     (PART_RSP_CLK_DIV),
            .CLK_MUL     (PART_RSP_CLK_MUL),
            .CREDITS     (16'(PART_RSP_CREDITS))
        ) rsp_rx (
            .clk         (clk),
            .reset       (reset),
            .link_valid  (link_in[k].rsp.valid),
            .link_class  (link_in[k].rsp.cls),
            .link_head   (link_in[k].rsp.head),
            .link_tail   (link_in[k].rsp.tail),
            .link_data   (link_in[k].rsp.data),
            .link_credit (link_out[k].rsp_credit),
            .out_valid   (rsp_in_valid[k]),
            .out_head    (rsp_in_head[k]),
            .out_tail    (rsp_in_tail[k]),
            .out_data    (rsp_in[k]),
            .out_ready   (rsp_in_ready[k])
        );
    end

    ///////////////////////////////////////////////////////////////////////////
    // In

    wire [L-1:0][$bits(noc_req_flit_t):0] req_in_bits;
    for (genvar k = 0; k < L; ++k) begin : g_req_bits
        assign req_in_bits[k] = {req_in_head[k], req_in[k]};
    end

    wire           next_valid, next_head, next_tail;
    noc_req_flit_t next;
    reg            req_valid_r, req_head_r, req_tail_r;
    noc_req_flit_t req_r;
    wire           req_free = ~req_valid_r || req_ready;

    VX_part_merge #(
        .DATAW  ($bits(noc_req_flit_t) + 1),
        .INPUTS (L)
    ) req_merge (
        .clk       (clk),
        .reset     (reset),
        .in_valid  (req_in_valid),
        .in_tail   (req_in_tail),
        .in_data   (req_in_bits),
        .in_ready  (req_in_ready),
        .out_valid (next_valid),
        .out_tail  (next_tail),
        .out_data  ({next_head, next}),
        .out_ready (req_free)
    );

    // The slice decodes in front of its input register, so its requests come
    // from a register.
    always @(posedge clk) begin
        if (reset) begin
            req_valid_r <= 1'b0;
        end else if (req_free) begin
            req_valid_r <= next_valid;
        end
        if (req_free) begin
            req_head_r <= next_head;
            req_tail_r <= next_tail;
            req_r      <= next;
        end
    end
    assign req_valid = req_valid_r;
    assign req_head  = req_head_r;
    assign req_tail  = req_tail_r;
    assign req       = req_r;

    wire            part_valid, part_tail, part_ready;
    part_rsp_flit_t part_in;

    VX_part_merge #(
        .DATAW  ($bits(part_rsp_flit_t)),
        .INPUTS (L)
    ) rsp_merge (
        .clk       (clk),
        .reset     (reset),
        .in_valid  (rsp_in_valid),
        .in_tail   (rsp_in_tail),
        .in_data   (rsp_in),
        .in_ready  (rsp_in_ready),
        .out_valid (part_valid),
        .out_tail  (part_tail),
        .out_data  (part_in),
        .out_ready (part_ready)
    );

    if (PART_RSP_BLOCKS > 1) begin : g_join
        localparam S = NOC_SECTORS / PART_RSP_BLOCKS;
        reg                        joined_r, open_r;
        reg [PART_RSP_BLOCKS-1:0]  unjoined_r;
        noc_rsp_flit_t             line_r;
        wire [PART_RSP_BLOCKS-1:0] present, blocks, first;
        for (genvar b = 0; b < PART_RSP_BLOCKS; ++b) begin : g_blocks
            assign present[b] = (| part_in.hdr.smask[b*S +: S]);
        end
        assign blocks     = open_r ? unjoined_r : present;
        assign first      = blocks & (~blocks + 1'b1);
        assign part_ready = ~joined_r || lrsp_ready;

        always @(posedge clk) begin
            if (reset) begin
                joined_r <= 1'b0;
                open_r   <= 1'b0;
            end else if (part_valid && part_ready) begin
                joined_r <= part_tail;
                open_r   <= ~part_tail;
            end else if (lrsp_ready) begin
                joined_r <= 1'b0;
            end
            if (part_valid && part_ready) begin
                `ifdef SIMULATION
                line_r.trace <= part_in.trace;
                `endif
                line_r.hdr   <= part_in.hdr;
                unjoined_r   <= blocks & ~first;
            end
        end
        for (genvar b = 0; b < PART_RSP_BLOCKS; ++b) begin : g_line
            always @(posedge clk) begin
                if (part_valid && part_ready && first[b]) begin
                    line_r.data[b * PART_RSP_BITS +: PART_RSP_BITS] <= part_in.data;
                end
            end
        end
        assign lrsp_valid = joined_r;
        assign lrsp       = line_r;
    end else begin : g_pass
        `UNUSED_VAR (part_tail)
        assign lrsp_valid = part_valid;
        assign lrsp       = part_in;
        assign part_ready = lrsp_ready;
    end
    `UNUSED_VAR (rsp_in_head)

    ///////////////////////////////////////////////////////////////////////////

`ifdef PERF_ENABLE
    localparam BYTES_WIDTH = `CLOG2(NOC_LINE_SIZE + 1);

    wire fwd_data = noc_has_payload(fwd.hdr.op) ? (fwd.hdr.smask != '0) : (fwd.hdr.op == NOC_RD_PUSH);
    wire rsp_data = rsp.hdr.op inside {NOC_DATA, NOC_PUSH};
    wire [BYTES_WIDTH-1:0] fwd_bytes = fwd_data ? BYTES_WIDTH'(NOC_SECTOR_SIZE) : '0;
    wire [BYTES_WIDTH-1:0] rsp_bytes = rsp_data ? (BYTES_WIDTH'(noc_sectors_of(rsp.hdr.smask)) * BYTES_WIDTH'(NOC_SECTOR_SIZE)) : '0;

    for (genvar k = 0; k < L; ++k) begin : g_link_perf
        part_link_perf_t perf_r;
        always @(posedge clk) begin
            if (reset) begin
                perf_r <= '0;
            end else begin
                perf_r.req.flits <= perf_r.req.flits + PERF_CTR_BITS'(fwd_taken[k]);
                perf_r.req.waits <= perf_r.req.waits + PERF_CTR_BITS'(fwd_to[k] && ~fwd_taken[k]);
                perf_r.req.bytes <= perf_r.req.bytes + PERF_CTR_BITS'(fwd_taken[k] ? fwd_bytes : '0);
                perf_r.rsp.flits <= perf_r.rsp.flits + PERF_CTR_BITS'(piece_taken[k]);
                perf_r.rsp.waits <= perf_r.rsp.waits + PERF_CTR_BITS'(rsp_to[k] && ~piece_taken[k]);
                perf_r.rsp.bytes <= perf_r.rsp.bytes + PERF_CTR_BITS'((piece_taken[k] && piece_tail) ? rsp_bytes : '0);
            end
        end
        assign perf.links[k] = perf_r;
    end

    for (genvar r = 0; r < NOC_PARTITIONS; ++r) begin : g_requesters
        for (genvar h = 0; h < NOC_PARTITIONS; ++h) begin : g_homes
            wire request = fwd_valid && fwd_ready && (fwd.hdr.rqst.part == NOC_PART_WIDTH'(r)) && (fwd.hdr.home.part == NOC_PART_WIDTH'(h));
            wire reply   = rsp_valid && rsp_ready && (rsp.hdr.dst.part == NOC_PART_WIDTH'(r)) && (part == NOC_PART_WIDTH'(h));
            part_flow_t flow_r;
            always @(posedge clk) begin
                if (reset) begin
                    flow_r <= '0;
                end else begin
                    flow_r.requests      <= flow_r.requests + PERF_CTR_BITS'(request && fwd_tail);
                    flow_r.request_bytes <= flow_r.request_bytes + PERF_CTR_BITS'(request ? fwd_bytes : '0);
                    flow_r.replies       <= flow_r.replies + PERF_CTR_BITS'(reply);
                    flow_r.reply_bytes   <= flow_r.reply_bytes + PERF_CTR_BITS'(reply ? rsp_bytes : '0);
                end
            end
            assign perf.flows[r][h] = flow_r;
        end
    end
`endif

endmodule
