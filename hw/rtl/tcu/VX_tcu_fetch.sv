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

// Operand fetch of WGMMA for the four warps of a warpgroup (SimX: tcu_fetch.h).
//
// The unit of fetch is a piece: the 8 chunks of 16 bytes that 8 rows or
// columns of an operand hold in one k-step. An A piece (k, h) is private to a
// block; a B piece (k, j) serves all four. In every layout the chunks of a
// piece lie in eight different 16-byte columns of the shared memory: they
// follow each other at the swizzle's row size (16 bytes without swizzle), and
// the swizzle turns the address bits that this stride leaves out of the column
// number into column bits. A swizzled piece's chunks may lie in eight different
// rows; the read port takes one row per column and returns any piece in one
// access.
//
//   A, per block: two tiles of 4 pieces, one tile per operation under way.
//   B, shared: a ring of B_PIECES pieces, in the order in which they are used.
//
// The four blocks compute in step, so a plain reader is enough. It reads the
// pieces of the operations in the order in which their micro-ops need them,
// each once, and runs into the next operation as far as the ring allows. Only a
// full ring stops it, and the pieces in front of a missing one have then all
// been read: the ring always empties.
//
// Pipeline: pick a piece | its 8 addresses and columns | port. Replies come in
// request order at any latency, are never refused, and are usable in the cycle
// after they arrive.

module VX_tcu_fetch import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter LMEM_LOG   = `VX_CFG_LMEM_LOG_SIZE,
    parameter BLOCK_SIZE = 4,
    parameter B_PIECES   = 16,
    parameter USER_WIDTH = 1,
    parameter ROW_COLS   = 8,                    // 16-byte columns of a row
    parameter ROW_ADDRW  = LMEM_LOG - 4 - `CLOG2(ROW_COLS),
    // {b, each chunk's column, block, buffer}
    parameter TAG_WIDTH  = 1 + 8 * `CLOG2(ROW_COLS) + `CLOG2(BLOCK_SIZE) + `CLOG2(B_PIECES)
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0]         perf_stalls,
    output wire [PERF_CTR_BITS-1:0]         perf_hits,
    output wire [PERF_CTR_BITS-1:0]         perf_reads,
`endif

    // The next operation: one WGMMA of the four warps. start_count: the
    // operations under way, of which there may be two.
    input  wire                             start_valid,
    output wire [1:0]                       start_count,
    input  wire [63:0]                      start_desc_a,
    input  wire [63:0]                      start_desc_b,
    input  wire [LMEM_LOG-1:0]              start_base,     // the CTA's slot
    input  wire [1:0]                       start_cd_nregs,
    input  wire                             start_packed,   // a packed f16 accumulator
    input  wire                             start_esize16,
    input  wire [USER_WIDTH-1:0]            start_user,

    // The oldest operation's next micro-op, the same one in all blocks:
    // k-step k, rows 8h.. of the block's 16, columns 8j + 2q + e. op_fire: it
    // leaves.
    output wire                             op_ready,
    output wire                             op_k,
    output wire [3:0]                       op_j,
    output wire                             op_h,
    output wire                             op_e,
    output wire                             op_last,        // the operation's last one
    output wire [1:0]                       op_cd_nregs,
    output wire                             op_packed,
    output wire [USER_WIDTH-1:0]            op_user,
    // a: word kw of row i at [4i + kw]; b: word kw of column q at [4q + kw]
    output wire [BLOCK_SIZE-1:0][31:0][31:0] op_a,
    output wire [15:0][31:0]                op_b,
    input  wire                             op_fire,

    // Row read port of the shared memory: one row address per column.
    output wire                             mem_req_valid,
    output wire [ROW_COLS-1:0][ROW_ADDRW-1:0] mem_req_row,
    output wire [TAG_WIDTH-1:0]             mem_req_tag,
    input  wire                             mem_req_ready,
    input  wire                             mem_rsp_valid,
    input  wire [ROW_COLS-1:0][127:0]       mem_rsp_data,
    input  wire [TAG_WIDTH-1:0]             mem_rsp_tag
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam CHUNKS   = 8;
    localparam OPS      = 2;                     // one computes, the next one reads
    localparam A_PIECES = 4;                     // per operation: 2 k-steps x 2 halves
    localparam COL_W    = `CLOG2(ROW_COLS);
    localparam BLK_W    = `CLOG2(BLOCK_SIZE);
    localparam BUF_W    = `CLOG2(B_PIECES);
    localparam A_SLOTS  = OPS * A_PIECES;
    localparam A_SLOT_W = `CLOG2(A_SLOTS);
    localparam AW       = 18;                    // byte offsets wrap at 256 KB

    `STATIC_ASSERT (BLOCK_SIZE == 4, ("a warpgroup is 4 warps"))
    `STATIC_ASSERT (ROW_COLS == CHUNKS, ("a row must hold a piece"))
    `STATIC_ASSERT ((1 << BUF_W) == B_PIECES, ("the ring's size must be a power of 2"))
    `STATIC_ASSERT (A_SLOT_W <= BUF_W, ("the tag's buffer field must hold an A buffer"))

    // -----------------------------------------------------------------------
    // The operations under way
    // -----------------------------------------------------------------------

    typedef struct packed {
        logic [63:0]           desc_a;
        logic [63:0]           desc_b;
        logic [LMEM_LOG-1:0]   base;
        logic [1:0]            cd_nregs;
        logic                  packed_d;
        logic [USER_WIDTH-1:0] user;
    } op_t;

    op_t [OPS-1:0] ops;
    logic          head;      // the operation that computes
    logic [1:0]    count;
    logic [1:0]    unread;    // operations with pieces to pick, the youngest ones
    logic [6:0]    ctr;       // the head's next micro-op

    logic [BLOCK_SIZE-1:0][A_SLOTS-1:0]                    a_filled;
    logic [BLOCK_SIZE-1:0][A_SLOTS-1:0][CHUNKS-1:0][127:0] a_data;

    logic [B_PIECES-1:0]                    b_filled;
    logic [B_PIECES-1:0][CHUNKS-1:0][127:0] b_data;
    logic [BUF_W-1:0]                       b_head;   // the piece in use
    logic [BUF_W:0]                         b_count;

    // log2 of an operation's 8-column groups
    function automatic logic [2:0] lg_groups(input logic [1:0] cd_nregs, input logic packed_d);
        return 3'd1 + 3'(cd_nregs) + 3'(packed_d);
    endfunction

    // The operation computed is op, the one read rd.
    wire op_t  op      = ops[head];
    wire [2:0] op_lg_g = lg_groups(op.cd_nregs, op.packed_d);
    `UNUSED_VAR (op)

    // Micro-ops: k-step by k-step, in it one group of columns after the other,
    // and in a group the two row halves h and the two column parities e, so a B
    // piece is used in four cycles in a row. A packed accumulator holds both
    // parities in a register, whose halves e are written in turn after h.
    assign op_k     = 1'(ctr[6:2] >> op_lg_g);
    assign op_j     = 4'(ctr[6:2] & ((5'd1 << op_lg_g) - 5'd1));
    assign op_h     = op.packed_d ? ctr[0] : ctr[1];
    assign op_e     = op.packed_d ? ctr[1] : ctr[0];
    assign op_last  = (ctr == 7'((8'd8 << op_lg_g) - 8'd1));
    assign op_cd_nregs = op.cd_nregs;
    assign op_packed = op.packed_d;
    assign op_user  = op.user;

    wire start_slot = head ^ count[0];
    wire op_done    = op_fire && op_last;
    wire b_pop      = op_fire && (ctr[1:0] == 2'd3);
    assign start_count = count;

    // -----------------------------------------------------------------------
    // Pick the next piece. A k-step's pieces in order of need: the four blocks'
    // first halves of A and the first B piece, their second halves, the other
    // B pieces.
    // -----------------------------------------------------------------------

    // The piece whose addresses are computed.
    typedef struct packed {
        logic                is_b;
        logic [BLK_W-1:0]    block;
        logic [BUF_W-1:0]    slot;
        logic [63:0]         desc;
        logic [LMEM_LOG-1:0] base;
        logic [3:0]          group;   // which 8 rows or columns
        logic                kstep;
    } piece_t;

    logic       s1_valid;
    piece_t     s1;
    wire        s1_free;

    logic       pick_k;
    logic [4:0] pick_n;

    wire        rd_slot  = head ^ count[0] ^ unread[0];
    wire op_t   rd       = ops[rd_slot];
    `UNUSED_VAR (rd)
    wire [4:0]  rd_n_last = 5'd7 + (5'd1 << lg_groups(rd.cd_nregs, rd.packed_d));

    wire        pick_h   = (pick_n > 5'd4);
    wire        pick_b   = (pick_n == 5'd4) || (pick_n > 5'd8);
    wire [3:0]  pick_j   = pick_h ? 4'(pick_n - 5'd8) : 4'd0;
    wire [BLK_W-1:0] pick_blk = pick_h ? BLK_W'(pick_n - 5'd5) : BLK_W'(pick_n);
    wire        b_full   = (b_count == (BUF_W+1)'(B_PIECES));
    wire        pick     = s1_free && (unread != 0) && ~(pick_b && b_full);
    wire        pick_n_last = (pick_n == rd_n_last);
    wire        read_done = pick && pick_n_last && pick_k;
    wire [BUF_W-1:0] b_tail = b_head + BUF_W'(b_count);

    always @(posedge clk) begin
        if (reset) begin
            s1_valid <= 1'b0;
        end else if (s1_free) begin
            s1_valid <= pick;
        end
        if (s1_free) begin
            s1.is_b  <= pick_b;
            s1.block <= pick_b ? '0 : pick_blk;
            s1.slot  <= pick_b ? b_tail : BUF_W'({rd_slot, pick_k, pick_h});
            s1.desc  <= pick_b ? rd.desc_b : rd.desc_a;
            s1.base  <= rd.base;
            s1.group <= pick_b ? pick_j : 4'({pick_blk, pick_h});
            s1.kstep <= pick_k;
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            head    <= 1'b0;
            count   <= '0;
            unread  <= '0;
            ctr     <= '0;
            pick_k  <= 1'b0;
            pick_n  <= '0;
            b_head  <= '0;
            b_count <= '0;
        end else begin
            head    <= head ^ op_done;
            count   <= count + 2'(start_valid) - 2'(op_done);
            unread  <= unread + 2'(start_valid) - 2'(read_done);
            if (op_fire) begin
                ctr <= op_last ? '0 : (ctr + 7'd1);
            end
            if (pick) begin
                pick_n <= pick_n_last ? '0 : (pick_n + 5'd1);
                pick_k <= pick_k ^ pick_n_last;
            end
            b_head  <= b_head + BUF_W'(b_pop);
            b_count <= b_count + (BUF_W+1)'(pick && pick_b) - (BUF_W+1)'(b_pop);
        end
        if (start_valid) begin
            ops[start_slot] <= '{
                desc_a:   start_desc_a,
                desc_b:   start_desc_b,
                base:     start_base,
                cd_nregs: start_cd_nregs,
                packed_d: start_packed,
                user:     start_user
            };
        end
    end

    // -----------------------------------------------------------------------
    // Addresses: VX_tcu_smem_addr's for the 8 chunks of the piece. They share
    // both products and differ by whole swizzle rows before the swizzle.
    // -----------------------------------------------------------------------

    wire [AW-1:0] d_start  = {s1.desc[13:0], 4'b0};
    wire [13:0]   d_lbo    = s1.desc[29:16];
    wire [13:0]   d_sbo    = s1.desc[45:32];
    wire          d_mn     = s1.desc[52];
    wire [1:0]    d_layout = s1.desc[63:62];
    `UNUSED_VAR (s1.desc)

    // log2 of the 16-byte chunks per swizzle row.
    wire [1:0] lg_w     = (d_layout == 2'd0) ? 2'd0 : (2'd0 - d_layout);
    wire       swizzled = (d_layout != 2'd0);
    wire [2:0] sw_mask  = 3'((4'd1 << lg_w) - 4'd1);

    logic [3:0] sbo_mul, lbo_mul;
    logic [2:0] atom;                 // chunk along the swizzle row
    always_comb begin
        if (~d_mn) begin
            sbo_mul = s1.group;
            lbo_mul = swizzled ? 4'd0 : {3'b0, s1.kstep};
            atom    = {2'b0, swizzled && s1.kstep};
        end else if (swizzled) begin
            sbo_mul = {3'b0, s1.kstep};
            lbo_mul = s1.group >> lg_w;
            atom    = s1.group[2:0] & sw_mask;
        end else begin
            sbo_mul = s1.group;
            lbo_mul = {3'b0, s1.kstep};
            atom    = 3'd0;
        end
    end

    wire [AW-1:0] sbo_off = AW'({d_sbo * 14'(sbo_mul), 4'b0});
    wire [AW-1:0] lbo_off = AW'({d_lbo * 14'(lbo_mul), 4'b0});
    wire [AW-1:0] first   = d_start + sbo_off + lbo_off + AW'({atom, 4'b0});

    wire [CHUNKS-1:0][COL_W-1:0]     chunk_col;
    wire [CHUNKS-1:0][ROW_ADDRW-1:0] chunk_row;
    for (genvar c = 0; c < CHUNKS; ++c) begin : g_chunk
        wire [AW-1:0]       rel    = first + (AW'(c) << (4 + 3'(lg_w)));
        wire [AW-1:0]       rel_sw = rel ^ (AW'(rel[9:7] & sw_mask) << 4);
        wire [LMEM_LOG-1:0] addr   = s1.base + LMEM_LOG'(rel_sw);
        `UNUSED_VAR (rel_sw)
        `UNUSED_VAR (addr)
        assign chunk_col[c] = addr[4 +: COL_W];
        assign chunk_row[c] = addr[4 + COL_W +: ROW_ADDRW];
    end

    logic [ROW_COLS-1:0][ROW_ADDRW-1:0] req_row;
    always_comb begin
        req_row = '0;
        for (integer c = 0; c < CHUNKS; ++c) begin
            req_row[chunk_col[c]] = chunk_row[c];
        end
    end

    wire   req_ready;
    assign s1_free = ~s1_valid || req_ready;

    VX_elastic_buffer #(
        .DATAW   (ROW_COLS * ROW_ADDRW + TAG_WIDTH),
        .SIZE    (2),
        .OUT_REG (1)
    ) req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (s1_valid),
        .ready_in  (req_ready),
        .data_in   ({req_row, s1.is_b, chunk_col, s1.block, s1.slot}),
        .data_out  ({mem_req_row, mem_req_tag}),
        .ready_out (mem_req_ready),
        .valid_out (mem_req_valid)
    );

    // -----------------------------------------------------------------------
    // Replies
    // -----------------------------------------------------------------------

    wire                         rsp_is_b;
    wire [CHUNKS-1:0][COL_W-1:0] rsp_col;
    wire [BLK_W-1:0]             rsp_block;
    wire [BUF_W-1:0]             rsp_slot;
    assign {rsp_is_b, rsp_col, rsp_block, rsp_slot} = mem_rsp_tag;

    wire [CHUNKS-1:0][127:0] rsp_chunk;
    for (genvar c = 0; c < CHUNKS; ++c) begin : g_rsp
        assign rsp_chunk[c] = mem_rsp_data[rsp_col[c]];
    end

    always @(posedge clk) begin
        if (mem_rsp_valid && rsp_is_b) begin
            b_data[rsp_slot] <= rsp_chunk;
        end
        if (mem_rsp_valid && ~rsp_is_b) begin
            a_data[rsp_block][rsp_slot[A_SLOT_W-1:0]] <= rsp_chunk;
        end
    end

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_a_filled
        for (genvar s = 0; s < A_SLOTS; ++s) begin : g_slot
            always @(posedge clk) begin
                if (reset || (start_valid && (start_slot == 1'(s / A_PIECES)))) begin
                    a_filled[b][s] <= 1'b0;
                end else if (mem_rsp_valid && ~rsp_is_b
                          && (rsp_block == BLK_W'(b)) && (rsp_slot == BUF_W'(s))) begin
                    a_filled[b][s] <= 1'b1;
                end
            end
        end
    end

    for (genvar i = 0; i < B_PIECES; ++i) begin : g_b_filled
        always @(posedge clk) begin
            if (reset || (pick && pick_b && (b_tail == BUF_W'(i)))) begin
                b_filled[i] <= 1'b0;
            end else if (mem_rsp_valid && rsp_is_b && (rsp_slot == BUF_W'(i))) begin
                b_filled[i] <= 1'b1;
            end
        end
    end

    // -----------------------------------------------------------------------
    // Operands
    // -----------------------------------------------------------------------

    wire [A_SLOT_W-1:0] a_slot = {head, op_k, op_h};
    wire op_valid = (count != 0);

    wire [BLOCK_SIZE-1:0] a_filled_w;
    wire a_ok = &a_filled_w;
    wire b_ok = (b_count != 0) && b_filled[b_head];
    assign op_ready = op_valid && a_ok && b_ok;

    // Word kw of line i of a piece. K-major: chunk i is the line. MN-major
    // (16-bit): chunk 2kw + x holds half x of word kw of the 8 lines.
    function automatic logic [31:0] word(input logic [CHUNKS-1:0][127:0] piece, input logic mn,
                                         input logic [2:0] i, input logic [1:0] kw);
        return mn ? {piece[{kw, 1'b1}][16 * i +: 16], piece[{kw, 1'b0}][16 * i +: 16]}
                  : piece[i][32 * kw +: 32];
    endfunction

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_op_a
        assign a_filled_w[b] = a_filled[b][a_slot];
        wire [CHUNKS-1:0][127:0] piece = a_data[b][a_slot];
        for (genvar i = 0; i < 8; ++i) begin : g_line
            for (genvar kw = 0; kw < 4; ++kw) begin : g_word
                assign op_a[b][4 * i + kw] = word(piece, op.desc_a[52], 3'(i), 2'(kw));
            end
        end
    end

    wire [CHUNKS-1:0][127:0] b_piece = b_data[b_head];
    for (genvar q = 0; q < 4; ++q) begin : g_op_b
        for (genvar kw = 0; kw < 4; ++kw) begin : g_word
            assign op_b[4 * q + kw] = word(b_piece, op.desc_b[52], {2'(q), op_e}, 2'(kw));
        end
    end

    // -----------------------------------------------------------------------
    // Performance counters
    // -----------------------------------------------------------------------

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] stalls_r, hits_r, reads_r;
    always @(posedge clk) begin
        if (reset) begin
            stalls_r <= '0;
            hits_r   <= '0;
            reads_r  <= '0;
        end else begin
            stalls_r <= stalls_r + PERF_CTR_BITS'(op_valid && ~a_ok) + PERF_CTR_BITS'(op_valid && ~b_ok);
            hits_r   <= hits_r + PERF_CTR_BITS'(op_valid && b_ok);
            reads_r  <= reads_r + PERF_CTR_BITS'(s1_valid && req_ready);
        end
    end
    assign perf_stalls = stalls_r;
    assign perf_hits   = hits_r;
    assign perf_reads  = reads_r;
`endif

`ifdef SIMULATION
    `RUNTIME_ASSERT (~start_valid || (count != 2'(OPS)),
        ("%t: %s: no room for an operation", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~op_fire || op_ready,
        ("%t: %s: a micro-op left without its operands", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~start_valid || (start_base[3:0] == 4'b0),
        ("%t: wgmma operand base must be 16-byte aligned (slot base=0x%0h)", $time, start_base))
    for (genvar i = 0; i < 2; ++i) begin : g_desc
        wire [63:0] desc = i ? start_desc_b : start_desc_a;
        `RUNTIME_ASSERT (~start_valid || (desc[51:49] == 3'b0),
            ("%t: wgmma descriptor base offset must be 0 (desc=0x%0h)", $time, desc))
        `RUNTIME_ASSERT (~start_valid || ((desc[15:14] == 2'b0) && (desc[31:30] == 2'b0)
                                       && (desc[48:46] == 3'b0) && (desc[61:53] == 9'b0)),
            ("%t: wgmma descriptor reserved bits must be 0 (desc=0x%0h)", $time, desc))
        `RUNTIME_ASSERT (~start_valid || ~desc[52] || start_esize16,
            ("%t: wgmma MN-major needs a 16-bit type (desc=0x%0h)", $time, desc))
    end
    logic [ROW_COLS-1:0] cols_used;
    always_comb begin
        cols_used = '0;
        for (integer c = 0; c < CHUNKS; ++c) begin
            cols_used[chunk_col[c]] = 1'b1;
        end
    end
    `RUNTIME_ASSERT (~s1_valid || (&cols_used),
        ("%t: %s: two chunks of a piece share a column of the shared memory", $time, INSTANCE_ID))
`else
    `UNUSED_VAR (start_esize16)
`endif

endmodule
