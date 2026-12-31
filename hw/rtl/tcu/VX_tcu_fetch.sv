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
// block; a B piece (k, j) serves the whole warpgroup. In every layout the
// chunks of a piece lie in eight different 16-byte columns of the shared
// memory: they follow each other at the swizzle's row size (16 bytes without
// swizzle), and the swizzle turns the address bits that this stride leaves out
// of the column number into column bits. A swizzled piece's chunks may lie in
// eight different rows; the read port takes one row per column and returns any
// piece in one access.
//
//   A, per block: A_TILES tiles of 4 pieces, filled in order.
//   B, shared: B_PIECES pieces keyed by warpgroup, instruction number, k and
//      j. A piece stays until every block has used it. Each block has a walker
//      that runs ahead of its micro-ops and allocates the pieces it does not
//      find: the leading warp's walker fetches, the others' find.
//
// A warpgroup whose warps are under way reads every piece once, in step or not:
// a leading warp waits for the slots until the last one has used them. It must
// not wait for a warp that has not come, which may need something the leading
// one does first. A block stuck on a missing piece may therefore replace
//   - a piece that it has still to use itself, which it cannot reach, and
//   - a piece that only waits for warps not under way: a warp is under way with
//     its instruction open in its block or a micro-op between issue and its
//     block, unless another warpgroup's stuck instruction stands in that block.
// The first rule serves a late warp and warpgroups that cross, the second one a
// leading warp. A piece read for a stuck block stays until that block has used
// it, so every replacement ends in an executed micro-op. A late warp reads again
// what was replaced; a free slot goes to the warpgroup's last warp first, so it
// catches up and from then on every piece is read once again.
//
// Pipeline: pick a piece | its 8 addresses and columns | port. Replies come in
// request order at any latency, are never refused, and are usable in the cycle
// after they arrive.

module VX_tcu_fetch import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter LMEM_LOG   = `VX_CFG_LMEM_LOG_SIZE,
    parameter BLOCK_SIZE = 4,
    parameter A_TILES    = 2,
    parameter B_PIECES   = 16,
    parameter ROW_COLS   = 8,                    // 16-byte columns of a row
    parameter ROW_ADDRW  = LMEM_LOG - 4 - `CLOG2(ROW_COLS),
    // {b, each chunk's column, block, buffer}
    parameter TAG_WIDTH  = 1 + 8 * `CLOG2(ROW_COLS) + `CLOG2(BLOCK_SIZE) + `CLOG2(B_PIECES)
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0]                 perf_stalls,
    output wire [PERF_CTR_BITS-1:0]                 perf_hits,
    output wire [PERF_CTR_BITS-1:0]                 perf_reads,
`endif

    // A CTA starts on this warp.
    input  wire                                     start_valid,
    input  wire [NW_WIDTH-1:0]                      start_wid,

    // The warps with a tensor micro-op between issue and their block.
    input  wire [`VX_CFG_NUM_WARPS-1:0]             coming,

    // The WGMMA micro-op at each block's input. A block's first micro-op
    // opens the instruction and waits; op_fire: the micro-op leaves.
    input  wire [BLOCK_SIZE-1:0]                    op_valid,
    input  wire [BLOCK_SIZE-1:0]                    op_first,
    input  wire [BLOCK_SIZE-1:0][NW_WIDTH-1:0]      op_wid,
    input  wire [BLOCK_SIZE-1:0][3:0]               op_step_m,
    input  wire [BLOCK_SIZE-1:0][4:0]               op_step_n,
    input  wire [BLOCK_SIZE-1:0][3:0]               op_step_k,
    input  wire [BLOCK_SIZE-1:0][1:0]               op_cd_nregs,
    input  wire [BLOCK_SIZE-1:0]                    op_packed,   // a packed f16 accumulator
    input  wire [BLOCK_SIZE-1:0]                    op_esize16,
    input  wire [BLOCK_SIZE-1:0][63:0]              op_desc_a,
    input  wire [BLOCK_SIZE-1:0][63:0]              op_desc_b,
    input  wire [BLOCK_SIZE-1:0][LMEM_LOG-1:0]      op_slot_base,
    input  wire [BLOCK_SIZE-1:0]                    op_fire,
    output wire [BLOCK_SIZE-1:0]                    op_ready,
    // a: word kw of row i at [4i + kw]; b: word kw of column 2q + e at [16e + 4q + kw]
    output wire [BLOCK_SIZE-1:0][31:0][31:0]        op_a,
    output wire [BLOCK_SIZE-1:0][31:0][31:0]        op_b,

    // Row read port of the shared memory: one row address per column.
    output wire                                     mem_req_valid,
    output wire [ROW_COLS-1:0][ROW_ADDRW-1:0]       mem_req_row,
    output wire [TAG_WIDTH-1:0]                     mem_req_tag,
    input  wire                                     mem_req_ready,
    input  wire                                     mem_rsp_valid,
    input  wire [ROW_COLS-1:0][127:0]               mem_rsp_data,
    input  wire [TAG_WIDTH-1:0]                     mem_rsp_tag
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam CHUNKS   = 8;
    localparam A_PIECES = 4;                     // per tile: 2 k-steps x 2 halves
    // Instruction numbers of a warp. Nothing bounds how far the warps of a
    // warpgroup run apart when their blocks serve a second warpgroup, so half
    // the range must exceed any lead: 8 M WGMMAs, over half a billion cycles.
    localparam SEQ_W    = 24;
    localparam SEQ_START = {SEQ_W{1'b1}} - SEQ_W'(3); // short CTAs cross the wrap too
    localparam COL_W    = `CLOG2(ROW_COLS);
    localparam BLK_W    = `CLOG2(BLOCK_SIZE);
    localparam BUF_W    = `CLOG2(B_PIECES);
    localparam A_SLOTS  = A_TILES * A_PIECES;
    localparam A_SLOT_W = `CLOG2(A_SLOTS);
    localparam TILE_W   = `UP(`CLOG2(A_TILES));
    localparam WG_W     = `UP(NW_WIDTH - BLK_W);
    localparam NUM_WG   = `VX_CFG_NUM_WARPS / BLOCK_SIZE;
    localparam AW       = 18;                    // byte offsets wrap at 256 KB
    localparam P_W      = 5;                     // B piece of an instruction: 2 k-steps x 16

    `STATIC_ASSERT (BLOCK_SIZE == 4, ("a warpgroup is 4 warps"))
    `STATIC_ASSERT (`VX_CFG_NUM_WARPS % BLOCK_SIZE == 0, ("the warps must form whole warpgroups"))
    `STATIC_ASSERT (ROW_COLS == CHUNKS, ("a row must hold a piece"))
    `STATIC_ASSERT (A_SLOT_W <= BUF_W, ("the tag's buffer field must hold an A buffer"))

    // -----------------------------------------------------------------------
    // State
    // -----------------------------------------------------------------------

    // A block's open instruction. ctr is the micro-op it waits for.
    logic [BLOCK_SIZE-1:0]               ctx_active;
    logic [BLOCK_SIZE-1:0][WG_W-1:0]     ctx_wg;
    logic [BLOCK_SIZE-1:0][SEQ_W-1:0]    ctx_seq;
    logic [BLOCK_SIZE-1:0][63:0]         ctx_desc_a;
    logic [BLOCK_SIZE-1:0][63:0]         ctx_desc_b;
    logic [BLOCK_SIZE-1:0][LMEM_LOG-1:0] ctx_base;
    logic [BLOCK_SIZE-1:0]               ctx_packed;
    logic [BLOCK_SIZE-1:0][1:0]          ctx_cd;
    logic [BLOCK_SIZE-1:0][6:0]          ctx_ctr;
    logic [BLOCK_SIZE-1:0][2:0]          ctx_a_next;  // next A piece to fetch
    logic [BLOCK_SIZE-1:0][P_W:0]        ctx_walk;    // next B piece to look for
    logic [BLOCK_SIZE-1:0][TILE_W-1:0]   ctx_tile;

    logic [NUM_WG-1:0][BLOCK_SIZE-1:0][SEQ_W-1:0] warp_seq; // WGMMAs each warp has finished

    logic [BLOCK_SIZE-1:0][A_SLOTS-1:0]  a_filled;
    logic [BLOCK_SIZE-1:0][A_SLOTS-1:0][CHUNKS-1:0][127:0] a_data;

    logic [B_PIECES-1:0]                 b_valid;
    logic [B_PIECES-1:0]                 b_filled;
    logic [B_PIECES-1:0][BLOCK_SIZE-1:0] b_used;      // blocks past the piece's last use
    logic [B_PIECES-1:0][WG_W-1:0]       b_wg;
    logic [B_PIECES-1:0][SEQ_W-1:0]      b_seq;
    logic [B_PIECES-1:0][P_W-1:0]        b_piece;
    logic [B_PIECES-1:0][CHUNKS-1:0][127:0] b_data;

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

    logic              s1_valid;
    piece_t            s1;
    wire               s1_free;

    // -----------------------------------------------------------------------
    // Each block's current piece and walker
    // -----------------------------------------------------------------------

    // The micro-op order is VX_tcu_uops's: registers r = 4j + 2h + e of one
    // k-step, or r = 2j + h once per column parity with a packed accumulator.
    wire [BLOCK_SIZE-1:0]               cur_k, cur_h;
    wire [BLOCK_SIZE-1:0][3:0]          cur_j;
    wire [BLOCK_SIZE-1:0][P_W-1:0]      cur_piece;
    wire [BLOCK_SIZE-1:0]               cur_b_last;   // the piece's last use by the block
    wire [BLOCK_SIZE-1:0]               ctx_last;     // the instruction's last micro-op
    wire [BLOCK_SIZE-1:0][2:0]          ctx_lg_j;     // log2 of the B groups per k-step
    wire [BLOCK_SIZE-1:0][A_SLOT_W-1:0] cur_a_slot;

    wire [BLOCK_SIZE-1:0][B_PIECES-1:0] b_same, cur_hit, walk_hit;
    wire [BLOCK_SIZE-1:0]               walk_more, walk_step, ahead;
    wire [B_PIECES-1:0]                 b_live;

    // A piece that all blocks have used is free, its slot reusable at once.
    for (genvar i = 0; i < B_PIECES; ++i) begin : g_live
        assign b_live[i] = b_valid[i] && ~((&b_used[i]) && b_filled[i]);
    end

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_cur
        wire [2:0] lg_n = 3'd3 + 3'(ctx_cd[b]);
        wire [2:0] lg_k = lg_n + 3'(ctx_packed[b]);
        wire [6:0] r    = ctx_ctr[b] & ((7'd1 << lg_n) - 7'd1);
        assign ctx_lg_j[b]  = ctx_packed[b] ? (lg_n - 3'd1) : (lg_n - 3'd2);
        assign cur_k[b]     = 1'(ctx_ctr[b] >> lg_k);
        assign cur_h[b]     = ctx_packed[b] ? r[0] : r[1];
        assign cur_j[b]     = ctx_packed[b] ? r[4:1] : {1'b0, r[4:2]};
        assign cur_piece[b] = (P_W'(cur_k[b]) << ctx_lg_j[b]) | P_W'(cur_j[b]);
        assign cur_b_last[b] = ctx_packed[b] ? (1'(ctx_ctr[b] >> lg_n) && ctx_ctr[b][0]) : (ctx_ctr[b][1:0] == 2'd3);
        assign ctx_last[b]  = (ctx_ctr[b] == 7'((8'd2 << lg_k) - 8'd1));
        assign cur_a_slot[b] = A_SLOT_W'({ctx_tile[b], cur_k[b], cur_h[b]});
        `UNUSED_VAR (r)

        for (genvar i = 0; i < B_PIECES; ++i) begin : g_hit
            wire same = b_live[i] && (b_wg[i] == ctx_wg[b]) && (b_seq[i] == ctx_seq[b]);
            assign b_same[b][i]   = same;
            assign cur_hit[b][i]  = same && (b_piece[i] == cur_piece[b]);
            assign walk_hit[b][i] = same && (b_piece[i] == ctx_walk[b][P_W-1:0]);
        end

        assign walk_more[b] = ctx_active[b] && (ctx_walk[b] != ((P_W+1)'(2) << ctx_lg_j[b]));
        assign walk_step[b] = walk_more[b] && (|walk_hit[b]);
        assign ahead[b]     = walk_more[b] && ~(|walk_hit[b]);
    end

    // -----------------------------------------------------------------------
    // Pick the next piece
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0] missing;    // stuck on an absent B piece
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_missing
        assign missing[b] = ctx_active[b] && ~(|cur_hit[b]);
    end

    // A slot for a new B piece. Only a missing piece may replace a live one,
    // and only one that no block is reading. b_held: some warp that still has to
    // use the piece is under way.
    wire [NUM_WG-1:0][BLOCK_SIZE-1:0] coming_wg = coming;
    logic [B_PIECES-1:0] b_reading, b_held;
    logic [BLOCK_SIZE-1:0][B_PIECES-1:0] b_past, b_unreached;
    always_comb begin
        b_reading = '0;
        for (integer b = 0; b < BLOCK_SIZE; ++b) begin
            b_reading |= cur_hit[b] & {B_PIECES{ctx_active[b]}};
        end
        b_held = '0;
        for (integer i = 0; i < B_PIECES; ++i) begin
            for (integer b = 0; b < BLOCK_SIZE; ++b) begin
                b_held[i] |= ~b_used[i][b]
                          && ((ctx_active[b] && (ctx_wg[b] == b_wg[i]))
                           || (coming_wg[b_wg[i]][b] && ~missing[b]));
            end
        end
        for (integer b = 0; b < BLOCK_SIZE; ++b) begin
            for (integer i = 0; i < B_PIECES; ++i) begin
                b_past[b][i] = b_filled[i] && ~b_reading[i] && b_used[i][b] && ~b_held[i];
                b_unreached[b][i] = b_filled[i] && ~b_reading[i] && ~b_used[i][b];
            end
        end
    end

    // A free slot goes to the warp of a warpgroup that lacks the earliest piece.
    wire [BLOCK_SIZE-1:0]                 wants = missing | ahead;
    wire [BLOCK_SIZE-1:0][P_W-1:0]        want_piece;
    wire [BLOCK_SIZE-1:0][BLOCK_SIZE-1:0] yields_to;
    wire [BLOCK_SIZE-1:0]                 yields;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_want
        assign want_piece[b] = missing[b] ? cur_piece[b] : ctx_walk[b][P_W-1:0];
        for (genvar o = 0; o < BLOCK_SIZE; ++o) begin : g_o
            wire [SEQ_W-1:0] d = ctx_seq[o] - ctx_seq[b];
            assign yields_to[b][o] = (b != o) && wants[o] && (ctx_wg[o] == ctx_wg[b])
                                  && (d[SEQ_W-1] || ((d == '0) && (want_piece[o] < want_piece[b])));
        end
        assign yields[b] = |yields_to[b];
    end

    wire             free_any;
    wire [BUF_W-1:0] free_idx, repl_idx;
    wire [BLK_W-1:0] miss_blk;
    wire [BLOCK_SIZE-1:0] miss_served, ahead_served;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_served
        assign miss_served[b]  = missing[b] && (free_any ? ~yields[b] : (|{b_past[b], b_unreached[b]}));
        assign ahead_served[b] = ahead[b] && ~missing[b] && free_any && ~yields[b];
    end
    VX_priority_encoder #(.N (B_PIECES)) free_pe (
        .data_in (~b_live),
        `UNUSED_PIN (onehot_out),
        .index_out (free_idx),
        .valid_out (free_any)
    );
    // First what the block itself is past, then other instructions' pieces, last
    // its own instruction's.
    wire [B_PIECES-1:0] repl_past  = b_past[miss_blk];
    wire [B_PIECES-1:0] repl_other = b_unreached[miss_blk] & ~b_same[miss_blk];
    VX_priority_encoder #(.N (B_PIECES)) repl_pe (
        .data_in ((|repl_past) ? repl_past : (|repl_other) ? repl_other : b_unreached[miss_blk]),
        `UNUSED_PIN (onehot_out),
        .index_out (repl_idx),
        `UNUSED_PIN (valid_out)
    );

    // A pieces: first halves of all blocks before the second ones.
    wire [1:0][BLOCK_SIZE-1:0] a_now, a_later;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_a_want
        wire want   = ctx_active[b] && ~ctx_a_next[b][2];
        wire in_use = (ctx_a_next[b][1] <= cur_k[b]);
        for (genvar h = 0; h < 2; ++h) begin : g_h
            assign a_now[h][b]   = want && in_use && (ctx_a_next[b][0] == 1'(h));
            assign a_later[h][b] = want && ~in_use && (ctx_a_next[b][0] == 1'(h));
        end
    end

    wire             miss_any, a_now_any, ahead_any, a_later_any;
    wire [BLK_W-1:0] ahead_blk;
    wire [BLK_W-1:0] a_now_blk, a_later_blk;
    wire             a_now_half, a_later_half;  // known from the block's next piece
    `UNUSED_VAR ({a_now_half, a_later_half})
    VX_priority_encoder #(.N (BLOCK_SIZE)) miss_pe (
        .data_in (miss_served),
        `UNUSED_PIN (onehot_out),
        .index_out (miss_blk),
        .valid_out (miss_any)
    );
    VX_priority_encoder #(.N (2 * BLOCK_SIZE)) a_now_pe (
        .data_in (a_now),
        `UNUSED_PIN (onehot_out),
        .index_out ({a_now_half, a_now_blk}),
        .valid_out (a_now_any)
    );
    VX_priority_encoder #(.N (BLOCK_SIZE)) ahead_pe (
        .data_in (ahead_served),
        `UNUSED_PIN (onehot_out),
        .index_out (ahead_blk),
        .valid_out (ahead_any)
    );
    VX_priority_encoder #(.N (2 * BLOCK_SIZE)) a_later_pe (
        .data_in (a_later),
        `UNUSED_PIN (onehot_out),
        .index_out ({a_later_half, a_later_blk}),
        .valid_out (a_later_any)
    );

    // In order: a missing B piece, A of the k-step in use, B ahead of the
    // micro-ops, A of the next k-step.
    wire pick_miss    = miss_any;
    wire pick_a_now   = ~pick_miss && a_now_any;
    wire pick_ahead   = ~pick_miss && ~a_now_any && ahead_any;
    wire pick_a_later = ~pick_miss && ~a_now_any && ~pick_ahead && a_later_any;
    wire pick_b       = s1_free && (pick_miss || pick_ahead);
    wire pick_a       = s1_free && (pick_a_now || pick_a_later);

    wire [BLK_W-1:0] pick_blk  = pick_miss  ? miss_blk
                               : pick_a_now ? a_now_blk
                               : pick_ahead ? ahead_blk
                               :              a_later_blk;
    wire [BUF_W-1:0] pick_slot = free_any ? free_idx : repl_idx;
    wire [P_W-1:0]   pick_p    = pick_miss ? cur_piece[pick_blk] : ctx_walk[pick_blk][P_W-1:0];
    wire [1:0]       pick_ap   = ctx_a_next[pick_blk][1:0];
    wire [WG_W-1:0]  pick_wg   = ctx_wg[pick_blk];
    wire [SEQ_W-1:0] pick_seq  = ctx_seq[pick_blk];
    wire [2:0]       pick_lg_j = ctx_lg_j[pick_blk];
    wire [3:0]       pick_j    = pick_p[3:0] & 4'((5'd1 << pick_lg_j) - 5'd1);
    wire             pick_k    = 1'(pick_p >> pick_lg_j);

    // The blocks already past a piece when it is read again after a replacement.
    wire [2:0] pick_lg_n = 3'd3 + 3'(ctx_cd[pick_blk]);
    wire [6:0] pick_last_use = ctx_packed[pick_blk]
        ? ((7'({pick_k, 1'b1}) << pick_lg_n) | {2'b0, pick_j, 1'b1})
        : ((7'(pick_k) << pick_lg_n) | {1'b0, pick_j, 2'b11});
    wire [BLOCK_SIZE-1:0] pick_past;
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_past
        wire [SEQ_W-1:0] d = warp_seq[pick_wg][b] - pick_seq;
        assign pick_past[b] = (d == 0) ? (ctx_active[b] && (ctx_wg[b] == pick_wg) && (ctx_ctr[b] > pick_last_use))
                                       : ~d[SEQ_W-1];
    end

    always @(posedge clk) begin
        if (reset) begin
            s1_valid <= 1'b0;
        end else if (s1_free) begin
            s1_valid <= pick_a || pick_b;
        end
        if (s1_free) begin
            s1.is_b  <= pick_b;
            s1.block <= pick_blk;
            s1.slot  <= pick_b ? pick_slot : BUF_W'({ctx_tile[pick_blk], pick_ap});
            s1.desc  <= pick_b ? ctx_desc_b[pick_blk] : ctx_desc_a[pick_blk];
            s1.base  <= ctx_base[pick_blk];
            s1.group <= pick_b ? pick_j : 4'({pick_blk, pick_ap[0]});
            s1.kstep <= pick_b ? pick_k : pick_ap[1];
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

    // -----------------------------------------------------------------------
    // State updates
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0] op_open = op_valid & ~ctx_active;

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_ctx
        wire [WG_W-1:0]   op_wg     = WG_W'(op_wid[b] >> BLK_W);
        wire [TILE_W-1:0] next_tile = (ctx_tile[b] == TILE_W'(A_TILES-1)) ? '0 : (ctx_tile[b] + TILE_W'(1));

        always @(posedge clk) begin
            if (reset) begin
                ctx_active[b] <= 1'b0;
                ctx_tile[b]   <= '0;
            end else begin
                if (op_open[b]) begin
                    ctx_active[b] <= 1'b1;
                    ctx_tile[b]   <= next_tile;
                end
                if (op_fire[b] && ctx_last[b]) begin
                    ctx_active[b] <= 1'b0;
                end
            end
            if (op_open[b]) begin
                ctx_wg[b]     <= op_wg;
                ctx_seq[b]    <= warp_seq[op_wg][b];
                ctx_desc_a[b] <= op_desc_a[b];
                ctx_desc_b[b] <= op_desc_b[b];
                ctx_base[b]   <= op_slot_base[b];
                ctx_packed[b] <= op_packed[b];
                ctx_cd[b]     <= op_cd_nregs[b];
                ctx_ctr[b]    <= '0;
                ctx_a_next[b] <= '0;
                ctx_walk[b]   <= '0;
            end else begin
                if (op_fire[b]) begin
                    ctx_ctr[b] <= ctx_ctr[b] + 7'd1;
                end
                if (pick_a && (pick_blk == BLK_W'(b))) begin
                    ctx_a_next[b] <= ctx_a_next[b] + 3'd1;
                end
                if (pick_b && (pick_blk == BLK_W'(b))) begin
                    ctx_walk[b] <= (P_W+1)'(pick_p) + (P_W+1)'(1);
                end else if (walk_step[b]) begin
                    ctx_walk[b] <= ctx_walk[b] + (P_W+1)'(1);
                end
            end
        end

        for (genvar s = 0; s < A_SLOTS; ++s) begin : g_a_filled
            always @(posedge clk) begin
                if (reset || (op_open[b] && (TILE_W'(s / A_PIECES) == next_tile))) begin
                    a_filled[b][s] <= 1'b0;
                end else if (mem_rsp_valid && ~rsp_is_b
                          && (rsp_block == BLK_W'(b)) && (rsp_slot == BUF_W'(s))) begin
                    a_filled[b][s] <= 1'b1;
                end
            end
        end

        // A CTA's warps start in rank order, so nothing of the warpgroup's
        // new instructions exists when its first warp does.
        for (genvar g = 0; g < NUM_WG; ++g) begin : g_seq
            always @(posedge clk) begin
                if (reset || (start_valid && (start_wid == NW_WIDTH'(g * BLOCK_SIZE)))) begin
                    warp_seq[g][b] <= SEQ_START;
                end else if (op_fire[b] && ctx_last[b] && (ctx_wg[b] == WG_W'(g))) begin
                    warp_seq[g][b] <= ctx_seq[b] + SEQ_W'(1);
                end
            end
        end
    end

    wire            start_wg_valid = start_valid && (start_wid[BLK_W-1:0] == '0);
    wire [WG_W-1:0] start_wg       = WG_W'(start_wid >> BLK_W);

    for (genvar i = 0; i < B_PIECES; ++i) begin : g_b_state
        wire alloc = pick_b && (pick_slot == BUF_W'(i));
        wire [BLOCK_SIZE-1:0] use_done;
        for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_use
            assign use_done[b] = op_fire[b] && cur_b_last[b] && cur_hit[b][i];
        end
        always @(posedge clk) begin
            if (reset) begin
                b_valid[i] <= 1'b0;
            end else begin
                b_valid[i] <= alloc || b_live[i];
            end
            if (alloc) begin
                b_filled[i] <= 1'b0;
                b_used[i]   <= pick_past;
                b_wg[i]     <= pick_wg;
                b_seq[i]    <= pick_seq;
                b_piece[i]  <= pick_p;
            end else begin
                if (mem_rsp_valid && rsp_is_b && (rsp_slot == BUF_W'(i))) begin
                    b_filled[i] <= 1'b1;
                end
                if (start_wg_valid && (b_wg[i] == start_wg)) begin
                    b_used[i] <= '1;
                end else begin
                    b_used[i] <= b_used[i] | use_done;
                end
            end
        end
    end

    // -----------------------------------------------------------------------
    // Operands
    // -----------------------------------------------------------------------

    wire [BLOCK_SIZE-1:0] a_ok, b_ok;

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_op
        wire [CHUNKS-1:0][127:0] pa = a_data[b][cur_a_slot[b]];
        logic [CHUNKS-1:0][127:0] pb;
        always_comb begin
            pb = '0;
            for (integer i = 0; i < B_PIECES; ++i) begin
                pb |= b_data[i] & {(CHUNKS*128){cur_hit[b][i]}};
            end
        end

        assign a_ok[b] = a_filled[b][cur_a_slot[b]];
        assign b_ok[b] = |(cur_hit[b] & b_filled);
        assign op_ready[b] = ctx_active[b] && a_ok[b] && b_ok[b];

        wire mn_a = ctx_desc_a[b][52];
        wire mn_b = ctx_desc_b[b][52];

        // K-major: chunk i is line i. MN-major (16-bit): chunk 2kw + x holds
        // half x of word kw of the 8 lines.
        for (genvar i = 0; i < 8; ++i) begin : g_line
            localparam BI = 4 * (i / 2) + 16 * (i % 2);
            for (genvar kw = 0; kw < 4; ++kw) begin : g_word
                assign op_a[b][4 * i + kw] = mn_a ? {pa[2*kw+1][16*i +: 16], pa[2*kw][16*i +: 16]}
                                                  : pa[i][32*kw +: 32];
                assign op_b[b][BI + kw]    = mn_b ? {pb[2*kw+1][16*i +: 16], pb[2*kw][16*i +: 16]}
                                                  : pb[i][32*kw +: 32];
            end
        end
    end

    `UNUSED_VAR (op_wid)

    // -----------------------------------------------------------------------
    // Performance counters
    // -----------------------------------------------------------------------

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] stalls_r, hits_r, reads_r;
    wire [BLOCK_SIZE-1:0] a_wait = op_valid & ctx_active & ~a_ok;
    wire [BLOCK_SIZE-1:0] b_wait = op_valid & ctx_active & ~b_ok;
    wire [`CLOG2(3*BLOCK_SIZE+1)-1:0] stalls_n;
    `POP_COUNT (stalls_n, {op_open, a_wait, b_wait});
    always @(posedge clk) begin
        if (reset) begin
            stalls_r <= '0;
            hits_r   <= '0;
            reads_r  <= '0;
        end else begin
            stalls_r <= stalls_r + PERF_CTR_BITS'(stalls_n);
            hits_r   <= hits_r + PERF_CTR_BITS'(|(op_valid & ctx_active & b_ok));
            reads_r  <= reads_r + PERF_CTR_BITS'(s1_valid && req_ready);
        end
    end
    assign perf_stalls = stalls_r;
    assign perf_hits   = hits_r;
    assign perf_reads  = reads_r;
`endif

`ifdef SIMULATION
    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_check
        `RUNTIME_ASSERT (~op_open[b] || op_first[b],
            ("%t: %s: WGMMA micro-op without its first: block %0d", $time, INSTANCE_ID, b))
        `RUNTIME_ASSERT (~op_open[b] || (op_wid[b][BLK_W-1:0] == BLK_W'(b)),
            ("%t: %s: warp %0d on block %0d", $time, INSTANCE_ID, op_wid[b], b))
        `RUNTIME_ASSERT (~op_fire[b] || (op_valid[b] && op_ready[b]),
            ("%t: %s: block %0d fired without its operands", $time, INSTANCE_ID, b))
        `RUNTIME_ASSERT (~(op_valid[b] && ctx_active[b])
                      || ((op_step_k[b] == 4'(cur_k[b])) && (op_step_m[b] == 4'(cur_h[b])) && (op_step_n[b][4:1] == cur_j[b])),
            ("%t: %s: the fetch engine lost step with block %0d", $time, INSTANCE_ID, b))
        for (genvar i = 0; i < 2; ++i) begin : g_desc
            wire [63:0] desc = i ? op_desc_b[b] : op_desc_a[b];
            `RUNTIME_ASSERT (~op_open[b] || (desc[51:49] == 3'b0),
                ("%t: wgmma descriptor base offset must be 0 (desc=0x%0h)", $time, desc))
            `RUNTIME_ASSERT (~op_open[b] || ((desc[15:14] == 2'b0) && (desc[31:30] == 2'b0)
                                          && (desc[48:46] == 3'b0) && (desc[61:53] == 9'b0)),
                ("%t: wgmma descriptor reserved bits must be 0 (desc=0x%0h)", $time, desc))
            `RUNTIME_ASSERT (~op_open[b] || ~desc[52] || op_esize16[b],
                ("%t: wgmma MN-major needs a 16-bit type (desc=0x%0h)", $time, desc))
        end
        `RUNTIME_ASSERT (~op_open[b] || (op_slot_base[b][3:0] == 4'b0),
            ("%t: wgmma operand base must be 16-byte aligned (slot base=0x%0h)", $time, op_slot_base[b]))
        // A lead of half the range would read as a lag. It grows by one per WGMMA.
        for (genvar o = 0; o < BLOCK_SIZE; ++o) begin : g_lead
            wire [SEQ_W-1:0] d = ctx_seq[b] - warp_seq[ctx_wg[b]][o];
            `RUNTIME_ASSERT (~ctx_active[b] || (d != {1'b1, {(SEQ_W-1){1'b0}}}),
                ("%t: %s: blocks %0d and %0d of a warpgroup are too many WGMMAs apart", $time, INSTANCE_ID, b, o))
        end
        `RUNTIME_ASSERT ($onehot0(cur_hit[b]),
            ("%t: %s: a B piece is buffered twice", $time, INSTANCE_ID))
        // One block reads B for all four.
        for (genvar o = 0; o < b; ++o) begin : g_same_b
            `RUNTIME_ASSERT (~(ctx_active[b] && ctx_active[o] && (ctx_wg[b] == ctx_wg[o]) && (ctx_seq[b] == ctx_seq[o]))
                          || ({ctx_desc_b[b], ctx_base[b], ctx_cd[b], ctx_packed[b]} == {ctx_desc_b[o], ctx_base[o], ctx_cd[o], ctx_packed[o]}),
                ("%t: %s: blocks %0d and %0d name different B operands in one WGMMA of a warpgroup", $time, INSTANCE_ID, b, o))
        end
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
    `UNUSED_VAR (op_step_n)
`else
    `UNUSED_VAR ({op_first, op_step_m, op_step_n, op_step_k, op_esize16})
`endif

endmodule
