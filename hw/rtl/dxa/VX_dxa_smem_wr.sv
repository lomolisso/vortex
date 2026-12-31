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

// DXA SMEM Writer — OOO direct drain.
//
// Receives CLs directly from gmem_req on the `sw_*` channel, in the order the
// memory answers. Every line carries the fields of its copy, so lines of
// several pipelined copies follow each other without a gap; such a copy ends
// with whichever of its lines drains last. Any other copy is alone in the
// engine: its CL marked `last` drains last, held in `defer_*_r` until the
// others have released, because its bus packet carries notify_smem_done.
//
// Drain: input buffer → pend → barrel-shift → fb_data_r → SMEM_WORD beats.
// 1 SMEM-word/cycle steady state, also from line to line.

`include "VX_define.vh"

module VX_dxa_smem_wr import VX_gpu_pkg::*, VX_dxa_pkg::*; #(
    parameter MAX_OUTSTANDING = 8,
    parameter CTX_W           = 1,
    parameter CL_SIZE         = `VX_CFG_L1_LINE_SIZE,
    parameter SMEM_WORD_SIZE  = DXA_LMEM_WORD_SIZE,
    parameter SMEM_ADDR_WIDTH = DXA_LMEM_ADDR_W,
    parameter GMEM_DATAW      = CL_SIZE * 8,
    localparam CL_OFF_BITS    = `CLOG2(CL_SIZE),
    localparam TAG_W          = `CLOG2(MAX_OUTSTANDING),
    localparam SEQ_W          = `CLOG2(MAX_OUTSTANDING + 1)
) (
    input  wire                        clk,
    input  wire                        reset,
    input  wire                        transfer_active,
    input  wire                        transfer_start,

    // The transfer the setup stage holds, for a copy that is alone in the engine
    // (multicast walk, prefetch).
    input  wire [NC_WIDTH-1:0]         active_core_id,
    input  wire dxa_compl_t            active_compl,
    // Each socket core's slot stride, a launch constant.
    input  wire [`VX_CFG_SOCKET_SIZE-1:0][`VX_CFG_LMEM_LOG_SIZE:0] slot_stride,
    input  wire                        prefetch,
    // The generator ended a prefetch after tokens it dropped.
    input  wire                        pf_end,

    // Direct drain channel (from gmem_req).
    input  wire                        sw_valid,
    output wire                        sw_ready,
    input  wire [TAG_W-1:0]            sw_tag,
    input  wire [GMEM_DATAW-1:0]       sw_data,
    input  wire [DXA_SMEM_ADDR_W-1:0]  sw_smem_byte_addr,
    input  wire [CL_OFF_BITS-1:0]      sw_byte_offset,
    input  wire [CL_OFF_BITS:0]        sw_valid_length,
    input  wire                        sw_oob,
    input  wire                        sw_last,
    input  wire [15:0]                 sw_k_row,    // tiled scatter
    input  wire [15:0]                 sw_n_base,   // tiled scatter
    input  wire [SEQ_W-1:0]            sw_outstanding,
    // The line's copy: pipelined or alone, its context, its fields.
    input  wire                        sw_pipe,
    input  wire [CTX_W-1:0]            sw_ctx,
    input  wire dxa_wr_copy_t          sw_copy,

    // Resource release to gmem_req (per-tag, OOO).
    output wire                        release_en,
    output wire [TAG_W-1:0]            release_tag,
    // The copy the draining line belongs to; it ends on the beat draining its
    // last outstanding line.
    output wire                        drain_pipe,
    output wire [CTX_W-1:0]            drain_ctx,
    input  wire                        drain_ctx_last,

    // SMEM bus interface (writes only).
    VX_mem_bus_if.master               smem_bus_if,

    // Completion of a copy that is alone in the engine.
    output wire                        transfer_done,
    output wire [31:0]                 wr_done_count,
    output wire                        smem_req_fire,

    // Multicast (always available; active when is_multicast is set).
    input  wire                        is_multicast,
    input  wire [`VX_CFG_NUM_WARPS-1:0]       cta_mask,
    input  wire [31:0]                 smem_stride

`ifdef PERF_ENABLE
    ,
    output wire [31:0]                 perf_lmem_writes
`endif
);
    localparam SMEM_OFF_W   = `CLOG2(SMEM_WORD_SIZE);
    localparam SMEM_DATAW   = SMEM_WORD_SIZE * 8;
    localparam FILL_CAP     = CL_SIZE + SMEM_WORD_SIZE;
    localparam FILL_W       = `CLOG2(FILL_CAP + 1);
    // Positioning is split fine (intra-word, at capture) + coarse (whole-word, at
    // fb-load) so no single-cycle barrel spans the full FILL_CAP.
    localparam SMEM_DATAW_LOG = SMEM_OFF_W + 3;
    localparam SMEM_WORDS_CAP = (FILL_CAP + SMEM_WORD_SIZE - 1) / SMEM_WORD_SIZE;
    localparam COARSE_W       = `CLOG2(SMEM_WORDS_CAP + 1);

    localparam ENGINE_VALUE_W = DXA_LMEM_ENGINE_TAG_W - UUID_WIDTH;
    localparam SMEM_TAG_VALUE_W = DXA_LMEM_TAG_W - UUID_WIDTH;

    // ════════════════════════════════════════════════════════════════════
    // Input buffer: the line with the fields of its copy. Both handshakes are
    // registered: the copy table's read ends here, and the writer's stalls do
    // not reach the memory port in the same cycle.
    // ════════════════════════════════════════════════════════════════════
    typedef struct packed {
        logic [TAG_W-1:0]           tag;
        logic [GMEM_DATAW-1:0]      data;
        logic [DXA_SMEM_ADDR_W-1:0] smem_byte_addr;
        logic [CL_OFF_BITS-1:0]     byte_offset;
        logic [CL_OFF_BITS:0]       valid_length;
        logic                       oob;
        logic                       last;
        logic [15:0]                k_row;
        logic [15:0]                n_base;
        logic                       pipe;
        logic [CTX_W-1:0]           ctx;
        dxa_wr_copy_t               copy;
    } line_t;

    line_t sw_line, in_line;
    assign sw_line = '{tag: sw_tag, data: sw_data, smem_byte_addr: sw_smem_byte_addr,
                       byte_offset: sw_byte_offset, valid_length: sw_valid_length,
                       oob: sw_oob, last: sw_last, k_row: sw_k_row, n_base: sw_n_base,
                       pipe: sw_pipe, ctx: sw_ctx, copy: sw_copy};
    wire in_valid, in_ready;
    VX_elastic_buffer #(
        .DATAW   ($bits(line_t)),
        .SIZE    (2),
        .OUT_REG (1)
    ) in_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (sw_valid),
        .ready_in  (sw_ready),
        .data_in   (sw_line),
        .data_out  (in_line),
        .ready_out (in_ready),
        .valid_out (in_valid)
    );
    dxa_wr_copy_t in_copy;
    assign in_copy = in_line.copy;

    // ════════════════════════════════════════════════════════════════════
    // The copy's constants, worked out once per line on its way into pend.
    //
    // Gather (a dim-0 element stride): each line's elements are read every
    // es0 x elem_bytes and written one per beat, like the K-major scatter.
    // Swizzle: each 16-byte chunk at block-relative offset r moves to
    // r ^ (((r >> 7) & M) << 4). Prefetch: lines are dropped as they arrive.
    // Scatter (K-major: uniform stride; tiled Flat/BlockMajor: permuted
    // destination; gather) drains 1 element/beat, row-major streams words.
    //
    // Incremental tiled addressing: within a transfer, n advances by one per
    // drain beat and the bbuf-native index of (k, n) is affine in n inside an
    // n-block, so the per-beat byte delta is one of two constants (in-block
    // step, block-wrap step). That keeps the permute out of the drain path;
    // the full permute runs only once per CL (calc_* below).
    //   FLAT:        step = 1 << (lg_ratio+esize)
    //                wrap = ((1 << (2*lg_tcN+1)) - (tcN-1)) << (lg_ratio+esize)
    //   BlockMajor:  step = 1 << (lg_bkK+esize)
    //                wrap = ((1 << lg_tcN) - (tcN-1)) << (lg_bkK+esize)  (= step)
    // ════════════════════════════════════════════════════════════════════
    // What the drain needs of the line's copy.
    typedef struct packed {
        logic                       pipe;
        logic [CTX_W-1:0]           ctx;
        logic [NC_WIDTH-1:0]        core_id;
        logic [UUID_WIDTH-1:0]      uuid;
        logic [BAR_ADDR_W-1:0]      bar_addr;
        logic                       notify;
        logic                       c_mode;
        logic [DXA_MBAR_OFF_W-1:0]  c_mbar_off;
        logic [DXA_TX_BYTES_W-1:0]  c_tx_bytes;
        logic [NW_WIDTH-1:0]        c_slot;
        logic [DXA_CTA_GEN_W-1:0]   c_gen;
        logic [DLMEM_CORE_W-1:0]    c_dst_core;
        logic                       scatter;
        logic                       tiled;
        logic [3:0]                 elem_bytes;
        logic [6:0]                 rd_step;
        logic [DXA_SMEM_ADDR_W-1:0] stride;
        logic [DXA_SMEM_ADDR_W-1:0] tiled_step;
        logic [DXA_SMEM_ADDR_W-1:0] tiled_wrap;
        logic [15:0]                tcn_mask;
        logic [1:0]                 swizzle;
        logic [DXA_SMEM_ADDR_W-1:0] blk_base;
    } drain_copy_t;
    // What the tiled element-0 address needs besides.
    typedef struct packed {
        logic                       flat;
        logic [3:0]                 lg_ratio;
        logic [3:0]                 lg_tcN;
        logic [3:0]                 lg_nsteps;
        logic [3:0]                 lg_bkK;
        logic [3:0]                 esize;
        logic [4:0]                 sh2;
        logic [DXA_SMEM_ADDR_W-1:0] smem_base;
    } calc_copy_t;

    wire in_gather  = in_copy.tma.en && (in_copy.tma.es0 != 4'd1);
    wire in_flat    = (in_copy.dest_mode == DXA_DEST_FLAT);
    wire in_tiled   = in_flat || (in_copy.dest_mode == DXA_DEST_BLOCKMAJOR);
    wire in_scatter = in_copy.dest_kmajor || in_tiled || in_gather;
    // esize = log2(elem_bytes), for the tiled destination formula.
    wire [3:0] in_esize = (in_copy.elem_bytes == 4'd8) ? 4'd3
                        : (in_copy.elem_bytes == 4'd4) ? 4'd2
                        : (in_copy.elem_bytes == 4'd2) ? 4'd1 : 4'd0;
    wire [15:0] in_tcn_mask = (16'd1 << in_copy.lg_tcN) - 16'd1;
    wire [4:0]  in_step_sh  = 5'(in_flat ? in_copy.lg_ratio : in_copy.lg_bkK) + 5'(in_esize);
    wire [4:0]  in_blk_sh   = in_flat ? (5'(in_copy.lg_tcN) + 5'(in_copy.lg_tcN) + 5'd1)
                                      : 5'(in_copy.lg_tcN);
    wire [DXA_SMEM_ADDR_W-1:0] in_wrap_elems = (DXA_SMEM_ADDR_W'(1) << in_blk_sh)
                                             - DXA_SMEM_ADDR_W'(in_tcn_mask);
    `UNUSED_VAR (in_copy.tma.prefetch)
    `UNUSED_VAR (active_core_id)
    `UNUSED_VAR (active_compl)

    drain_copy_t in_drain;
    assign in_drain.pipe       = in_line.pipe;
    assign in_drain.ctx        = in_line.ctx;
    assign in_drain.core_id    = in_copy.core_id;
    assign in_drain.uuid       = in_copy.uuid;
    assign in_drain.bar_addr   = in_copy.bar_addr;
    assign in_drain.notify     = in_copy.notify;
    assign in_drain.c_mode     = in_copy.c_mode;
    assign in_drain.c_mbar_off = in_copy.c_mbar_off;
    assign in_drain.c_tx_bytes = in_copy.c_tx_bytes;
    assign in_drain.c_slot     = in_copy.c_slot;
    assign in_drain.c_gen      = in_copy.c_gen;
    assign in_drain.c_dst_core = in_copy.c_dst_core;
    assign in_drain.scatter    = in_scatter;
    assign in_drain.tiled      = in_tiled;
    assign in_drain.elem_bytes = in_copy.elem_bytes;
    assign in_drain.rd_step    = 7'(in_copy.tma.es0) << in_esize;
    // A gathered row is written contiguously.
    assign in_drain.stride     = in_gather ? DXA_SMEM_ADDR_W'(in_copy.elem_bytes)
                                           : DXA_SMEM_ADDR_W'(in_copy.per_lane_stride_bytes);
    assign in_drain.tiled_step = DXA_SMEM_ADDR_W'(1) << in_step_sh;
    assign in_drain.tiled_wrap = in_wrap_elems << in_step_sh;
    assign in_drain.tcn_mask   = in_tcn_mask;
    assign in_drain.swizzle    = in_copy.tma.swizzle;
    assign in_drain.blk_base   = in_copy.tma.blk_base;

    // The block-index shift of the per-CL dest calc:
    //   FLAT: 2*lg_tcN+1+lg_ratio+esize   BM: lg_tcN+lg_bkK+esize
    calc_copy_t in_calc;
    assign in_calc.flat      = in_flat;
    assign in_calc.lg_ratio  = in_copy.lg_ratio;
    assign in_calc.lg_tcN    = in_copy.lg_tcN;
    assign in_calc.lg_nsteps = in_copy.lg_nsteps;
    assign in_calc.lg_bkK    = in_copy.lg_bkK;
    assign in_calc.esize     = in_esize;
    assign in_calc.sh2       = in_blk_sh + in_step_sh;
    assign in_calc.smem_base = in_copy.smem_base;

    reg pf_q;
    always @(posedge clk) begin
        pf_q <= prefetch;
    end

    // ════════════════════════════════════════════════════════════════════
    // Cfill replication (for OOB CLs)
    // ════════════════════════════════════════════════════════════════════
    wire [GMEM_DATAW-1:0] cfill_replicated;
    // CFILL byte (a & 3) lands at LMEM byte a, whatever the token's line offset.
    wire [1:0]  fill_rot  = 2'(in_line.smem_byte_addr) - 2'(in_line.byte_offset);
    wire [63:0] cfill_2x  = {in_copy.cfill, in_copy.cfill};
    wire [31:0] cfill_rot = cfill_2x[{1'b0, fill_rot, 3'b000} +: 32];
    for (genvar i = 0; i < CL_SIZE / 4; ++i) begin : g_cfill
        assign cfill_replicated[i*32 +: 32] = cfill_rot;
    end

    // ════════════════════════════════════════════════════════════════════
    // Pending slot, with the constants of the copy it came with. The deferred
    // line shares them: its copy is alone in the engine.
    // ════════════════════════════════════════════════════════════════════
    reg                       pend_valid_r;
    drain_copy_t              pend_drain_r;
    calc_copy_t               pend_ccalc_r;
    reg [TAG_W-1:0]           pend_tag_r;
    reg [DXA_SMEM_ADDR_W-1:0] pend_smem_byte_addr_r;
    reg [CL_OFF_BITS:0]       pend_valid_length_r;
    reg                       pend_last_r;
    // Tiled scatter: the CL's raw (k, n) captured from the sw channel, its n
    // phase within an n-block, and the element-0 destination computed by the
    // shared permute one cycle after capture (pend_calc_r marks it pending;
    // fb-load waits on it — a CL drains over many beats, so the extra cycle
    // is off the steady state).
    reg [15:0]                pend_k_r, pend_n_r;
    reg [DXA_SMEM_ADDR_W-1:0] pend_dest_addr_r;
    reg [15:0]                pend_n_in_r;
    reg                       pend_calc_r;
    reg                       pend_addr_rdy_r;
    // Fine-positioned payload; pend_coarse_r is the whole-word residual applied at
    // fb-load. Width FILL_CAP (CL + one SMEM word of in-word-offset headroom).
    reg [FILL_CAP*8-1:0]      pend_data_r;
    reg [COARSE_W-1:0]        pend_coarse_r;
    reg                       pend_gth_r, defer_gth_r, fb_gth_r;  // a gathered (read, not filled) line

    // ════════════════════════════════════════════════════════════════════
    // Deferred-last slot — holds the CL marked `last` while other CLs
    // drain ahead of it. Promoted to pend when only this CL remains.
    // ════════════════════════════════════════════════════════════════════
    reg                       defer_valid_r;
    reg [TAG_W-1:0]           defer_tag_r;
    reg [DXA_SMEM_ADDR_W-1:0] defer_smem_byte_addr_r;
    reg [CL_OFF_BITS:0]       defer_valid_length_r;
    reg [FILL_CAP*8-1:0]      defer_data_r;   // fine-positioned (see pend_data_r)
    reg [COARSE_W-1:0]        defer_coarse_r; // coarse word count (see pend_coarse_r)
    reg [15:0]                defer_k_r, defer_n_r;
    reg [DXA_SMEM_ADDR_W-1:0] defer_dest_addr_r;
    reg [15:0]                defer_n_in_r;
    reg                       defer_calc_r;
    reg                       defer_addr_rdy_r;

    // ════════════════════════════════════════════════════════════════════
    // Drain fill buffer
    // ════════════════════════════════════════════════════════════════════
    reg                        fb_active_r;
    drain_copy_t               fb_copy_r;
    wire                       scatter = fb_copy_r.scatter;
    reg [TAG_W-1:0]            fb_tag_r;
    reg                        fb_last_r;
    reg [FILL_CAP*8-1:0]       fb_data_r;
    reg [FILL_W-1:0]           fb_level_r;
    reg [SMEM_ADDR_WIDTH-1:0]  fb_word_addr_r;
    reg [SMEM_OFF_W-1:0]       fb_byte_offset_r;
    reg [SMEM_ADDR_WIDTH-1:0]  fb_start_word_r;
    // K-major scatter state: per-beat target byte address (this CL's
    // element-0 destination plus N*per_lane_stride per beat).
    reg [DXA_SMEM_ADDR_W-1:0] fb_byte_addr_r;
    // K-major read offset (bytes into fb_data_r), advances by elem_bytes per
    // beat. A read pointer instead of a per-beat shift of fb_data_r keeps a
    // variable barrel shift out of the fb_data_r path.
    reg [CL_OFF_BITS-1:0]     km_rd_off_r;
    // Tiled scatter (Flat/BlockMajor): the per-element SMEM destination is the
    // bbuf-native permuted index, not a uniform stride. fb_byte_addr_r holds
    // it directly (loaded with the CL's precomputed element-0 dest, advanced
    // by the step/wrap constants per beat); the in-block phase counter and
    // its registered wrap flag pick which constant applies.
    reg [15:0]                fb_n_in_r;
    reg                       fb_n_wrap_r;

    // K-major/tiled drain quantum (in bytes) = 1 element per beat in scatter
    // mode, SMEM_WORD_SIZE bytes per beat in row-major streaming mode.
    wire [FILL_W-1:0] drain_q_bytes = scatter ? FILL_W'(fb_copy_r.elem_bytes) : FILL_W'(SMEM_WORD_SIZE);
    // Effective per-element SMEM byte address: both scatter sub-modes read
    // the fb_byte_addr_r accumulator.
    wire [SMEM_OFF_W-1:0] km_in_word_off = fb_byte_addr_r[SMEM_OFF_W-1:0];
    wire [SMEM_ADDR_WIDTH-1:0] km_word_addr = SMEM_ADDR_WIDTH'(fb_byte_addr_r >> SMEM_OFF_W);

    // ════════════════════════════════════════════════════════════════════
    // Drain-side combinational
    // ════════════════════════════════════════════════════════════════════
    // Mode-aware drain accounting.
    //   Row-major:  word at a time, possibly with a trailing partial word.
    //   K-major:    one element at a time, no partials (valid_length is a
    //               multiple of elem_bytes by descriptor invariant).
    wire has_full_word    = (fb_level_r >= drain_q_bytes);
    wire has_last_partial = !scatter && !has_full_word && (fb_level_r > 0);
    wire drain_valid      = fb_active_r && (has_full_word || has_last_partial);
    wire drain_will_empty = (fb_level_r <= drain_q_bytes);

    wire smem_wr_ready_internal;
    wire drain_fire = drain_valid && smem_wr_ready_internal;
    wire drain_emptying_now = drain_fire && drain_will_empty;
    wire fb_will_be_empty   = drain_emptying_now || ~fb_active_r;

    // SMEM word data and byteen from fill buffer.
    //
    // Row-major (default): fb_data_r is pre-shifted at load to start at the
    //   destination in-word offset; per beat we emit SMEM_WORD bytes with a
    //   leading/trailing mask. is_first_word covers the leading mask;
    //   trailing-tail bytes are masked by `byte_has_data` running out.
    //
    // K-major scatter: fb_data_r holds source bytes starting at element 0;
    //   per beat we emit one element worth of bytes shifted to km_in_word_off
    //   and a byteen of `elem_bytes` contiguous ones at that offset.
    wire is_first_word = (fb_word_addr_r == fb_start_word_r);

    // Per-beat element bytes: the 64-bit window at km_rd_off_r (a moving read
    // pointer, not a shifted register), then scattered to km_in_word_off below.
    // elem_bytes ≤ 8, so a 64-bit window covers the live element.
    wire [$clog2(FILL_CAP*8)-1:0] km_rd_bit = ($clog2(FILL_CAP*8))'({km_rd_off_r, 3'b000});
    wire [63:0] km_elem_bytes_slice = fb_data_r[km_rd_bit +: 64];
    wire [SMEM_DATAW-1:0] km_elem_data_shifted =
        SMEM_DATAW'(km_elem_bytes_slice) << ({3'b000, km_in_word_off} << 3);

    wire [SMEM_DATAW-1:0] fb_word_data = scatter ? km_elem_data_shifted
                                                 : fb_data_r[SMEM_DATAW-1:0];

    // K-major byteen: `elem_bytes` contiguous bytes at km_in_word_off.
    wire [SMEM_WORD_SIZE-1:0] km_elem_mask_raw =
        SMEM_WORD_SIZE'((SMEM_WORD_SIZE'(1) << fb_copy_r.elem_bytes) - SMEM_WORD_SIZE'(1));
    wire [SMEM_WORD_SIZE-1:0] km_byteen = km_elem_mask_raw << km_in_word_off;

    wire [SMEM_WORD_SIZE-1:0] rm_byteen;
    for (genvar i = 0; i < SMEM_WORD_SIZE; ++i) begin : g_byteen
        wire byte_has_data = (FILL_W'(i) < fb_level_r);
        if (i < SMEM_WORD_SIZE - 1) begin : g_with_offset
            wire byte_is_offset = is_first_word && (SMEM_OFF_W'(i) < fb_byte_offset_r);
            assign rm_byteen[i] = byte_has_data && !byte_is_offset;
        end else begin : g_no_offset
            assign rm_byteen[i] = byte_has_data;
        end
    end
    wire [SMEM_WORD_SIZE-1:0] fb_word_byteen = scatter ? km_byteen : rm_byteen;

    // ════════════════════════════════════════════════════════════════════
    // sw-channel accept + load scheduling
    // ════════════════════════════════════════════════════════════════════
    //
    // The arriving sw CL takes one of two paths:
    //   (a) Capture into pend (the 1-deep skid; loaded into fb on the next
    //       fill-empty boundary). All non-deferred CLs use this path.
    //   (b) Capture into defer_*_r (it's the `last` CL of a copy alone in the engine and we still have
    //       other CLs outstanding to drain first).
    //
    // Promotion from defer_*_r to fb fires when the last drain leaves only the
    // deferred CL outstanding.

    wire sw_is_last_defer = in_valid && in_line.last && ~in_line.pipe && (sw_outstanding > SEQ_W'(1));
    wire can_defer        = sw_is_last_defer && ~defer_valid_r;

    // The pend slot refills in the cycle its line moves on: a line per cycle.
    wire use_pend_for_fb;
    wire can_capture_pend = ~pend_valid_r || use_pend_for_fb;

    //   - If sw is the last-to-defer: defer is empty → accept.
    //   - Else: pend can capture → accept.
    assign in_ready = pf_q || (sw_is_last_defer ? can_defer : can_capture_pend);

    wire sw_accept     = in_valid && in_ready;
    wire sw_defer_path = sw_accept && sw_is_last_defer && ~pf_q;
    wire sw_pend_path  = sw_accept && ~sw_is_last_defer && ~pf_q;

    // Deferred-CL promotion to fb: fires when fb is emptying and we are
    // about to be down to 1 outstanding (= just the deferred).
    // Equivalent: sw_outstanding == 2 && drain_emptying_now, or
    // sw_outstanding == 1 with fb idle (no other CL in flight).
    // Tiled loads additionally wait for the slot's dest-addr calc pipeline
    // (2 cycles after capture) to complete.
    wire pend_addr_ok  = pend_addr_rdy_r;
    wire defer_addr_ok = defer_addr_rdy_r;

    wire promote_defer = defer_valid_r && defer_addr_ok && fb_will_be_empty && ~pend_valid_r
                      && ((sw_outstanding == SEQ_W'(1))
                          || (sw_outstanding == SEQ_W'(2) && drain_emptying_now));

    // pend → fb load (existing pend has data ready, fb emptying).
    wire load_pend_to_fb = pend_valid_r && pend_addr_ok && fb_will_be_empty;

    // ════════════════════════════════════════════════════════════════════
    // fb-load source select (pend preferred over a promoted defer) + metadata.
    // ════════════════════════════════════════════════════════════════════
    assign use_pend_for_fb = load_pend_to_fb;
    wire use_defer_for_fb = promote_defer && ~use_pend_for_fb;
    wire fb_load_now      = use_pend_for_fb || use_defer_for_fb;

    // Apply the coarse whole-word shift the capture stage deferred; with the fine
    // shift already in pend/defer this fully positions the payload.
    wire [FILL_CAP*8-1:0]      fb_load_fine            = use_pend_for_fb ? pend_data_r : defer_data_r;
    wire [COARSE_W-1:0]        fb_load_coarse          = use_pend_for_fb ? pend_coarse_r : defer_coarse_r;
    wire [FILL_CAP*8-1:0]      fb_load_data            = fb_load_fine >> {fb_load_coarse, {SMEM_DATAW_LOG{1'b0}}};
    wire [DXA_SMEM_ADDR_W-1:0] fb_load_smem_byte_addr  = use_pend_for_fb ? pend_smem_byte_addr_r : defer_smem_byte_addr_r;
    wire [CL_OFF_BITS:0]       fb_load_valid_length    = use_pend_for_fb ? pend_valid_length_r : defer_valid_length_r;
    wire [TAG_W-1:0]           fb_load_tag             = use_pend_for_fb ? pend_tag_r : defer_tag_r;
    wire                       fb_load_last            = use_pend_for_fb ? pend_last_r : 1'b1; // promoted defer is the last
    wire [DXA_SMEM_ADDR_W-1:0] fb_load_dest_addr       = use_pend_for_fb ? pend_dest_addr_r : defer_dest_addr_r;
    wire [15:0]                fb_load_n_in            = use_pend_for_fb ? pend_n_in_r : defer_n_in_r;

    wire [SMEM_OFF_W-1:0]      new_smem_byte_off = fb_load_smem_byte_addr[SMEM_OFF_W-1:0];
    wire [SMEM_ADDR_WIDTH-1:0] new_start_word    = SMEM_ADDR_WIDTH'(fb_load_smem_byte_addr >> SMEM_OFF_W);
    //   Row-major fill level = leading-offset padding + valid bytes.
    //   K-major fill level   = exactly valid_length (each elem drained alone).
    wire [FILL_W-1:0]          new_fill_level    =
        pend_drain_r.scatter ? FILL_W'(fb_load_valid_length)
                : (FILL_W'(new_smem_byte_off) + FILL_W'(fb_load_valid_length));

    // Positioning drops the CL byte_offset and lands bytes at their destination;
    // POS_BIAS keeps the amount non-negative. sw_pos_amt splits into fine
    // (capture) + coarse (fb-load), bit-identical to the one byte-shift but with
    // neither stage barreling the full FILL_CAP.
    localparam POS_BIAS = SMEM_WORD_SIZE - 1;
    // Positioning amount = POS_BIAS (≤ SMEM_WORD_SIZE-1) + byte_offset (≤ CL_SIZE-1),
    // less the SMEM in-word offset. With wide SMEM words (XLEN=64 → SMEM_WORD_SIZE
    // up to 256B) POS_BIAS+byte_offset exceeds 8 bits, so size to FILL_W to avoid
    // wrap (which would mis-shift word-aligned rows and drop their data).
    wire [SMEM_OFF_W-1:0] sw_smem_off = in_line.smem_byte_addr[SMEM_OFF_W-1:0];
    wire [FILL_W-1:0] sw_pos_amt = in_scatter
        ? (FILL_W'(POS_BIAS) + FILL_W'(in_line.byte_offset))
        : ((FILL_W'(POS_BIAS) + FILL_W'(in_line.byte_offset)) - FILL_W'(sw_smem_off));
    // Fine = intra-word bytes (capture barrel); coarse = whole words (at fb-load).
    wire [SMEM_OFF_W-1:0] sw_fine_amt   = sw_pos_amt[SMEM_OFF_W-1:0];
    wire [COARSE_W-1:0]   sw_coarse_amt = COARSE_W'(sw_pos_amt >> SMEM_OFF_W);
    // Per-CL element-0 tiled destination — the only place the full permute
    // runs; drain beats advance fb_byte_addr_r by the precomputed step/wrap
    // constants. The permute is deeper than one cycle (two nested shift-add
    // trees), so it is pipelined over two: stage 1 decomposes the (k, n)
    // captured the cycle before and folds every element-granular term into
    // an esize-scaled intra term; stage 2 shifts the block index by the
    // registered constant and sums with the base. Per-CL rate makes the
    // latency free (a CL drains over many beats); a tiled line leaves its
    // slot only with its address, so one shared pipeline serves both slots,
    // pend first.
    wire calc_pend  = pend_calc_r;
    wire calc_defer = defer_calc_r && ~pend_calc_r;
    wire [15:0] calc_k = calc_pend ? pend_k_r : defer_k_r;
    wire [15:0] calc_n = calc_pend ? pend_n_r : defer_n_r;

    wire [15:0] ratio_mask_w = (16'd1 << pend_ccalc_r.lg_ratio) - 16'd1;
    wire [15:0] ktck_mask_w  = (16'd2 << pend_ccalc_r.lg_tcN) - 16'd1;
    wire [15:0] kw_mask_w    = (16'd1 << pend_ccalc_r.lg_bkK) - 16'd1;
    wire [15:0] calc_n_blk   = calc_n >> pend_ccalc_r.lg_tcN;
    wire [15:0] calc_n_in    = calc_n & pend_drain_r.tcn_mask;
    wire [15:0] f_k_word     = calc_k >> pend_ccalc_r.lg_ratio;
    wire [15:0] f_elem       = calc_k & ratio_mask_w;
    wire [15:0] f_k_blk      = f_k_word >> (pend_ccalc_r.lg_tcN + 4'd1);
    wire [15:0] f_kw_in      = f_k_word & ktck_mask_w;
    wire [15:0] b_k_blk      = calc_k >> pend_ccalc_r.lg_bkK;
    wire [15:0] b_r_in       = calc_k & kw_mask_w;

    wire [15:0] calc_k_blk = pend_ccalc_r.flat ? f_k_blk : b_k_blk;
    wire [31:0] calc_blk_w   = (32'(calc_k_blk) << pend_ccalc_r.lg_nsteps) + 32'(calc_n_blk);
    wire [31:0] calc_intra_w = pend_ccalc_r.flat
        ? (((((32'(f_kw_in) << pend_ccalc_r.lg_tcN) + 32'(calc_n_in)) << pend_ccalc_r.lg_ratio) + 32'(f_elem)) << pend_ccalc_r.esize)
        : (((32'(calc_n_in) << pend_ccalc_r.lg_bkK) + 32'(b_r_in)) << pend_ccalc_r.esize);

    reg [31:0] calc_blk_r, calc_intra_r;
    reg        calc2_valid_r, calc2_pend_r;
    wire [DXA_SMEM_ADDR_W-1:0] calc_dest_addr = pend_ccalc_r.smem_base
        + DXA_SMEM_ADDR_W'((calc_blk_r << pend_ccalc_r.sh2) + calc_intra_r);

    wire [15:0] sw_n_in = in_line.n_base & in_tcn_mask;

    wire [GMEM_DATAW-1:0] sw_payload      = in_line.oob ? cfill_replicated : in_line.data;
    wire [FILL_CAP*8-1:0] sw_padded       = (FILL_CAP*8)'(sw_payload) << (POS_BIAS*8);
    // Capture applies the fine shift only; coarse follows at fb-load.
    wire [FILL_CAP*8-1:0] sw_fine_shifted = (in_line.valid_length != 0)
        ? (sw_padded >> {sw_fine_amt, 3'b000}) : '0;

    // ════════════════════════════════════════════════════════════════════
    // Sequential update
    // ════════════════════════════════════════════════════════════════════
    always @(posedge clk) begin
        if (reset || transfer_start) begin
            pend_valid_r     <= 1'b0;
            defer_valid_r    <= 1'b0;
            pend_calc_r      <= 1'b0;
            defer_calc_r     <= 1'b0;
            pend_addr_rdy_r  <= 1'b0;
            defer_addr_rdy_r <= 1'b0;
            calc2_valid_r    <= 1'b0;
            fb_active_r      <= 1'b0;
            fb_data_r        <= '0;
            fb_level_r       <= '0;
            fb_word_addr_r   <= '0;
            fb_byte_offset_r <= '0;
            fb_start_word_r  <= '0;
            fb_byte_addr_r   <= '0;
            km_rd_off_r      <= '0;
            fb_n_in_r        <= '0;
            fb_n_wrap_r      <= 1'b0;
            fb_tag_r         <= '0;
            fb_last_r        <= 1'b0;
        end else begin
            // ── Drain advance (mid-CL beat) ──
            if (drain_fire && ~drain_will_empty) begin
                if (scatter) begin
                    // Read pointer advances; fb_data_r is NOT shifted. K-major
                    // strides the dest uniformly; tiled advances it by the
                    // in-block/wrap constant selected by the registered flag.
                    km_rd_off_r    <= km_rd_off_r + CL_OFF_BITS'(fb_gth_r ? fb_copy_r.rd_step : 7'(fb_copy_r.elem_bytes));
                    fb_level_r     <= fb_level_r - drain_q_bytes;
                    fb_byte_addr_r <= fb_byte_addr_r
                        + (fb_copy_r.tiled ? (fb_n_wrap_r ? fb_copy_r.tiled_wrap : fb_copy_r.tiled_step)
                                           : fb_copy_r.stride);
                    fb_n_in_r      <= fb_n_wrap_r ? 16'd0 : (fb_n_in_r + 16'd1);
                    fb_n_wrap_r    <= ((fb_n_wrap_r ? 16'd0 : (fb_n_in_r + 16'd1)) == fb_copy_r.tcn_mask);
                end else begin
                    // Row-major: fixed whole-word shift (free), per-beat slice
                    // is the low SMEM_DATAW bits.
                    fb_data_r      <= fb_data_r >> SMEM_DATAW;
                    fb_level_r     <= fb_level_r - FILL_W'(SMEM_WORD_SIZE);
                    fb_word_addr_r <= fb_word_addr_r + SMEM_ADDR_WIDTH'(1);
                end
            end

            // ── Load fill buffer with the next CL ──
            //   fb_load_data is already fully positioned (fine from pend/defer +
            //   coarse applied above), so this is a plain register load.
            if (fb_load_now) begin
                fb_data_r        <= fb_load_data;
                fb_level_r       <= new_fill_level;
                fb_word_addr_r   <= new_start_word;
                fb_byte_offset_r <= new_smem_byte_off;
                fb_start_word_r  <= new_start_word;
                fb_copy_r        <= pend_drain_r;
                fb_byte_addr_r   <= pend_drain_r.tiled ? fb_load_dest_addr : fb_load_smem_byte_addr;
                km_rd_off_r      <= '0;
                fb_n_in_r        <= fb_load_n_in;
                fb_n_wrap_r      <= (fb_load_n_in == pend_drain_r.tcn_mask);
                fb_tag_r         <= fb_load_tag;
                fb_last_r        <= fb_load_last;
                fb_active_r      <= 1'b1;
                fb_gth_r         <= use_pend_for_fb ? pend_gth_r : defer_gth_r;
            end else if (drain_emptying_now) begin
                fb_data_r   <= '0;
                fb_level_r  <= '0;
                fb_active_r <= 1'b0;
            end

            // ── Per-CL dest-addr calc pipeline: stage-1 issue, stage-2 land ──
            calc2_valid_r <= calc_pend || calc_defer;
            calc2_pend_r  <= calc_pend;
            if (calc_pend || calc_defer) begin
                calc_blk_r   <= calc_blk_w;
                calc_intra_r <= calc_intra_w;
            end
            if (calc_pend) begin
                pend_calc_r <= 1'b0;
            end else if (calc_defer) begin
                defer_calc_r <= 1'b0;
            end
            if (calc2_valid_r) begin
                if (calc2_pend_r) begin
                    pend_dest_addr_r <= calc_dest_addr;
                    pend_addr_rdy_r  <= 1'b1;
                end else begin
                    defer_dest_addr_r <= calc_dest_addr;
                    defer_addr_rdy_r  <= 1'b1;
                end
            end

            if (sw_defer_path || sw_pend_path) begin
                pend_drain_r <= in_drain;
                pend_ccalc_r <= in_calc;
            end

            // ── pend slot management ──
            if (sw_pend_path) begin
                pend_tag_r            <= in_line.tag;
                pend_smem_byte_addr_r <= in_line.smem_byte_addr;
                pend_valid_length_r   <= in_line.valid_length;
                pend_last_r           <= in_line.last;
                pend_data_r           <= sw_fine_shifted;
                pend_coarse_r         <= sw_coarse_amt;
                pend_k_r              <= in_line.k_row;
                pend_n_r              <= in_line.n_base;
                pend_n_in_r           <= sw_n_in;
                pend_calc_r           <= in_tiled;
                pend_addr_rdy_r       <= ~in_tiled;
                pend_valid_r          <= 1'b1;
                pend_gth_r            <= in_gather && ~in_line.oob;
            end else if (use_pend_for_fb) begin
                pend_valid_r <= 1'b0;
            end

            // ── defer slot management ──
            if (sw_defer_path) begin
                defer_tag_r            <= in_line.tag;
                defer_smem_byte_addr_r <= in_line.smem_byte_addr;
                defer_valid_length_r   <= in_line.valid_length;
                defer_data_r           <= sw_fine_shifted;
                defer_coarse_r         <= sw_coarse_amt;
                defer_k_r              <= in_line.k_row;
                defer_n_r              <= in_line.n_base;
                defer_n_in_r           <= sw_n_in;
                defer_calc_r           <= in_tiled;
                defer_addr_rdy_r       <= ~in_tiled;
                defer_valid_r          <= 1'b1;
                defer_gth_r            <= in_gather && ~in_line.oob;
            end else if (use_defer_for_fb) begin
                defer_valid_r <= 1'b0;
            end
        end
    end

    // ════════════════════════════════════════════════════════════════════
    // Resource release (per-tag, OOO)
    // ════════════════════════════════════════════════════════════════════
    wire drain_complete = drain_fire && drain_will_empty;

    // A prefetch is done when its last line is taken and no other is left.
    reg pf_last_seen_r;
    always @(posedge clk) begin
        if (reset || transfer_start) begin
            pf_last_seen_r <= 1'b0;
        end else if (pf_q && ((sw_accept && in_line.last) || pf_end)) begin
            pf_last_seen_r <= 1'b1;
        end
    end
    wire pf_seen = in_line.last || pf_last_seen_r || pf_end;
    wire pf_done = pf_q && ((sw_accept && (sw_outstanding == SEQ_W'(1)) && pf_seen)
                         || (pf_end && (sw_outstanding == SEQ_W'(0))));
    assign release_en  = pf_q ? sw_accept : drain_complete;
    assign release_tag = pf_q ? in_line.tag : fb_tag_r;
    assign drain_pipe  = fb_copy_r.pipe && ~pf_q;
    assign drain_ctx   = fb_copy_r.ctx;

    // ════════════════════════════════════════════════════════════════════
    // SMEM write output (with optional multicast replay)
    // ════════════════════════════════════════════════════════════════════
    wire                       smem_wr_valid;
    wire [SMEM_ADDR_WIDTH-1:0] smem_wr_addr;
    wire                       smem_wr_last_pkt;

    // LOG2UP (not CLOG2): NUM_WARPS=1 would make CLOG2 0 and the index vector
    // [-1:0]. VX_priority_encoder.index_out is `LOG2UP(N)` wide — match it.
    localparam MC_NW_BITS = `LOG2UP(`VX_CFG_NUM_WARPS);
    // A descriptor stride rounds up to where the dispatcher starts a slot.
    localparam MC_STRIDE_ALIGN = `VX_CFG_LMEM_SLOT_ALIGN;
    wire [31:0] desc_stride = (smem_stride + 32'(MC_STRIDE_ALIGN - 1)) & ~32'(MC_STRIDE_ALIGN - 1);
    // A cluster multicast walks the ranks of its mask, a legacy one the
    // issuer's consecutive slots.
    localparam MC_W = `MAX(`VX_CFG_NUM_WARPS, DLMEM_MAX_CLUSTER);
    wire mc_cluster = active_compl.cluster;
    wire [MC_W-1:0] replay_mask = mc_cluster ? MC_W'(active_compl.mask) : MC_W'(cta_mask);
    // The issuing core's, whose block the transfer came from.
    wire [`VX_CFG_LMEM_LOG_SIZE:0] own_stride;
    if (`VX_CFG_SOCKET_SIZE > 1) begin : g_own_stride
        assign own_stride = slot_stride[active_core_id[`CLOG2(`VX_CFG_SOCKET_SIZE)-1:0]];
    end else begin : g_own_stride
        assign own_stride = slot_stride[0];
    end
    wire [31:0] tbl_stride = mc_cluster ? 32'(own_stride) : desc_stride;
    localparam MC_BITS = `LOG2UP(MC_W);

    // ════════════════════════════════════════════════════════════════════
    // Pipelined multicast replay control
    // ════════════════════════════════════════════════════════════════════
    // The mask and strides are stable per transfer, so the replay walk is a
    // deterministic iteration over the set bits of a fixed mask in increasing
    // order. The priority encoder and the receiver lookups are kept in the
    // register-input path; only registered control reaches the drain-ready
    // feedback, so smem_wr_ready_internal does not traverse the PE.
    reg  [MC_W-1:0]              replay_vec_r;       // active remaining mask
    reg  [MC_BITS-1:0]           replay_next_idx_r;  // PE index of replay_vec_r
    reg  [MC_W-1:0]              replay_onehot_r;    // PE onehot of replay_vec_r
    reg                          replay_has_rem_r;   // PE valid of replay_vec_r
    reg                          replay_is_last_r;   // replay_vec_r is one bit
    // The serviced receiver's word offset from the transfer's base address.
    reg  [SMEM_ADDR_WIDTH-1:0]   beat_offset_r;

    wire [MC_BITS-1:0]     replay_next_idx      = replay_next_idx_r;
    wire                   replay_has_remaining = replay_has_rem_r;
    wire                   replay_is_last       = replay_is_last_r;

    wire mc_write_valid = transfer_active && drain_valid
                       && (!is_multicast || replay_has_remaining);
    wire mc_write_fire = mc_write_valid && smem_bus_if.req_ready;
    assign smem_wr_ready_internal = is_multicast
        ? (smem_bus_if.req_ready && (!replay_has_remaining || replay_is_last))
        : smem_bus_if.req_ready;

    // Next-cycle replay mask: clear the bit that fires this beat, reload
    // the mask at word boundaries (after the last receiver) and whenever the
    // engine is idle, so the first beat of any word starts from the full mask
    // without a reload bubble (reproduces the old combinational reload_now).
    wire replay_beat_fire = mc_write_fire && replay_has_remaining;
    wire [MC_W-1:0] replay_vec_next =
          ~drain_valid      ? replay_mask                       // idle: keep primed
        : ~replay_beat_fire ? replay_vec_r                      // stalled mid-word
        : replay_is_last    ? replay_mask                       // word done: reload
        :                     (replay_vec_r & ~replay_onehot_r); // advance in word

    // Pre-decode the next mask for the registered control.
    wire [MC_BITS-1:0]           replay_idx_next;
    wire [MC_W-1:0]              replay_onehot_next;
    wire                         replay_hasrem_next;
    VX_priority_encoder #(
        .N (MC_W)
    ) replay_pe (
        .data_in    (replay_vec_next),
        .onehot_out (replay_onehot_next),
        .index_out  (replay_idx_next),
        .valid_out  (replay_hasrem_next)
    );
    wire replay_islast_next = replay_hasrem_next
                           && (replay_vec_next == replay_onehot_next);

    // Word offset of each slot index from slot 0: legacy receiver i sits i
    // descriptor strides past the issuer, a cluster rank at its slot's base.
    // Both strides are whole DMA words, so the byte->word shift is lossless.
    // Constant multiples, rebuilt every cycle from the per-transfer stride,
    // keep any multiply off the beat path.
    wire [SMEM_ADDR_WIDTH-1:0] stride_words = SMEM_ADDR_WIDTH'(tbl_stride >> SMEM_OFF_W);
    reg  [`VX_CFG_NUM_WARPS-1:0][SMEM_ADDR_WIDTH-1:0] off_tbl_r;
    always @(posedge clk) begin
        for (integer i = 0; i < `VX_CFG_NUM_WARPS; ++i) begin
            off_tbl_r[i] <= SMEM_ADDR_WIDTH'(i) * stride_words;
        end
    end
    dxa_mc_peer_t peer_next;
    assign peer_next = active_compl.peers[`LOG2UP(DLMEM_MAX_CLUSTER)'(replay_idx_next)];
    wire [MC_NW_BITS-1:0] off_idx_next = mc_cluster ? MC_NW_BITS'(peer_next.slot) : MC_NW_BITS'(replay_idx_next);
    wire [SMEM_ADDR_WIDTH-1:0] beat_offset_next = off_tbl_r[off_idx_next];
    // The serviced cluster receiver and its mbarrier, at the issuer's
    // block-relative offset in the receiver's block.
    `STATIC_ASSERT (SMEM_OFF_W >= 3, ("invalid parameter"))
    dxa_mc_peer_t            cur_peer_r;
    reg [DXA_MBAR_OFF_W-1:0] cur_mbar_r;
    wire [DXA_MBAR_OFF_W-1:0] mbar_next = DXA_MBAR_OFF_W'(32'(beat_offset_next) << (SMEM_OFF_W - 3))
                                        + active_compl.mbar_off;

    always @(posedge clk) begin
        if (reset || transfer_start) begin
            replay_vec_r      <= replay_mask;
            replay_next_idx_r <= '0;
            replay_onehot_r   <= '0;
            replay_has_rem_r  <= 1'b0;
            replay_is_last_r  <= 1'b0;
            beat_offset_r     <= '0;
        end else if (transfer_active && is_multicast) begin
            replay_vec_r      <= replay_vec_next;
            replay_next_idx_r <= replay_idx_next;
            replay_onehot_r   <= replay_onehot_next;
            replay_has_rem_r  <= replay_hasrem_next;
            replay_is_last_r  <= replay_islast_next;
            beat_offset_r     <= beat_offset_next;
        end
        if (transfer_active && is_multicast) begin
            cur_peer_r <= peer_next;
            cur_mbar_r <= mbar_next;
        end
    end

    // Base word addr per beat: km_word_addr in K-major (per-elem scatter),
    // fb_word_addr_r in row-major (streamed). Replay adds the serviced
    // receiver's offset.
    wire [SMEM_ADDR_WIDTH-1:0] swz_base_w = SMEM_ADDR_WIDTH'(fb_copy_r.blk_base >> SMEM_OFF_W);
    wire [1:0] swz_sel = fb_copy_r.swizzle;
    wire [SMEM_ADDR_WIDTH-1:0] base_word_addr = scatter ? km_word_addr : fb_word_addr_r;
`ifdef VX_CFG_EXT_TCU_ENABLE
    // Swizzle on the block-relative word: the XOR's bits above the word
    // move the word, those inside it swap its 16-byte chunks. A word wider
    // than 128 bytes holds whole 128-byte rows, each with its own XOR, and
    // is never moved. The replay adds the receivers' offsets after.
    localparam SWZ_TOP    = (SMEM_OFF_W < 7) ? SMEM_OFF_W : 7;
    localparam SWZ_STAGES = (SWZ_TOP > 4) ? (SWZ_TOP - 4) : 0;
    localparam SWZ_ROWS   = (SMEM_OFF_W > 7) ? (1 << (SMEM_OFF_W - 7)) : 1;
    wire [SMEM_ADDR_WIDTH-1:0] swz_rel = base_word_addr - swz_base_w;
    wire [2:0] swz_m  = (swz_sel == 2'd1) ? 3'b001 : (swz_sel == 2'd2) ? 3'b011 : (swz_sel == 2'd3) ? 3'b111 : 3'b000;
    wire [SWZ_ROWS-1:0][2:0] swz_rv;
    if (SMEM_OFF_W > 7) begin : g_swz_rows
        // Each row's index from its byte offset, so a block base need only
        // be 128-byte aligned.
        wire [2:0] base_row = 3'(fb_copy_r.blk_base >> 7);
        for (genvar r = 0; r < SWZ_ROWS; ++r) begin : g_row
            assign swz_rv[r] = (3'({base_word_addr, (SMEM_OFF_W-7)'(r)}) - base_row) & swz_m;
        end
    end else begin : g_swz_word
        wire [SMEM_ADDR_WIDTH+SMEM_OFF_W-1:0] swz_rel_b = {swz_rel, SMEM_OFF_W'(0)};
        assign swz_rv[0] = 3'(swz_rel_b >> 7) & swz_m;
    end
    wire [6:0] swz_x  = {swz_rv[0], 4'b0000};
    wire [SMEM_ADDR_WIDTH-1:0] swz_word = swz_base_w + (swz_rel ^ SMEM_ADDR_WIDTH'(swz_x >> SMEM_OFF_W));
    wire [SWZ_STAGES:0][SMEM_DATAW-1:0]     swz_d;
    wire [SWZ_STAGES:0][SMEM_WORD_SIZE-1:0] swz_e;
    assign swz_d[0] = fb_word_data;
    assign swz_e[0] = fb_word_byteen;
    for (genvar t = 0; t < SWZ_STAGES; ++t) begin : g_swz
        for (genvar i = 0; i < SMEM_WORD_SIZE; ++i) begin : g_bytes
            localparam J = i ^ (1 << (4 + t));
            assign swz_d[t+1][i*8 +: 8] = swz_rv[i / 128][t] ? swz_d[t][J*8 +: 8] : swz_d[t][i*8 +: 8];
            assign swz_e[t+1][i]        = swz_rv[i / 128][t] ? swz_e[t][J] : swz_e[t][i];
        end
    end
`else
    // Swizzle on the block-relative word: the XOR's bits above the word
    // move the word, those inside it swap its 16-byte chunks. The replay
    // adds the receivers' offsets after.
    localparam SWZ_TOP    = (SMEM_OFF_W < 7) ? SMEM_OFF_W : 7;
    localparam SWZ_STAGES = (SWZ_TOP > 4) ? (SWZ_TOP - 4) : 0;
    wire [SMEM_ADDR_WIDTH-1:0] swz_rel = base_word_addr - swz_base_w;
    wire [SMEM_ADDR_WIDTH+SMEM_OFF_W-1:0] swz_rel_b = {swz_rel, SMEM_OFF_W'(0)};
    wire [2:0] swz_m  = (swz_sel == 2'd1) ? 3'b001 : (swz_sel == 2'd2) ? 3'b011 : (swz_sel == 2'd3) ? 3'b111 : 3'b000;
    wire [2:0] swz_xv = 3'(swz_rel_b >> 7) & swz_m;
    wire [6:0] swz_x  = {swz_xv, 4'b0000};
    wire [SMEM_ADDR_WIDTH-1:0] swz_word = swz_base_w + (swz_rel ^ SMEM_ADDR_WIDTH'(swz_x >> SMEM_OFF_W));
    wire [SWZ_STAGES:0][SMEM_DATAW-1:0]     swz_d;
    wire [SWZ_STAGES:0][SMEM_WORD_SIZE-1:0] swz_e;
    assign swz_d[0] = fb_word_data;
    assign swz_e[0] = fb_word_byteen;
    for (genvar t = 0; t < SWZ_STAGES; ++t) begin : g_swz
        for (genvar i = 0; i < SMEM_WORD_SIZE; ++i) begin : g_bytes
            localparam J = i ^ (1 << (4 + t));
            assign swz_d[t+1][i*8 +: 8] = swz_x[4 + t] ? swz_d[t][J*8 +: 8] : swz_d[t][i*8 +: 8];
            assign swz_e[t+1][i]        = swz_x[4 + t] ? swz_e[t][J] : swz_e[t][i];
        end
    end
`endif
    wire [SMEM_ADDR_WIDTH-1:0] replay_addr  = swz_word + beat_offset_r;
    // Only the low SMEM_ADDR_WIDTH+SMEM_OFF_W bits of the stride are used.
    `UNUSED_VAR (tbl_stride)
    // The stride is LMEM-bounded: its high bits, if any, are zero.
    if (DXA_SMEM_ADDR_W < 16) begin : g_stride_hi_unused
        `UNUSED_VAR (in_copy.per_lane_stride_bytes[15:DXA_SMEM_ADDR_W])
    end

    assign smem_wr_valid   = mc_write_valid;
    assign smem_wr_addr    = is_multicast ? replay_addr : swz_word;
    assign smem_req_fire   = mc_write_fire;

    wire is_last_drain = (fb_copy_r.pipe ? drain_ctx_last : fb_last_r) && drain_will_empty;
    assign smem_wr_last_pkt = is_last_drain && (!is_multicast || replay_is_last);

    // Completion attr: bar_stride hardcoded to 1.
    // Use mc_write_valid (not mc_write_fire) to break a UNOPTFLAT loop:
    // mc_write_fire = mc_write_valid && smem_bus_if.req_ready, and using
    // it on the request side closes a comb cycle through the downstream
    // LMEM arbiter. Attr is sampled by the receiver only when req_valid
    // && req_ready, so qualifying with req_ready here is redundant.
    wire smem_wr_attr_last = fb_copy_r.notify && (
        is_multicast ? (mc_write_valid && is_last_drain) : smem_wr_last_pkt);
    wire [BAR_ADDR_W-1:0] smem_wr_attr_bar = is_multicast
        ? BAR_ADDR_W'(fb_copy_r.bar_addr + (BAR_ADDR_W'(replay_next_idx) << NB_BITS))
        : fb_copy_r.bar_addr;

    // ════════════════════════════════════════════════════════════════════
    // SMEM bus wiring
    // ════════════════════════════════════════════════════════════════════
    assign smem_bus_if.req_valid       = smem_wr_valid;
    assign smem_bus_if.req_data.rw     = 1'b1;
    assign smem_bus_if.req_data.addr   = smem_wr_addr;
    assign smem_bus_if.req_data.data   = swz_d[SWZ_STAGES];
    assign smem_bus_if.req_data.byteen = swz_e[SWZ_STAGES];
    // A cluster multicast's receivers each take their last beat with their
    // own block, mbarrier and route; any other mbarrier transfer has one.
    dxa_lmem_attr_t smem_wr_attr;
    assign smem_wr_attr.last     = smem_wr_attr_last;
    assign smem_wr_attr.mode     = fb_copy_r.c_mode;
    assign smem_wr_attr.payload  = fb_copy_r.c_mode ? DXA_ATTR_PAYLOAD_W'(mc_cluster ? cur_mbar_r : fb_copy_r.c_mbar_off)
                                                     : DXA_ATTR_PAYLOAD_W'(smem_wr_attr_bar);
    assign smem_wr_attr.tx_bytes = fb_copy_r.c_tx_bytes;
    assign smem_wr_attr.slot     = mc_cluster ? cur_peer_r.slot   : fb_copy_r.c_slot;
    assign smem_wr_attr.gen      = mc_cluster ? cur_peer_r.gen    : fb_copy_r.c_gen;
    assign smem_wr_attr.remote   = mc_cluster ? cur_peer_r.remote : active_compl.remote;
    assign smem_wr_attr.dst_core = mc_cluster ? cur_peer_r.core   : fb_copy_r.c_dst_core;
    assign smem_bus_if.req_data.attr   = smem_wr_attr;
    assign smem_bus_if.req_data.tag.uuid  = fb_copy_r.uuid;   // tag DXA write with its issuing uuid
    assign smem_bus_if.req_data.tag.value = SMEM_TAG_VALUE_W'(fb_copy_r.core_id) << ENGINE_VALUE_W;
    assign smem_bus_if.rsp_ready       = 1'b0;

    `UNUSED_VAR (smem_bus_if.rsp_valid)
    `UNUSED_VAR (smem_bus_if.rsp_data)

    // ════════════════════════════════════════════════════════════════════
    // Completion tracking
    // ════════════════════════════════════════════════════════════════════
    reg [31:0] wr_count_r;

    always @(posedge clk) begin
        if (reset || transfer_start) begin
            wr_count_r <= '0;
        end else if (smem_req_fire) begin
            wr_count_r <= wr_count_r + 32'd1;
        end
    end

    assign wr_done_count = wr_count_r;
    assign transfer_done = transfer_active && (pf_q ? pf_done : (~fb_copy_r.pipe && smem_req_fire && smem_wr_last_pkt));

`ifdef PERF_ENABLE
    reg [31:0] wrp_total_lmem_writes_r;
    always @(posedge clk) begin
        if (reset || transfer_start) begin
            wrp_total_lmem_writes_r <= '0;
        end else if (smem_req_fire) begin
            wrp_total_lmem_writes_r <= wrp_total_lmem_writes_r + 32'd1;
        end
    end
    assign perf_lmem_writes = wrp_total_lmem_writes_r + 32'(smem_req_fire);
`endif

`ifdef DBG_TRACE_DXA
    always @(posedge clk) begin
        if (~reset) begin
            if (sw_accept) begin
                $write("DXA_PIPE,%0d,SW_RX,tag=%0d,oob=%0d,last=%0d,path=%s\n",
                    $time, in_line.tag, in_line.oob, in_line.last,
                    sw_defer_path ? "defer" : "pend");
            end
            if (smem_req_fire) begin
                $write("DXA_PIPE,%0d,SMEM_WR,addr=0x%0h,byteen=0x%0h,last=%0d\n",
                    $time, smem_wr_addr, swz_e[SWZ_STAGES], smem_wr_last_pkt);
            end
            if (smem_req_fire && mc_cluster) begin
                $write("DXA_TL,%0d,MC_BEAT,rank=%0d,remote=%0d,core=%0d,slot=%0d,addr=0x%0h,last=%0d,mbar=0x%0h\n",
                    $time, replay_next_idx, cur_peer_r.remote, cur_peer_r.core, cur_peer_r.slot,
                    smem_wr_addr, smem_wr_attr_last, cur_mbar_r);
            end
        end
    end
`endif

endmodule
