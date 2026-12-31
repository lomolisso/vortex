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

`ifndef VX_DXA_PKG_VH
`define VX_DXA_PKG_VH

`include "VX_define.vh"

package VX_dxa_pkg;

    import VX_gpu_pkg::*;

    // DXA local-memory path: one shared-memory port access, a native row.
    localparam DXA_LMEM_WORD_SIZE = LMEM_DMA_DATA_SIZE;
    localparam DXA_LMEM_ADDR_W = LMEM_DMA_ADDR_WIDTH;

    // A byte offset in an SM's shared memory.
    localparam DXA_SMEM_ADDR_W = `VX_CFG_LMEM_LOG_SIZE;

    localparam DXA_DESC_SLOT_BITS = `CLOG2(`VX_DCR_DXA_DESC_COUNT);
    localparam DXA_DESC_SLOT_W    = `UP(DXA_DESC_SLOT_BITS);
    // Tensor maps in global memory, cached beside the DCR slots: map entry e
    // is descriptor RAM index COUNT + e, tagged by the map's 64-byte line.
    localparam DXA_TMAP_ENTRIES   = `VX_CFG_TMAP_L1_ENTRIES;
    localparam DXA_TMAP_IDX_W     = `CLOG2(DXA_TMAP_ENTRIES);
    localparam DXA_TMAP_BYTES     = 128;
    localparam DXA_TMAP_ALIGN     = 6;
    localparam DXA_TMAP_TAG_W     = `VX_CFG_MEM_ADDR_WIDTH - DXA_TMAP_ALIGN;
    localparam DXA_DESC_ENTRIES   = `VX_DCR_DXA_DESC_COUNT + DXA_TMAP_ENTRIES;
    localparam DXA_DESC_ADDR_W    = `CLOG2(DXA_DESC_ENTRIES);
    // Map words past the slot encoding: stride bits 39:32 (byte i = dim i+1)
    // and {fill mode[4], element type[3:0]} (PTX tensormap element types).
    localparam DXA_TMAP_W_STRIDE_HI = 22;
    localparam DXA_TMAP_W_ETYPE     = 23;
    // What a map-naming request does at the queue head.
    localparam DXA_TM_USE      = 2'd0;
    localparam DXA_TM_PREFETCH = 2'd1;
    localparam DXA_TM_INVAL    = 2'd2;
    // A tensor reduction's type field: the map's element type.
    localparam DXA_RT_FROM_MAP = 4'd15;

    // Descriptor-meta field widths and bit offsets (offsets = running sum of the
    // widths). RTL-owned; the host/SimX encoder-decoder derive the same locally.
    localparam DXA_DESC_META_DIM_BITS        = 3;
    localparam DXA_DESC_META_ELEMSZ_BITS     = 2;
    localparam DXA_DESC_META_LAYOUT_BITS     = 2;
    localparam DXA_DESC_META_SWIZZLE_BITS    = 2;
    localparam DXA_DESC_META_INTERLEAVE_BITS = 2;
    localparam DXA_DESC_META_L2PROMO_BITS    = 2;
    localparam DXA_DESC_META_DIM_LSB        = 0;
    localparam DXA_DESC_META_ELEMSZ_LSB     = DXA_DESC_META_DIM_LSB + DXA_DESC_META_DIM_BITS;
    localparam DXA_DESC_META_LAYOUT_LSB     = DXA_DESC_META_ELEMSZ_LSB + DXA_DESC_META_ELEMSZ_BITS;
    localparam DXA_DESC_META_SWIZZLE_LSB    = DXA_DESC_META_LAYOUT_LSB + DXA_DESC_META_LAYOUT_BITS;
    localparam DXA_DESC_META_INTERLEAVE_LSB = DXA_DESC_META_SWIZZLE_LSB + DXA_DESC_META_SWIZZLE_BITS;
    localparam DXA_DESC_META_L2PROMO_LSB    = DXA_DESC_META_INTERLEAVE_LSB + DXA_DESC_META_INTERLEAVE_BITS;
    // Total descriptor-meta bit budget (running sum through the last field); the
    // encoder packs it into the 32-bit meta ABI word, checked in VX_dxa_setup.
    localparam DXA_DESC_META_TOTAL_BITS     = DXA_DESC_META_L2PROMO_LSB + DXA_DESC_META_L2PROMO_BITS;
    // Tile (0) or im2col (1) box, past the fields above.
    localparam DXA_DESC_META_IM2COL_LSB     = DXA_DESC_META_TOTAL_BITS;
    // A dim-0 element count: a tile0 or channelsPerPixel field.
    localparam DXA_N0_W = 17;
    // A signed outer coordinate: a 32-bit coordinate plus an im2col offset or
    // a box step, and an im2col corner up to size + upper + offset.
    localparam DXA_X_W  = 34;

    // A cluster rank's block, as a multicast receiver.
    typedef struct packed {
        logic                      remote;   // on another core than the issuer
        logic [DLMEM_CORE_W-1:0]   core;
        logic [NW_WIDTH-1:0]       slot;
        logic [DXA_CTA_GEN_W-1:0]  gen;      // a local receiver's slot generation
    } dxa_mc_peer_t;

    // Bulk async-groups: committed groups tracked per warp, and the open
    // group's sequence number that tags each operation.
    localparam DXA_BG_GROUPS = `VX_CFG_BULK_GROUPS;
    localparam DXA_BG_SEQ_W  = `CLOG2(DXA_BG_GROUPS);

    localparam DXA_BG_KIND_OP        = 2'd0;
    localparam DXA_BG_KIND_COMMIT    = 2'd1;
    localparam DXA_BG_KIND_WAIT      = 2'd2;
    localparam DXA_BG_KIND_WAIT_READ = 2'd3;

    // One per DXA instruction of a warp, at its send.
    typedef struct packed {
        logic [NW_WIDTH-1:0]       wid;
        logic [1:0]                kind;     // DXA_BG_KIND_*
        logic [4:0]                n;        // the wait's N
    } dxa_bg_evt_t;

    // A bulk_group operation's progress, back to its core.
    typedef struct packed {
        logic [NW_WIDTH-1:0]       wid;
        logic [DXA_BG_SEQ_W-1:0]   seq;
        logic                      read_done;   // its last LMEM source read returned
        logic                      write_done;  // its writes are performed
    } dxa_bg_compl_t;

    // Store family (funct3 5) kinds.
    localparam DXA_ST_BULK    = 3'd0;  // shared::cta -> global
    localparam DXA_ST_TENSOR  = 3'd1;
    localparam DXA_ST_RED_G   = 3'd2;  // bulk reduction into global memory
    localparam DXA_ST_RED_C   = 3'd3;  // bulk reduction into a cluster block
    localparam DXA_ST_RED_T   = 3'd4;  // tensor reduction into global memory

    // A store-family transfer: it reads the issuer's local memory at
    // smem_addr and writes, or reduces into, global memory or a block.
    typedef struct packed {
        logic                            en;
        logic [2:0]                      kind;      // DXA_ST_*
        amo_op_e                         amo_op;
        logic                            amo_uns;
        logic                            w8;        // 8-byte words (elements)
        logic [1:0]                      tsize;     // log2 of the type's bytes
        logic [HART_ID_WIDTH-1:0]        hart_id;
    } dxa_st_t;

    // A request naming a tensor map instead of a descriptor slot.
    typedef struct packed {
        logic                            en;
        logic [1:0]                      op;        // DXA_TM_*
        logic [DXA_TMAP_TAG_W-1:0]       addr;      // the map's address bits [MEM_ADDR_WIDTH-1:6]
        logic                            rt;        // a tensor reduction typed by the map
        logic [3:0]                      rop;       // and its op
    } dxa_tm_req_t;

    // Tensor-map level 2 (VX_tmap_l2): one per cluster, 128-B lines in L1-line sectors.
    localparam TMAP_L2_LOOKUP = 2'd0, TMAP_L2_FILL = 2'd1, TMAP_L2_INVAL = 2'd2, TMAP_L2_FLUSH = 2'd3;
    localparam TMAP_L2_HIT_K  = 2'd0, TMAP_L2_MISS_K = 2'd2, TMAP_L2_PRELOAD_K = 2'd3;

    typedef struct packed {
        logic [1:0]                          op;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0]   addr;   // LOOKUP/INVAL: the map; FILL: an L1 line; FLUSH: the window
        logic                                param;  // FILL from the parameter window
        logic [`VX_CFG_L1_LINE_SIZE*8-1:0]   data;
    } tmap_l2_req_t;

    // A lookup answers one beat per L1 line of the map, in order: HIT/PARAM
    // with the line, or MISS (last). PRELOAD tells port 0 to read the window.
    typedef struct packed {
        logic [1:0]                          kind;
        logic                                last;
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0]   addr;   // PRELOAD: the window
        logic [`VX_CFG_L1_LINE_SIZE*8-1:0]   data;
    } tmap_l2_rsp_t;

    // A reduction's op (0 add, 1 min, 2 max, 3 inc, 4 dec, 5 and, 6 or, 7 xor)
    // and type (0 b32/u32, 1 s32, 2 b64/u64, 3 s64, 4 f32, 5 f64, 6 f16, 7 bf16)
    // into a global reduction's legality, float need and cache atomic.
    function automatic logic dxa_red_ok_g(input logic [3:0] rop, input logic [3:0] typ);
        logic t_int32, t_int64, t_fp, t_h, op_bit, op_mm, op_id;
        t_int32 = (typ == 4'd0) || (typ == 4'd1);
        t_int64 = (typ == 4'd2) || (typ == 4'd3);
        t_fp    = (typ >= 4'd4) && (typ <= 4'd7);
        t_h     = (typ == 4'd6) || (typ == 4'd7);
        op_bit  = (rop >= 4'd5) && (rop <= 4'd7);
        op_mm   = (rop == 4'd1) || (rop == 4'd2);
        op_id   = (rop == 4'd3) || (rop == 4'd4);
        dxa_red_ok_g = op_bit ? ((typ == 4'd0) || (typ == 4'd2))
                     : op_mm  ? (t_int32 || t_int64 || t_h)
                     : (rop == 4'd0) ? ((typ <= 4'd2) || t_fp)
                     : op_id  ? (typ == 4'd0)
                     : 1'b0;
    endfunction

    function automatic logic dxa_red_fp(input logic [3:0] rop, input logic [3:0] typ);
        dxa_red_fp = ((typ >= 4'd4) && (typ <= 4'd7)) || (rop == 4'd3) || (rop == 4'd4);
    endfunction

    // The atomic fields of dxa_st_t; en, kind and hart_id are left 0.
    function automatic dxa_st_t dxa_red_st(input logic [3:0] rop, input logic [3:0] typ);
        logic t_int64, t_h;
        t_int64 = (typ == 4'd2) || (typ == 4'd3);
        t_h     = (typ == 4'd6) || (typ == 4'd7);
        dxa_red_st         = '0;
        dxa_red_st.amo_uns = (typ == 4'd0) || (typ == 4'd2);
        dxa_red_st.w8      = t_int64 || (typ == 4'd5);
        dxa_red_st.tsize   = t_h ? 2'd1 : ((t_int64 || (typ == 4'd5)) ? 2'd3 : 2'd2);
        case (rop)
        4'd1:    dxa_red_st.amo_op = AMO_OP_MIN;
        4'd2:    dxa_red_st.amo_op = AMO_OP_MAX;
        4'd5:    dxa_red_st.amo_op = AMO_OP_AND;
        4'd6:    dxa_red_st.amo_op = AMO_OP_OR;
        4'd7:    dxa_red_st.amo_op = AMO_OP_XOR;
        default: dxa_red_st.amo_op = AMO_OP_ADD;
        endcase
    `ifdef VX_CFG_EXT_FPAMO_ENABLE
        case (rop)
        4'd0: begin
            if ((typ == 4'd4) || (typ == 4'd5)) dxa_red_st.amo_op = AMO_OP_FADD;
            if (typ == 4'd6) dxa_red_st.amo_op = AMO_OP_FADD2;
            if (typ == 4'd7) dxa_red_st.amo_op = AMO_OP_FADD2_BF;
        end
        4'd1: begin
            if (typ == 4'd6) dxa_red_st.amo_op = AMO_OP_FMIN2;
            if (typ == 4'd7) dxa_red_st.amo_op = AMO_OP_FMIN2_BF;
        end
        4'd2: begin
            if (typ == 4'd6) dxa_red_st.amo_op = AMO_OP_FMAX2;
            if (typ == 4'd7) dxa_red_st.amo_op = AMO_OP_FMAX2_BF;
        end
        4'd3: dxa_red_st.amo_op = AMO_OP_INC;
        4'd4: dxa_red_st.amo_op = AMO_OP_DEC;
        default: ;
        endcase
    `endif
    endfunction

    // A map element type as a reduction type; DXA_RT_FROM_MAP when it has none.
    function automatic logic [3:0] dxa_tmap_red_type(input logic [3:0] et);
        case (et)
        4'd2:       dxa_tmap_red_type = 4'd0;   // u32
        4'd3:       dxa_tmap_red_type = 4'd1;   // s32
        4'd4:       dxa_tmap_red_type = 4'd2;   // u64
        4'd5:       dxa_tmap_red_type = 4'd3;   // s64
        4'd6:       dxa_tmap_red_type = 4'd6;   // f16
        4'd7, 4'd8: dxa_tmap_red_type = 4'd4;   // f32, f32.ftz
        4'd9:       dxa_tmap_red_type = 4'd5;   // f64
        4'd10:      dxa_tmap_red_type = 4'd7;   // bf16
        default:    dxa_tmap_red_type = DXA_RT_FROM_MAP;
        endcase
    endfunction

    // DXA request data — core → DXA control path.
    typedef struct packed {
        dxa_tm_req_t                     tm;
        dxa_st_t                         st;
        // A bulk_group operation (a store or a global reduction) and its group.
        logic                            bg;
        logic [DXA_BG_SEQ_W-1:0]         bg_seq;
        logic                            tload;        // funct3 2: a tensor load or prefetch
        logic                            bload;        // funct3 3: a global-to-LMEM bulk copy
        logic                            prefetch;     // reads only (tensor prefetch, funct3 4)
        logic [2:0][15:0]                offs;         // im2col offsets of dims 1..3
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] gsrc;       // bload/prefetch source, a physical address
        logic [DXA_SMEM_ADDR_W-1:0]      blk_base;     // the destination block's base: smem_addr - blk_base is block-relative
        logic [NC_WIDTH-1:0]      core_id;
        logic [UUID_WIDTH-1:0]    uuid;
        logic [NW_WIDTH-1:0]      wid;
        logic [DXA_SMEM_ADDR_W-1:0]      smem_addr;   // from lane 0 rs1; LMEM byte address
        logic [31:0]                     meta;        // from lane 1 rs1 (desc[3:0], barrier or mbarrier offset[29:4], mode[30], 1[31]); 32-bit ABI word
        logic [4:0][31:0]                coords;      // [0]=lane2.rs1,[1]=lane3.rs1,[2]=lane0.rs2,[3]=lane1.rs2,[4]=lane2.rs2; element indices, 32-bit ABI
        logic [`VX_CFG_NUM_WARPS-1:0]    cta_mask;     // from rs2 lane 3
        logic [NW_WIDTH-1:0]             slot;         // the destination block's CTA slot on this core
        logic [DXA_CTA_GEN_W-1:0]        gen;          // and its generation
        logic                            remote;       // the destination block is on another core
        logic [DLMEM_CORE_W-1:0]         dst_core;     // that core, in the cluster
        logic [NW_WIDTH-1:0]             dst_slot;     // and the block's CTA slot there
        logic [DXA_MBAR_OFF_W-1:0]       mbar_off;     // mbarrier word offset in the destination's local memory, block-relative for a cluster multicast
        logic                            win;          // a DLMEM window destination
        logic [`VX_CFG_LMEM_LOG_SIZE:0]  win_room;     // and its bytes up to its block's end
        logic                            mc_cluster;   // a multicast to the cluster ranks of mc_mask
        logic [DLMEM_MAX_CLUSTER-1:0]    mc_mask;
        dxa_mc_peer_t [DLMEM_MAX_CLUSTER-1:0] mc_peers; // by rank
        // A bulk copy reads no descriptor: size bytes from src_addr, the
        // issuer core's LMEM byte address, to smem_addr.
        logic                            bulk;
        logic [`VX_CFG_LMEM_LOG_SIZE-1:0] src_addr;
        logic [`VX_CFG_LMEM_LOG_SIZE:0]  size;
    } dxa_req_data_t;

    // Completion of the transfer in flight: meta[30] selects an mbarrier at
    // mbar_off; a remote transfer's slot is the destination slot on dst_core.
    typedef struct packed {
        logic                      mode;
        logic [DXA_MBAR_OFF_W-1:0] mbar_off;
        logic [DXA_TX_BYTES_W-1:0] tx_bytes;
        logic [NW_WIDTH-1:0]       slot;
        logic [DXA_CTA_GEN_W-1:0]  gen;
        logic                      remote;
        logic [DLMEM_CORE_W-1:0]   dst_core;
        // A cluster multicast: mbar_off is relative to each receiver's block.
        logic                      cluster;
        logic [DLMEM_MAX_CLUSTER-1:0] mask;
        dxa_mc_peer_t [DLMEM_MAX_CLUSTER-1:0] peers;
    } dxa_compl_t;

    // Descriptor table read output — all fields for one slot.
    typedef struct packed {
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0] base_addr;
        logic [31:0] meta;
        logic [31:0] tile01;
        logic [31:0] tile23;
        logic [31:0] tile4;
        logic [31:0] cfill;
        logic [31:0] size0;
        logic [31:0] size1;
        logic [31:0] size2;
        logic [31:0] size3;
        logic [31:0] size4;
        logic [31:0] stride0;
        logic [31:0] stride1;
        logic [31:0] stride2;
        logic [31:0] stride3;
        logic [31:0] smem_stride;
        logic [31:0] estride2;    // WGMMA tile geometry (tcN) for Flat/BlockMajor
        logic [31:0] estride0;    // element strides of the row-major layout
        logic [31:0] estride1;
        logic [31:0] estride3;
        logic [31:0] estride4;
    } dxa_desc_t;

    // Destination SMEM layout (2-bit LAYOUT meta field). Mirrors dxa.h::Layout
    // and sim/simx/dxa/dxa_core.cpp::DestLayout.
    localparam DXA_DEST_ROWMAJOR   = 2'd0;
    localparam DXA_DEST_KMAJOR     = 2'd1;
    localparam DXA_DEST_FLAT       = 2'd2;  // sparse B candidate-pair (b_sp_flat_idx)
    localparam DXA_DEST_BLOCKMAJOR = 2'd3;  // dense B block-major (b_blockmajor_idx)

    // ── Line-granularity types ──────────────────────────────────────────

    // Maximum outer dimensions for tile iteration (dims 1..4 for up to 5D).
    localparam DXA_MAX_OUTER_DIMS = 4;

    // The row-major box walk (PTX tile and im2col modes). A row is the n0
    // dim-0 elements of one outer index (a pixel's channels in im2col): its
    // elements [lo0, hi0) are in bounds unless an outer coordinate is out,
    // the rest are filled. Outer coordinates are signed and step by es.
    typedef struct packed {
        logic                                en;
        logic                                im2col;
        logic                                prefetch;  // reads only: no LMEM write, no completion
        logic [3:0]                          es0;       // > 1: dim-0 elements gathered from each line
        logic [DXA_N0_W-1:0]                 n0;
        logic [DXA_N0_W-1:0]                 lo0;
        logic [DXA_N0_W-1:0]                 hi0;
        logic [DXA_MAX_OUTER_DIMS-1:0][DXA_X_W-1:0] xinit;  // first coordinate (im2col: plus its offset)
        logic [DXA_MAX_OUTER_DIMS-1:0][31:0] size;
        logic [DXA_MAX_OUTER_DIMS-1:0][3:0]  es;
        // im2col: a pixel coordinate past xhi wraps to xlo, its address
        // component (relative to the first pixel's) to alo.
        logic [DXA_MAX_OUTER_DIMS-1:0][DXA_X_W-1:0] xlo;
        logic [DXA_MAX_OUTER_DIMS-1:0][DXA_X_W-1:0] xhi;
        logic [DXA_MAX_OUTER_DIMS-1:0][`VX_CFG_MEM_ADDR_WIDTH-1:0] alo;
        logic [10:0]                         ppc;       // pixels
        logic [1:0]                          swizzle;
        logic [DXA_SMEM_ADDR_W-1:0]          blk_base;
    } dxa_tma_params_t;

    // The writer's share of dxa_tma_params_t.
    typedef struct packed {
        logic                                en;
        logic                                prefetch;
        logic [3:0]                          es0;
        logic [1:0]                          swizzle;
        logic [DXA_SMEM_ADDR_W-1:0]          blk_base;
    } dxa_tma_wr_t;

    // What the writer needs of the copy a line belongs to; it travels with the line.
    typedef struct packed {
        logic [NC_WIDTH-1:0]                 core_id;
        logic [UUID_WIDTH-1:0]               uuid;
        logic [BAR_ADDR_W-1:0]               bar_addr;
        logic                                notify;
        logic                                c_mode;
        logic [DXA_MBAR_OFF_W-1:0]           c_mbar_off;
        logic [DXA_TX_BYTES_W-1:0]           c_tx_bytes;
        logic [NW_WIDTH-1:0]                 c_slot;
        logic [DXA_CTA_GEN_W-1:0]            c_gen;
        logic [DLMEM_CORE_W-1:0]             c_dst_core;
        logic [31:0]                         cfill;
        logic                                dest_kmajor;
        logic [15:0]                         per_lane_stride_bytes;
        logic [3:0]                          elem_bytes;
        logic [1:0]                          dest_mode;
        logic [3:0]                          lg_ratio;
        logic [3:0]                          lg_tcN;
        logic [3:0]                          lg_nsteps;
        logic [3:0]                          lg_bkK;
        logic [DXA_SMEM_ADDR_W-1:0]          smem_base;
        dxa_tma_wr_t                         tma;
    } dxa_wr_copy_t;

    // Setup parameters: precomputed constants for addr_gen, rd_ctrl, cl2smem, wr_ctrl.
    // All multiplies happen during setup; fast path uses additions only.
    typedef struct packed {
        logic [`VX_CFG_MEM_ADDR_WIDTH-1:0]  initial_gmem_base;
        logic [DXA_SMEM_ADDR_W-1:0]         initial_smem_base;
        logic [31:0]                row_len_bytes;
        // Rolling-cursor deltas applied at each outer-dim step:
        //   delta[0]: dim-0 step                = stride[0]
        //   delta[d>0]: dim (d-1)→d wrap event  = stride[d] - (tile[d-1]-1)*stride[d-1]
        // Signed, at the address width, like the coordinate x stride offsets.
        logic [DXA_MAX_OUTER_DIMS-1:0][`VX_CFG_MEM_ADDR_WIDTH-1:0] delta;
        logic [DXA_MAX_OUTER_DIMS-1:0][31:0] dim_tiles;  // per-dim tile limits (tile1..tile4)
        logic [DXA_MAX_OUTER_DIMS-1:0][31:0] oob_limit;
        logic [31:0]                cfill;
        // K-major destination layout. When set, smem_wr
        // scatters one element per beat at +per_lane_stride_bytes per element,
        // producing smem[i0 * tile1 + i1 * ... ] instead of the default
        // row-major smem[i1 * tile0 + i0 * ...] layout. rank ≤ 2 only.
        logic                       dest_kmajor;
        logic [15:0]                per_lane_stride_bytes;  // = tile1 * elem_bytes
        logic [3:0]                 elem_bytes;             // 1, 2, 4, or 8
        // Tiled (Flat/BlockMajor) scatter: the per-element SMEM destination is
        // the bbuf-native index (vx_tensor.h::b_sp_flat_idx / b_blockmajor_idx).
        // All tile divisors are powers of two → log shift amounts. Derived once
        // in setup from the tile geometry (estride2) and elem_bytes.
        logic [1:0]                 dest_mode;   // DXA_DEST_*
        logic [3:0]                 lg_ratio;    // log2(32-bit-word / elem) = 2 - log2(elem_bytes)
        logic [3:0]                 lg_tcN;      // log2(tcN)  (= log2(tcK))
        logic [3:0]                 lg_nsteps;   // log2(xtileN / tcN)
        logic [3:0]                 lg_bkK;      // log2(dense B block K extent, in elements)
        // delta[d] is dim d+1's step in im2col.
        dxa_tma_params_t            tma;
    } dxa_setup_params_t;

    // SMEM byte destination for B element (k = K-row, n = N-col) under the
    // bbuf-native Flat / BlockMajor layouts. Mirrors vx_tensor.h::b_sp_flat_idx
    // and b_blockmajor_idx; tcK == tcN for canonical WGMMA configs. Every
    // divisor is a power of two, so the body is shifts/masks/adds (no DSP).
    function automatic [DXA_SMEM_ADDR_W-1:0] dxa_tiled_dest_byte(
        input logic [1:0]  mode,
        input logic [15:0] k,
        input logic [15:0] n,
        input logic [3:0]  lg_ratio,
        input logic [3:0]  lg_tcN,
        input logic [3:0]  lg_nsteps,
        input logic [3:0]  lg_bkK,
        input logic [3:0]  esize       // log2(elem_bytes)
    );
        logic [15:0] tcN_mask, ratio_mask, ktck_mask, kw_mask;
        logic [15:0] k_word, elem, k_blk, kw_in, n_blk, n_in, r_in;
        logic [31:0] word_off, dest_elem;
        tcN_mask   = (16'd1 << lg_tcN) - 16'd1;
        ratio_mask = (16'd1 << lg_ratio) - 16'd1;
        n_blk      = n >> lg_tcN;
        n_in       = n & tcN_mask;
        if (mode == DXA_DEST_FLAT) begin
            // word_off = (k_blk*n_steps + n_blk)*blk_words + kw_in*tcN + n_in,
            // blk_words = tcN*(tcN*2); dest = word_off*ratio + elem.
            ktck_mask = (16'd1 << (lg_tcN + 4'd1)) - 16'd1;   // (tcN*2) - 1
            k_word    = k >> lg_ratio;
            elem      = k & ratio_mask;
            k_blk     = k_word >> (lg_tcN + 4'd1);
            kw_in     = k_word & ktck_mask;
            word_off  = ((((32'(k_blk) << lg_nsteps) + 32'(n_blk)) << (lg_tcN + lg_tcN + 4'd1))
                         + (32'(kw_in) << lg_tcN) + 32'(n_in));
            dest_elem = (word_off << lg_ratio) + 32'(elem);
        end else begin
            // BlockMajor: dest = (k_blk*n_steps + n_blk)*b_blk_elems + n_in*bkK + r_in,
            // bkK = fedpK*ratio (conveyed by the descriptor), b_blk_elems = bkK*tcN.
            kw_mask   = (16'd1 << lg_bkK) - 16'd1;
            k_blk     = k >> lg_bkK;
            r_in      = k & kw_mask;
            dest_elem = ((((32'(k_blk) << lg_nsteps) + 32'(n_blk)) << (lg_tcN + lg_bkK))
                         + (32'(n_in) << lg_bkK) + 32'(r_in));
        end
        dxa_tiled_dest_byte = DXA_SMEM_ADDR_W'(dest_elem << esize);
    endfunction

    task automatic trace_ex_op(input int level,
                     input [INST_OP_BITS-1:0] op_type,
                     input op_args_t op_args
    );
        `UNUSED_VAR (op_type)
        `UNUSED_VAR (op_args)
        if (op_args.dxa.bulk) begin
            `TRACE(level, ("DXA.BULK"))
        end else if (op_args.dxa.tload) begin
            `TRACE(level, ("DXA.TLOAD"))
        end else if (op_args.dxa.bload) begin
            `TRACE(level, ("DXA.BLOAD"))
        end else if (op_args.dxa.bprefetch) begin
            `TRACE(level, ("DXA.BPREFETCH"))
        end else if (op_args.dxa.tmop) begin
            `TRACE(level, ("DXA.TENSORMAP"))
        end else begin
            `TRACE(level, ("DXA.ISSUE"))
        end
    endtask

endpackage

`endif // VX_DXA_PKG_VH
