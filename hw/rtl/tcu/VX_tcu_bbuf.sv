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

//
// TB-shared B buffer (block-major SMEM, 1 bank-row storage).
//
// Single instance per VX_tcu_unit. Holds the bank-row of B that contains
// the current (step_k, step_n) block. All Q tcu_cores read from the
// same buffer (structural fan-out, not arbitrated).
//
// For canonical configs where TC_K * TC_N < NUM_BANKS, one bank-row holds
// B_SUB_BLOCKS = NUM_BANKS / (TC_K * TC_N) consecutive (k,n) blocks.
// Refill key = {desc_b, bank_row_index} where
//   bank_row_index = (step_k * N_STEPS + step_n) >> LG_B_SUB_BLOCKS.
//
// The bus to tcu_core carries the whole bank-row; tcu_core's b_off
// (= step_n & (B_SUB_BLOCKS-1) << LG_B_BS) selects within.
//
// Block-major within-block layout:
//   B_smem[(k*N_STEPS+n) * BLOCK_WORDS + j*(TC_K*i_ratio) + k_in_elem]
// Each 32-bit word packs i_ratio K-elements at one (j, k_word) cell.
// This matches tcu_core's `b_col[k] = rs2_data[b_off + j*TC_K + k]` indexing,
// so bbuf is word pass-through (no format-aware extraction needed here).
//

module VX_tcu_bbuf import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID     = "",
    parameter         NUM_BANKS       = 4,
    parameter         BANK_ADDR_WIDTH = 12
) (
    input  wire clk,
    input  wire reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] bbuf_stalls,
    output wire [PERF_CTR_BITS-1:0] bbuf_cache_hits,
    output wire [PERF_CTR_BITS-1:0] lmem_reads,
`endif

    // TB-level uop observation (req_valid is already gated to WGMMA at wrapper)
    input  wire                     req_valid,
    input  wire                     req_setup,
    input  wire                     req_is_first_uop,
    input  wire                     req_is_sparse,
    input  wire [3:0]               req_step_m,
    input  wire [3:0]               req_step_k,
    input  wire [4:0]               req_step_n,
    input  wire [1:0]               req_cd_nregs,
    input  wire [NCTA_WIDTH-1:0]    req_cta_id,
    input  wire [`VX_CFG_XLEN-1:0]  req_desc_b,
    input  wire [UUID_WIDTH-1:0]    req_uuid,
    input  wire [`VX_CFG_LMEM_LOG_SIZE-1:0] req_slot_base,
    input  wire                     req_esize16,

    // LMEM bank-parallel read port
    VX_mem_bus_if.master            tcu_lmem_if,

    // Outputs (broadcast to all Q tcu_cores)
    output wire                     bbuf_ready,
    output wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] bbuf_rs2_data
);
    `UNUSED_SPARAM (INSTANCE_ID)

    // -----------------------------------------------------------------------
    // B read through a wgmma shared-memory descriptor.
    //
    // Micro-op column step n' = 2j + e computes columns 8j + 2q + e, and the
    // core reads column q of parity e at word e * 16 + q * FEDP_K + kw. The
    // buffer holds both parities of one group j, the eight columns 8j .. 8j+7
    // over the stripe's 16 bytes of K, so the micro-ops that alternate e on
    // one j share a fill. A fill is 8 single-outstanding 16-byte reads:
    //   K-major:  read c is column 8j + c;
    //   MN-major: read kk is k-row kk of the stripe, one MN chunk holding the
    //             eight columns, one half-word each.
    // Residency is keyed on the whole descriptor, the CTA, step_k and j.
    // -----------------------------------------------------------------------

    localparam LMEM_LOG       = `VX_CFG_LMEM_LOG_SIZE;
    localparam BANK_SEL_BITS  = $clog2(NUM_BANKS);
    localparam WORD_SIZE_LOG2 = $clog2(`VX_CFG_XLEN / 8);
    localparam ROW_BYTES_LOG  = BANK_SEL_BITS + WORD_SIZE_LOG2;
    localparam ROW_HWORDS     = NUM_BANKS * (`VX_CFG_XLEN / 16);
    localparam LANE_W         = ROW_BYTES_LOG - 2;
    localparam B_BLOCK_WORDS  = TCU_WG_FEDP_K * TCU_TC_N;
    // NUM_BANKS is the SM port row here, not a bank row; the buffer still holds both column parities.
    localparam B_BUF_WORDS    = B_BLOCK_WORDS * TCU_WG_B_SUB_BLOCKS;
    localparam SN_W           = $bits(req_step_n);
    localparam CTR_W          = 4;
    localparam NUM_READS      = 8;

    `STATIC_ASSERT (TCU_WG_FEDP_K == 4 && TCU_TC_N == 4, ("wgmma descriptors need 4 columns of one 16-byte chunk per step"))
    `STATIC_ASSERT (B_BLOCK_WORDS * TCU_WG_B_SUB_BLOCKS == B_BUF_WORDS, ("VX_tcu_bbuf assumes one bank-row per B_SUB_BLOCKS blocks"))
    `STATIC_ASSERT (TCU_WG_B_SUB_BLOCKS == 2, ("wgmma descriptors need the two column parities side by side"))
    `STATIC_ASSERT (ROW_BYTES_LOG >= 4, ("a local-memory row must hold a 16-byte chunk"))
    `STATIC_ASSERT (LMEM_LOG == BANK_ADDR_WIDTH + ROW_BYTES_LOG, ("local-memory address width mismatch"))

    `UNUSED_VAR (req_setup)
    `UNUSED_VAR (req_is_sparse)
    `UNUSED_VAR (req_step_m)
    `UNUSED_VAR (req_cd_nregs)
    `UNUSED_VAR (req_step_n[0])

    logic                  slot_valid_r;
    logic [63:0]           slot_desc_r;
    logic [NCTA_WIDTH-1:0] slot_cta_r;
    logic [3:0]            slot_step_k_r;
    logic [SN_W-2:0]       slot_j_r;
    logic                  fetching_r;
    logic                  refetched_r;
    logic [LMEM_LOG-1:0]   f_base_r;
    logic                  f_esize16_r;
    logic [CTR_W-1:0]      req_ctr_r;
    logic [CTR_W-1:0]      rsp_ctr_r;
    logic                  req_inflight_r;
    logic [LANE_W-1:0]     rsp_lane_r;

    // A WGMMA's first micro-op always refills: the slab may have been
    // rewritten in place since the last WGMMA with the same descriptor.
    wire block_resident = slot_valid_r
                       && (slot_desc_r == 64'(req_desc_b))
                       && (slot_cta_r == req_cta_id)
                       && (slot_step_k_r == req_step_k)
                       && (slot_j_r == req_step_n[SN_W-1:1])
                       && (!req_is_first_uop || refetched_r);

    wire alloc_en = req_valid && !block_resident && !fetching_r;

    assign bbuf_ready = !req_valid || block_resident;
    wire fire = req_valid && bbuf_ready;

    wire f_mn_major = slot_desc_r[52];
    wire all_requested = (req_ctr_r == CTR_W'(NUM_READS));
    wire can_issue = fetching_r && !all_requested && !req_inflight_r;
    wire last_rsp  = fetching_r && tcu_lmem_if.rsp_valid
                  && (rsp_ctr_r == CTR_W'(NUM_READS - 1));

    wire [7:0] rd_mn = 8'({slot_j_r, 3'b0}) + (f_mn_major ? 8'd0 : 8'(req_ctr_r[2:0]));
    wire [5:0] rd_k  = f_mn_major ? 6'({slot_step_k_r[0], req_ctr_r[2:0]})
                                  : (f_esize16_r ? 6'({slot_step_k_r[0], 3'b0})
                                                 : 6'({slot_step_k_r[0], 4'b0}));
    `UNUSED_VAR (slot_step_k_r[3:1])

    wire [LMEM_LOG-1:0] rd_addr;
    VX_tcu_smem_addr #(
        .LMEM_LOG (LMEM_LOG)
    ) smem_addr (
        .clk       (clk),
        .reset     (reset),
        .check     (can_issue),
        .desc      (slot_desc_r),
        .slot_base (f_base_r),
        .esize16   (f_esize16_r),
        .mn        (rd_mn),
        .k         (rd_k),
        .addr      (rd_addr)
    );

    assign tcu_lmem_if.req_valid       = can_issue;
    assign tcu_lmem_if.req_data.rw     = 1'b0;
    assign tcu_lmem_if.req_data.addr   = rd_addr[LMEM_LOG-1:ROW_BYTES_LOG];
    assign tcu_lmem_if.req_data.data   = '0;
    assign tcu_lmem_if.req_data.byteen = '0;
    assign tcu_lmem_if.req_data.attr   = '0;
    assign tcu_lmem_if.req_data.tag.uuid  = req_uuid;
    assign tcu_lmem_if.req_data.tag.value = '0;
    assign tcu_lmem_if.rsp_ready       = 1'b1;
    `UNUSED_VAR (tcu_lmem_if.rsp_data.tag)
    `UNUSED_VAR (rd_addr[1:0])

    always_ff @(posedge clk) begin
        if (reset) begin
            slot_valid_r   <= 1'b0;
            slot_desc_r    <= '0;
            slot_cta_r     <= '0;
            slot_step_k_r  <= '0;
            slot_j_r       <= '0;
            fetching_r     <= 1'b0;
            refetched_r    <= 1'b0;
            f_base_r       <= '0;
            f_esize16_r    <= 1'b0;
            req_ctr_r      <= '0;
            rsp_ctr_r      <= '0;
            req_inflight_r <= 1'b0;
            rsp_lane_r     <= '0;
        end else begin
            if (tcu_lmem_if.rsp_valid)
                req_inflight_r <= 1'b0;
            if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready) begin
                req_inflight_r <= 1'b1;
                req_ctr_r      <= req_ctr_r + CTR_W'(1);
                rsp_lane_r     <= rd_addr[ROW_BYTES_LOG-1:2];
            end
            if (fetching_r && tcu_lmem_if.rsp_valid)
                rsp_ctr_r <= rsp_ctr_r + CTR_W'(1);

            if (last_rsp && req_valid && req_is_first_uop)
                refetched_r <= 1'b1;
            else if (fire && !req_is_first_uop)
                refetched_r <= 1'b0;

            if (alloc_en) begin
                fetching_r     <= 1'b1;
                slot_valid_r   <= 1'b0;
                slot_desc_r    <= 64'(req_desc_b);
                slot_cta_r     <= req_cta_id;
                slot_step_k_r  <= req_step_k;
                slot_j_r       <= req_step_n[SN_W-1:1];
                f_base_r       <= req_slot_base;
                f_esize16_r    <= req_esize16;
                req_ctr_r      <= '0;
                rsp_ctr_r      <= '0;
                req_inflight_r <= 1'b0;
            end else if (last_rsp) begin
                fetching_r   <= 1'b0;
                slot_valid_r <= 1'b1;
            end
        end
    end

    // Column c = 8j + 2q + e lands at word e * B_BLOCK_WORDS + q * FEDP_K + kw.
    logic [B_BUF_WORDS*32-1:0] storage_wdata;
    logic [B_BUF_WORDS*2-1:0]  storage_wren;

    always_comb begin
        storage_wdata = '0;
        storage_wren  = '0;
        if (fetching_r && tcu_lmem_if.rsp_valid) begin
            if (f_mn_major) begin
                // k-row kk: element c of the chunk is column c, half kk.
                for (int c = 0; c < 8; ++c) begin
                    automatic int kk  = int'(rsp_ctr_r[2:0]);
                    automatic int src = int'(rsp_lane_r) * 2 + c;
                    automatic int dst = ((c % 2) * B_BLOCK_WORDS + (c / 2) * TCU_WG_FEDP_K + kk / 2) * 2 + (kk % 2);
                    if (src < ROW_HWORDS) begin
                        storage_wren[dst] = 1'b1;
                        storage_wdata[dst * 16 +: 16] = tcu_lmem_if.rsp_data.data[src * 16 +: 16];
                    end
                end
            end else begin
                // Column c: its chunk's eight half-words in k order.
                for (int h = 0; h < 8; ++h) begin
                    automatic int c   = int'(rsp_ctr_r[2:0]);
                    automatic int src = int'(rsp_lane_r) * 2 + h;
                    automatic int dst = ((c % 2) * B_BLOCK_WORDS + (c / 2) * TCU_WG_FEDP_K) * 2 + h;
                    if (src < ROW_HWORDS) begin
                        storage_wren[dst] = 1'b1;
                        storage_wdata[dst * 16 +: 16] = tcu_lmem_if.rsp_data.data[src * 16 +: 16];
                    end
                end
            end
        end
    end

    wire [B_BUF_WORDS-1:0][31:0] storage_rdata;

    VX_dp_ram #(
        .DATAW   (B_BUF_WORDS * 32),
        .SIZE    (1),
        .WRENW   (B_BUF_WORDS * 2),
        .LUTRAM  (1),
        .OUT_REG (0),
        .RDW_MODE("W")
    ) storage_ram (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (fetching_r && tcu_lmem_if.rsp_valid),
        .wren  (storage_wren),
        .waddr (1'b0),
        .wdata (storage_wdata),
        .raddr (1'b0),
        .rdata (storage_rdata)
    );

    logic [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] rs2_mux;
    always_comb begin
        rs2_mux = '0;
        for (int lane = 0; lane < TCU_WG_RS2_WIDTH; ++lane) begin
            if (lane < B_BUF_WORDS)
                rs2_mux[lane] = `VX_CFG_XLEN'(storage_rdata[lane]);
        end
    end
    assign bbuf_rs2_data = rs2_mux;

`ifdef PERF_ENABLE
    reg [PERF_CTR_BITS-1:0] stall_ctr_r;
    reg [PERF_CTR_BITS-1:0] hits_ctr_r;
    reg [PERF_CTR_BITS-1:0] reads_ctr_r;
    always_ff @(posedge clk) begin
        if (reset) begin
            stall_ctr_r <= '0;
            hits_ctr_r  <= '0;
            reads_ctr_r <= '0;
        end else begin
            if (req_valid && !bbuf_ready)
                stall_ctr_r <= stall_ctr_r + PERF_CTR_BITS'(1);
            if (req_valid && block_resident)
                hits_ctr_r <= hits_ctr_r + PERF_CTR_BITS'(1);
            if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready)
                reads_ctr_r <= reads_ctr_r + PERF_CTR_BITS'(1);
        end
    end
    assign bbuf_stalls     = stall_ctr_r;
    assign bbuf_cache_hits = hits_ctr_r;
    assign lmem_reads      = reads_ctr_r;
`endif

`ifdef DBG_TRACE_TCU
    // One line per event, fields as the SimX tile-buffer trace, for trace diffs.
    always @(posedge clk) begin
        if (!reset) begin
            if (alloc_en)
                `TRACE(1, ("%t: tcutr b_alloc k=%0d j=%0d desc=0x%0h base=0x%0h\n",
                    $time, req_step_k, req_step_n[SN_W-1:1], req_desc_b, req_slot_base))
            if (tcu_lmem_if.req_valid && tcu_lmem_if.req_ready)
                `TRACE(1, ("%t: tcutr b_req c=%0d addr=0x%0h\n", $time, req_ctr_r, rd_addr))
            if (fetching_r && tcu_lmem_if.rsp_valid)
                `TRACE(1, ("%t: tcutr b_rsp c=%0d\n", $time, rsp_ctr_r))
        end
    end
`endif

endmodule

