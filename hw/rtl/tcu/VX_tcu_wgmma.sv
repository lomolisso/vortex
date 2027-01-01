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

// The WGMMAs of the core (SimX: tcu_h100_impl.h). A WGMMA is one instruction of
// each of the four warps of a warpgroup, and one operation: the four blocks
// compute it in step, each the 16 rows of its warp, and share the reads of B.
//
// A warp's WGMMA leaves its command here and commits. Only warp 0's is stored,
// the other warps have the same one and leave a count. Once all four have issued
// a warpgroup's next WGMMA, it enters the order in which the operations start.
// The oldest one starts when the operand fetch has a place; the fetch then gives
// one micro-op per cycle for all blocks. A warpgroup is in the order at most
// once, so nothing waits here behind another warpgroup that lacks a warp.
//
// Timing: the last warp's command in cycle T, in the order from T+1, start in
// T+2, command read out and handed to the fetch in T+3, first pieces picked in
// T+4.

module VX_tcu_wgmma import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter         BLOCK_SIZE  = `VX_CFG_NUM_TCU_BLOCKS
) (
    input wire clk,
    input wire reset,

`ifdef PERF_ENABLE
    output tcu_perf_t                                               tcu_perf,
`endif

    // A WGMMA of each block's warp. It is always taken: the scoreboard lets warp
    // 0 issue no more than there are places.
    input  wire [BLOCK_SIZE-1:0]                                    cmd_valid,
    input  tcu_execute_t                                            cmd_data [BLOCK_SIZE],
    // Each warp's CTA local-memory slot base; descriptor addresses are
    // relative to it.
    input  wire [`VX_CFG_NUM_WARPS-1:0][`VX_CFG_LMEM_LOG_SIZE-1:0]  slot_base,
    // Each warp's CTA rank agrees with its warp id mod 4: the A rows come
    // from the TCU block index.
    input  wire [`VX_CFG_NUM_WARPS-1:0]                             wg_rank_ok,

    // A warpgroup's oldest WGMMA starts.
    output wire                                                     start_valid,
    output wire [ISSUE_WIS_W-1:0]                                   start_wis,

    // Row reads of the shared memory.
    VX_sm_row_rd_if.master                                          tcu_row_if,

    // The micro-op that the blocks take in this cycle, and its operands.
    // a: word kw of the block's row i at [4i + kw]; b: word kw of column q at
    // [4q + kw]
    output wire                                                     op_valid,
    output tcu_wg_op_t                                              op_data,
    output wire [TCU_FMT_WIDTH-1:0]                                 op_fmt_s,
    output wire [BLOCK_SIZE-1:0][31:0][31:0]                        op_a,
    output wire [15:0][31:0]                                        op_b
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam PW       = PER_ISSUE_WARPS;
    localparam LMEM_LOG = `VX_CFG_LMEM_LOG_SIZE;
    localparam QUEUE    = `VX_CFG_TCU_WGMMA_QUEUE;
    localparam PTR_W    = `LOG2UP(QUEUE);
    localparam CNT_W    = TCU_WGMMA_CNT_W;

    `STATIC_ASSERT (`VX_CFG_XLEN == 64, ("a wgmma descriptor is 64 bits"))
    `STATIC_ASSERT (`VX_CFG_NUM_THREADS == 32, ("H100 WGMMA requires 32 threads"))
    `STATIC_ASSERT (`VX_CFG_ISSUE_WIDTH == 4 && BLOCK_SIZE == 4,
        ("H100 WGMMA requires ISSUE_WIDTH 4 (one warpgroup)"))

    // -----------------------------------------------------------------------
    // Commands
    // -----------------------------------------------------------------------

    // The descriptor bits that the fetch uses: address, strides, layout, swizzle.
    localparam DESC_W = 3 * 14 + 1 + 2;
    function automatic logic [63:0] desc_unpack(input logic [DESC_W-1:0] d);
        return {d[44:43], 9'b0, d[42], 6'b0, d[41:28], 2'b0, d[27:14], 2'b0, d[13:0]};
    endfunction

    typedef struct packed {
        logic [DESC_W-1:0]        desc_a;
        logic [DESC_W-1:0]        desc_b;
        logic [LMEM_LOG-5:0]      base;      // in units of 16 bytes
        logic [TCU_FMT_WIDTH-1:0] fmt_s;
        logic                     packed_d;  // two f16 per accumulator lane
        logic [1:0]               cd_nregs;
    } cmd_t;

    cmd_t [BLOCK_SIZE-1:0]                  cmd_in;
    wire [BLOCK_SIZE-1:0][ISSUE_WIS_W-1:0]  cmd_wis;

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_cmd_in
        wire [LMEM_LOG-1:0] base = slot_base[cmd_data[b].header.wid];
        assign cmd_wis[b]         = wid_to_wis(cmd_data[b].header.wid);
        assign cmd_in[b].desc_a   = {cmd_data[b].rs1_data[0][63:62], cmd_data[b].rs1_data[0][52], cmd_data[b].rs1_data[0][45:32],
                                     cmd_data[b].rs1_data[0][29:16], cmd_data[b].rs1_data[0][13:0]};
        assign cmd_in[b].desc_b   = {cmd_data[b].rs2_data[0][63:62], cmd_data[b].rs2_data[0][52], cmd_data[b].rs2_data[0][45:32],
                                     cmd_data[b].rs2_data[0][29:16], cmd_data[b].rs2_data[0][13:0]};
        assign cmd_in[b].base     = base[LMEM_LOG-1:4];
        assign cmd_in[b].fmt_s    = cmd_data[b].op_args.tcu.fmt_s;
        assign cmd_in[b].packed_d = (cmd_data[b].op_args.tcu.fmt_d == TCU_FMT_WIDTH'(TCU_FP16_ID));
        assign cmd_in[b].cd_nregs = cmd_data[b].op_args.tcu.cd_nregs;
        `UNUSED_VAR ({cmd_data[b], base[3:0]})
    end

    // -----------------------------------------------------------------------
    // The order of the operations
    // -----------------------------------------------------------------------

    wire [PW-1:0][PTR_W-1:0] wr_ptr, rd_ptr;
    wire [PW-1:0]            complete;  // the next WGMMA has come from all four warps
    reg  [PW-1:0]            queued_r;  // and is in the order

    wire                     order_push, order_empty;
    wire [PW-1:0]            order_in_1h;
    wire [`LOG2UP(PW)-1:0]   order_in;
    wire [ISSUE_WIS_W-1:0]   order_head;

    for (genvar w = 0; w < PW; ++w) begin : g_warpgroups
        reg [BLOCK_SIZE-1:0][CNT_W-1:0] arrived_r;
        reg [CNT_W-1:0]                 started_r;
        reg [PTR_W-1:0]                 wr_ptr_r, rd_ptr_r;

        wire [BLOCK_SIZE-1:0] here, come;
        for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_here
            assign come[b] = cmd_valid[b] && (cmd_wis[b] == ISSUE_WIS_W'(w));
            assign here[b] = (arrived_r[b] != started_r);
        end
        wire start = start_valid && (start_wis == ISSUE_WIS_W'(w));

        always @(posedge clk) begin
            if (reset) begin
                arrived_r   <= '0;
                started_r   <= '0;
                wr_ptr_r    <= '0;
                rd_ptr_r    <= '0;
                queued_r[w] <= 1'b0;
            end else begin
                for (integer b = 0; b < BLOCK_SIZE; ++b) begin
                    arrived_r[b] <= arrived_r[b] + CNT_W'(come[b]);
                end
                started_r <= started_r + CNT_W'(start);
                if (come[0]) begin
                    wr_ptr_r <= (wr_ptr_r == PTR_W'(QUEUE-1)) ? '0 : (wr_ptr_r + PTR_W'(1));
                end
                if (start) begin
                    rd_ptr_r <= (rd_ptr_r == PTR_W'(QUEUE-1)) ? '0 : (rd_ptr_r + PTR_W'(1));
                end
                queued_r[w] <= (queued_r[w] || (order_push && order_in_1h[w])) && ~start;
            end
        end

        assign complete[w] = & here;
        assign wr_ptr[w]   = wr_ptr_r;
        assign rd_ptr[w]   = rd_ptr_r;

        wire [CNT_W-1:0] stored = arrived_r[0] - started_r;
        `RUNTIME_ASSERT (~come[0] || (stored < CNT_W'(QUEUE)), ("%t: %s: the WGMMA queue of a warpgroup overflows, wis=%0d",
            $time, INSTANCE_ID, w))
    `ifndef SIMULATION
        `UNUSED_VAR (stored)
    `endif
    end

    VX_priority_encoder #(
        .N (PW)
    ) order_enc (
        .data_in    (complete & ~queued_r),
        .onehot_out (order_in_1h),
        .index_out  (order_in),
        .valid_out  (order_push)
    );

    // It holds each warpgroup at most once.
    VX_fifo_queue #(
        .DATAW   (ISSUE_WIS_W),
        .DEPTH   (1 << `LOG2UP(PW)),
        .OUT_REG (1)
    ) order_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (order_push),
        .pop      (start_valid),
        .data_in  (ISSUE_WIS_W'(order_in)),
        .data_out (order_head),
        .empty    (order_empty),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    // -----------------------------------------------------------------------
    // Start
    // -----------------------------------------------------------------------

    wire [1:0]              fetch_count;
    reg                     starting_r;     // the command is being read
    reg [ISSUE_WIS_W-1:0]   starting_wis_r;

    assign start_valid = ~order_empty && ((3'(fetch_count) + 3'(starting_r)) < 3'd2);
    assign start_wis   = order_head;

    always @(posedge clk) begin
        starting_r     <= start_valid && ~reset;
        starting_wis_r <= start_wis;
    end

    // Read in T, data in T+1; one read and one write per cycle.
    localparam CMD_SIZE  = QUEUE << ISSUE_WIS_W;
    localparam CMD_ADDRW = `LOG2UP(CMD_SIZE);
    cmd_t start_cmd;
    VX_dp_ram #(
        .DATAW      ($bits(cmd_t)),
        .SIZE       (CMD_SIZE),
        .OUT_REG    (1),
        .RDW_MODE   ("R"),
        .RDW_ASSERT (1)
    ) cmd_store (
        .clk   (clk),
        .reset (reset),
        .read  (start_valid),
        .write (cmd_valid[0]),
        .wren  (1'b1),
        .waddr (CMD_ADDRW'({wr_ptr[`LOG2UP(PW)'(cmd_wis[0])], cmd_wis[0]})),
        .wdata (cmd_in[0]),
        .raddr (CMD_ADDRW'({rd_ptr[`LOG2UP(PW)'(start_wis)], start_wis})),
        .rdata (start_cmd)
    );

    // -----------------------------------------------------------------------
    // Operand fetch
    // -----------------------------------------------------------------------

    wire       fetch_ready, fetch_fire;
    wire       fetch_k, fetch_h, fetch_e, fetch_last, fetch_packed;
    wire [3:0] fetch_j;
    wire [1:0] fetch_cd_nregs;
    wire [ISSUE_WIS_W-1:0] fetch_wis;

    // The shared-memory window may be smaller than the array.
    localparam ROW_ADDRW = LMEM_LOG - SM_SRAM_BOFF_W;
    wire [SM_SRAM_ROW_COLS-1:0][ROW_ADDRW-1:0] req_row;
    for (genvar c = 0; c < SM_SRAM_ROW_COLS; ++c) begin : g_req_row
        assign tcu_row_if.req_row[c] = SM_SRAM_ROW_W'(req_row[c]);
    end

    VX_tcu_fetch #(
        .INSTANCE_ID (`SFORMATF(("%s-fetch", INSTANCE_ID))),
        .LMEM_LOG    (LMEM_LOG),
        .BLOCK_SIZE  (BLOCK_SIZE),
        .B_PIECES    (TCU_FETCH_B_PIECES),
        .USER_WIDTH  (ISSUE_WIS_W + TCU_FMT_WIDTH),
        .ROW_COLS    (SM_SRAM_ROW_COLS),
        .ROW_ADDRW   (ROW_ADDRW),
        .TAG_WIDTH   (TCU_ROW_TAG_W)
    ) fetch (
        .clk           (clk),
        .reset         (reset),
    `ifdef PERF_ENABLE
        .perf_stalls   (tcu_perf.tbuf_stalls),
        .perf_hits     (tcu_perf.tbuf_cache_hits),
        .perf_reads    (tcu_perf.lmem_reads),
    `endif
        .start_valid   (starting_r),
        .start_count   (fetch_count),
        .start_desc_a  (desc_unpack(start_cmd.desc_a)),
        .start_desc_b  (desc_unpack(start_cmd.desc_b)),
        .start_base    ({start_cmd.base, 4'b0}),
        .start_cd_nregs(start_cmd.cd_nregs),
        .start_packed  (start_cmd.packed_d),
        .start_esize16 ((start_cmd.fmt_s == TCU_FMT_WIDTH'(TCU_FP16_ID)) || (start_cmd.fmt_s == TCU_FMT_WIDTH'(TCU_BF16_ID))),
        .start_user    ({starting_wis_r, start_cmd.fmt_s}),
        .op_ready      (fetch_ready),
        .op_k          (fetch_k),
        .op_j          (fetch_j),
        .op_h          (fetch_h),
        .op_e          (fetch_e),
        .op_last       (fetch_last),
        .op_cd_nregs   (fetch_cd_nregs),
        .op_packed     (fetch_packed),
        .op_user       ({fetch_wis, op_fmt_s}),
        .op_a          (op_a),
        .op_b          (op_b),
        .op_fire       (fetch_fire),
        .mem_req_valid (tcu_row_if.req_valid),
        .mem_req_row   (req_row),
        .mem_req_tag   (tcu_row_if.req_tag),
        .mem_req_ready (tcu_row_if.req_ready),
        .mem_rsp_valid (tcu_row_if.rsp_valid),
        .mem_rsp_data  (tcu_row_if.rsp_data),
        .mem_rsp_tag   (tcu_row_if.rsp_tag)
    );
    `UNUSED_VAR ({fetch_k, fetch_cd_nregs})

    // -----------------------------------------------------------------------
    // Micro-ops
    // -----------------------------------------------------------------------

    // The H100's fragment order: the accumulators are taken in turn, an f32 one
    // holds columns e of tile j, an f16 one both.
    assign op_data.wis   = fetch_wis;
    assign op_data.regno = fetch_packed ? {fetch_j, fetch_h} : {fetch_j[2:0], fetch_h, fetch_e};
    assign op_data.f16   = fetch_packed;
    assign op_data.high  = fetch_packed && fetch_e;
    assign op_data.last  = fetch_last;

    // A micro-op waits for its accumulator's last result. Undisturbed the same
    // register half comes again after 8 micro-ops at the earliest, so younger
    // uses need no compare. The halves of an f16 register are independent but
    // for one cycle: a bank has no defined data for a word that it writes, so one
    // half is not read in the cycle in which the other is written. The halves
    // follow each other after 2 micro-ops, so this takes a gap in the operands.
    localparam ACC_MIN_REUSE = 8;
    localparam ACC_WR_AGE    = TCU_ACC_LATENCY - 1; // its write meets this micro-op's read
    localparam ACC_CMP_FIRST = `MIN(ACC_MIN_REUSE, ACC_WR_AGE);

    typedef struct packed {
        logic                    valid;
        logic [ISSUE_WIS_W-1:0]  wis;
        logic [RV_REGS_BITS-1:0] regno;
        logic                    f16;
        logic                    high;
    } used_t;
    used_t [ACC_WR_AGE:1] used_r;  // [a]: the micro-op of a cycles ago
    always @(posedge clk) begin
        for (integer a = 2; a <= ACC_WR_AGE; ++a) begin
            used_r[a] <= used_r[a-1];
        end
        used_r[1] <= {op_valid, op_data.wis, op_data.regno, op_data.f16, op_data.high};
        if (reset) begin
            for (integer a = 1; a <= ACC_WR_AGE; ++a) begin
                used_r[a].valid <= 1'b0;
            end
        end
    end
    wire [ACC_WR_AGE:ACC_CMP_FIRST] match;
    for (genvar a = ACC_CMP_FIRST; a <= ACC_WR_AGE; ++a) begin : g_match
        wire other_half = used_r[a].f16 && op_data.f16 && (used_r[a].high != op_data.high);
        assign match[a] = used_r[a].valid
                       && (used_r[a].wis == op_data.wis)
                       && (used_r[a].regno == op_data.regno)
                       && ((a == ACC_WR_AGE) || ~other_half);
    end
    wire acc_busy = (| match);

    assign op_valid   = fetch_ready && ~acc_busy;
    assign fetch_fire = op_valid;

`ifdef SIMULATION
    // -----------------------------------------------------------------------
    // Checks
    // -----------------------------------------------------------------------

    localparam [63:0] DESC_DEFINED = (64'h3FFF << 0) | (64'h3FFF << 16) | (64'h3FFF << 32)
                                   | (64'h7 << 49) | (64'h1 << 52) | (64'h3 << 62);

    for (genvar b = 0; b < BLOCK_SIZE; ++b) begin : g_checks
        wire [NW_WIDTH-1:0] wid = cmd_data[b].header.wid;
        wire [TCU_FMT_WIDTH-1:0] fmt_s = cmd_data[b].op_args.tcu.fmt_s;
        wire [TCU_FMT_WIDTH-1:0] fmt_d = cmd_data[b].op_args.tcu.fmt_d;
        wire fmt_s_8bit = (fmt_s == TCU_FMT_WIDTH'(TCU_FP8_ID)) || (fmt_s == TCU_FMT_WIDTH'(TCU_BF8_ID));
        wire pair_ok = (fmt_d == TCU_FMT_WIDTH'(TCU_FP16_ID)) ? (fmt_s == TCU_FMT_WIDTH'(TCU_FP16_ID))
                     : ((fmt_d == TCU_FMT_WIDTH'(TCU_FP32_ID))
                     && (fmt_s_8bit || (fmt_s == TCU_FMT_WIDTH'(TCU_FP16_ID)) || (fmt_s == TCU_FMT_WIDTH'(TCU_BF16_ID))));
        `RUNTIME_ASSERT (~cmd_valid[b] || cmd_data[b].op_args.tcu.a_from_smem,
            ("%t: %s: H100 WGMMA needs A in shared memory: wid=%0d", $time, INSTANCE_ID, wid))
        `RUNTIME_ASSERT (~cmd_valid[b] || wg_rank_ok[wid],
            ("%t: %s: H100 WGMMA needs each CTA's warps 4-aligned: wid=%0d", $time, INSTANCE_ID, wid))
        `RUNTIME_ASSERT (~cmd_valid[b] || (& cmd_data[b].header.tmask),
            ("%t: %s: H100 WGMMA needs all threads of its warp: wid=%0d", $time, INSTANCE_ID, wid))
        `RUNTIME_ASSERT (~cmd_valid[b] || pair_ok,
            ("%t: %s: H100 WGMMA does not support this type pair: wid=%0d, fmt_s=%0d, fmt_d=%0d", $time, INSTANCE_ID, wid, fmt_s, fmt_d))
        for (genvar o = 0; o < 2; ++o) begin : g_desc
            wire [63:0] desc = (o == 0) ? cmd_data[b].rs1_data[0] : cmd_data[b].rs2_data[0];
            `RUNTIME_ASSERT (~cmd_valid[b] || ((desc & ~DESC_DEFINED) == 0),
                ("%t: %s: wgmma descriptor reserved bits must be 0: wid=%0d, operand %0d, 0x%0h", $time, INSTANCE_ID, wid, o, desc))
            `RUNTIME_ASSERT (~cmd_valid[b] || (desc[51:49] == 3'b0),
                ("%t: %s: wgmma descriptor base offset must be 0: wid=%0d, operand %0d, 0x%0h", $time, INSTANCE_ID, wid, o, desc))
            `RUNTIME_ASSERT (~cmd_valid[b] || ~(desc[52] && fmt_s_8bit),
                ("%t: %s: wgmma MN-major needs a 16-bit type: wid=%0d, operand %0d, 0x%0h", $time, INSTANCE_ID, wid, o, desc))
        end

        // The hardware keeps warp 0's command; here the others' too, to compare.
        cmd_t cmds [PW << CNT_W];
        reg [PW-1:0][CNT_W-1:0] cmds_wr, cmds_rd;
        wire [`LOG2UP(PW)-1:0] wr_w = `LOG2UP(PW)'(cmd_wis[b]);
        wire [`LOG2UP(PW)-1:0] rd_w = `LOG2UP(PW)'(start_wis);
        cmd_t cmd_r;
        always @(posedge clk) begin
            if (reset) begin
                cmds_wr <= '0;
                cmds_rd <= '0;
            end else begin
                if (cmd_valid[b]) begin
                    cmds_wr[wr_w] <= cmds_wr[wr_w] + CNT_W'(1);
                end
                if (start_valid) begin
                    cmds_rd[rd_w] <= cmds_rd[rd_w] + CNT_W'(1);
                end
            end
            if (cmd_valid[b]) begin
                cmds[{wr_w, cmds_wr[wr_w]}] <= cmd_in[b];
            end
            cmd_r <= cmds[{rd_w, cmds_rd[rd_w]}];
        end
        `RUNTIME_ASSERT (~starting_r || (cmd_r == start_cmd),
            ("%t: %s: the warps of a warpgroup issue different WGMMAs: wid=%0d", $time, INSTANCE_ID,
                wis_to_wid(starting_wis_r, ISSUE_ISW_W'(b))))
    end
`else
    `UNUSED_VAR (wg_rank_ok)
`endif

`ifdef DBG_TRACE_TCU
    // The events of SimX's VORTEX_TCU_CSV, for trace diffs.
    always @(posedge clk) begin
        if (~reset) begin
            for (integer b = 0; b < BLOCK_SIZE; ++b) begin
                if (cmd_valid[b]) begin
                    `TRACE(1, ("%t: tcutr wgmma w%0d\n", $time, cmd_data[b].header.wid))
                end
            end
            if (start_valid) begin
                `TRACE(1, ("%t: tcutr start wg%0d\n", $time, start_wis))
            end
            if (op_valid) begin
                `TRACE(1, ("%t: tcutr uop_fire wg%0d k%0d j%0d h%0d e%0d\n", $time, op_data.wis, fetch_k, fetch_j, fetch_h, fetch_e))
            end
        end
    end
`endif

endmodule
