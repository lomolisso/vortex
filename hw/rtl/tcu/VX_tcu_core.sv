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

module VX_tcu_core import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    input wire          clk,
    input wire          reset,

    input wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] tbuf_rs1_data,
    input wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] tbuf_rs2_data,
    input wire          tbuf_ready,

    // Inputs
    VX_execute_if.slave execute_if,

    // The accumulators of the WGMMAs, at the register file
    VX_tcu_acc_if.master acc_if,

    // Outputs
    VX_result_if.master result_if
);
    `UNUSED_SPARAM (INSTANCE_ID);

    // FEDP dot-product width in 32-bit words (doubles under FEDP2K).
    localparam FEDP_K = TCU_WG_FEDP_K;

    // Total FEDP latency of the configured TCU type; each FEDP variant
    // asserts it against its internal stage structure.
    localparam FEDP_LATENCY = `VX_CFG_TCU_LATENCY;

    // The accumulator is read in the two cycles after a micro-op is taken, and
    // captured beside A and B at the input of the FEDP.
    localparam PIPE_LATENCY = FEDP_LATENCY + 3;
    localparam MDATA_QUEUE_DEPTH = 1 << $clog2(PIPE_LATENCY);

    localparam LG_A_BS    = $clog2(TCU_A_BLOCK_SIZE);
    localparam LG_B_BS    = $clog2(TCU_B_BLOCK_SIZE);
    localparam OFF_W      = $clog2(TCU_BLOCK_CAP);
    localparam LG_WG_B_BS = $clog2(TCU_WG_B_BLOCK_SIZE);
    localparam WG_B_OFF_W = $clog2(TCU_WG_RS2_WIDTH);

    localparam FEDP_SF = 1;
    `UNUSED_PARAM (FEDP_SF)

    // -----------------------------------------------------------------------
    // WGMMA / WMMA abstraction layer
    // -----------------------------------------------------------------------
    // All WGMMA-vs-WMMA runtime differences are resolved here behind a
    // common interface.  Downstream code uses only these wires and never
    // references tbuf_* or is_wgmma directly.

    wire [TCU_WG_A_DATA_SIZE-1:0][`VX_CFG_XLEN-1:0] rs1_data;
    wire [TCU_WG_RS2_WIDTH-1:0][`VX_CFG_XLEN-1:0] rs2_data;
    wire exe_ready_extra; // additional ready gating (tbuf_ready)

    wire is_wgmma = (execute_if.data.op_type == INST_TCU_WGMMA)
                 ;
    wire wg_a_smem = execute_if.data.op_args.tcu.a_from_smem;

    // A/B operand mux: shared memory (fetch engine) or register file. The
    // RF-side rs2_data is NUM_THREADS lanes wide; the WGMMA bbuf can be
    // wider (TCU_WG_RS2_WIDTH lanes). Pad/truncate to the wgmma width on
    // the false branch so both arms match TCU_WG_RS2_WIDTH * XLEN bits.
    localparam WG_RS1_BITS = TCU_WG_A_DATA_SIZE * `VX_CFG_XLEN;
    localparam WG_RS2_BITS = TCU_WG_RS2_WIDTH * `VX_CFG_XLEN;
    wire [WG_RS1_BITS-1:0] rs1_data_rf = WG_RS1_BITS'(execute_if.data.rs1_data);
    wire [WG_RS2_BITS-1:0] rs2_data_rf = WG_RS2_BITS'(execute_if.data.rs2_data);
    assign rs1_data = (is_wgmma && wg_a_smem) ? tbuf_rs1_data : rs1_data_rf;
    assign rs2_data = is_wgmma ? tbuf_rs2_data : rs2_data_rf;

    assign exe_ready_extra = ~is_wgmma || tbuf_ready;

    wire [3:0] step_m = execute_if.data.op_args.tcu.step_m;
    wire [4:0] step_n = execute_if.data.op_args.tcu.step_n;
    wire [3:0] step_k = execute_if.data.op_args.tcu.step_k;

    wire [4:0] fmt_s = execute_if.data.op_args.tcu.fmt_s;
    // Only WGMMA accumulates in f16 (packed, one half per micro-op, the half
    // being step_n[0]); WMMA keeps its f32 result.
    wire [4:0] fmt_d_in = execute_if.data.op_args.tcu.fmt_d;
    wire h100_f16d = is_wgmma && (fmt_d_in == 5'(TCU_FP16_ID));
    wire [4:0] fmt_d = h100_f16d ? 5'(TCU_FP16_ID) : 5'(TCU_FP32_ID);

    wire execute_fire = execute_if.valid && execute_if.ready;
    // Of a WGMMA only the last micro-op has a result to commit, without data.
    wire commits      = ~is_wgmma || execute_if.data.op_args.tcu.is_last_uop;
    wire fedp_enqueue = execute_fire && commits;

    // -----------------------------------------------------------------------
    // Sparse metadata: VX_tcu_sp_meta (for WMMA_SP) + optional tile-buffer mux
    // -----------------------------------------------------------------------

    tcu_header_t mdata_queue_in;
    always_comb begin
        mdata_queue_in = execute_if.data.header;
    end

    `UNUSED_VAR ({step_m, step_n, step_k, fmt_s, fmt_d, execute_if.data});


    `STATIC_ASSERT (`VX_CFG_NUM_THREADS == 32, ("H100 WGMMA requires 32 threads"))
    `STATIC_ASSERT (`VX_CFG_ISSUE_WIDTH == 4 && `VX_CFG_NUM_TCU_BLOCKS == 4,
        ("H100 WGMMA requires ISSUE_WIDTH 4 (one warpgroup)"))

    // The first micro-op carries both descriptors (x10, x11), uniform over the
    // warpgroup, so lane 0 is checked.
    localparam [63:0] H100_DESC_DEFINED = (64'h3FFF << 0) | (64'h3FFF << 16) | (64'h3FFF << 32)
                                        | (64'h7 << 49) | (64'h1 << 52) | (64'h3 << 62);
    wire [63:0] h100_desc_a = 64'(execute_if.data.rs1_data[0]);
    wire [63:0] h100_desc_b = 64'(execute_if.data.rs2_data[0]);
    wire h100_fmt_s_8bit = (fmt_s == 5'(TCU_FP8_ID)) || (fmt_s == 5'(TCU_BF8_ID));
    wire h100_pair_ok = (fmt_d_in == 5'(TCU_FP16_ID)) ? (fmt_s == 5'(TCU_FP16_ID))
                      : ((fmt_d_in == 5'(TCU_FP32_ID))
                      && ((fmt_s == 5'(TCU_FP16_ID)) || (fmt_s == 5'(TCU_BF16_ID)) || h100_fmt_s_8bit));
    wire h100_check = execute_fire && is_wgmma && execute_if.data.op_args.tcu.is_first_uop;
    `UNUSED_VAR ({h100_desc_a, h100_desc_b, h100_pair_ok, h100_check})
`ifndef SYNTHESIS
    always @(posedge clk) begin
        if (h100_check) begin
            `ASSERT(wg_a_smem, ("%t: %s H100 WGMMA needs A in shared memory", $time, INSTANCE_ID));
            `ASSERT(h100_pair_ok, ("%t: %s H100 WGMMA does not support this type pair (fmt_s=%0d, fmt_d=%0d)",
                $time, INSTANCE_ID, fmt_s, fmt_d_in));
            `ASSERT((h100_desc_a & ~H100_DESC_DEFINED) == 0,
                ("%t: %s wgmma descriptor reserved bits must be 0 (A=0x%0h)", $time, INSTANCE_ID, h100_desc_a));
            `ASSERT(h100_desc_a[51:49] == 3'b0,
                ("%t: %s wgmma descriptor base offset must be 0 (A=0x%0h)", $time, INSTANCE_ID, h100_desc_a));
            `ASSERT(!(h100_desc_a[52] && h100_fmt_s_8bit),
                ("%t: %s wgmma MN-major needs a 16-bit type (A=0x%0h)", $time, INSTANCE_ID, h100_desc_a));
            `ASSERT((h100_desc_b & ~H100_DESC_DEFINED) == 0,
                ("%t: %s wgmma descriptor reserved bits must be 0 (B=0x%0h)", $time, INSTANCE_ID, h100_desc_b));
            `ASSERT(h100_desc_b[51:49] == 3'b0,
                ("%t: %s wgmma descriptor base offset must be 0 (B=0x%0h)", $time, INSTANCE_ID, h100_desc_b));
            `ASSERT(!(h100_desc_b[52] && h100_fmt_s_8bit),
                ("%t: %s wgmma MN-major needs a 16-bit type (B=0x%0h)", $time, INSTANCE_ID, h100_desc_b));
        end
    end
`endif

    // -----------------------------------------------------------------------
    // Pipeline control
    // -----------------------------------------------------------------------
    // The FEDP array free-runs (no freeze enable): a WGMMA's results always find
    // their register-file bank free, and for the others admission reserves a slot
    // in the result landing queue, so no per-register enable spans the grid.

    // Landing capacity matches the header FIFO: credits bound the results
    // outstanding, so both queues share one occupancy invariant.
    localparam LANDQ_SIZE = MDATA_QUEUE_DEPTH;

    wire mdata_queue_full;

    wire result_fire = result_if.valid && result_if.ready;

    tcu_header_t mdata_queue_out;

    reg [PIPE_LATENCY-1:0] fedp_delay_pipe;
    always @(posedge clk) begin
        if (reset) begin
            fedp_delay_pipe <= '0;
        end else begin
            fedp_delay_pipe <= {fedp_enqueue, fedp_delay_pipe[PIPE_LATENCY-1:1]};
        end
    end

    wire fedp_done = fedp_delay_pipe[0];

    wire landq_credits_full;
    VX_pending_size #(
        .SIZE (LANDQ_SIZE)
    ) landq_credits (
        .clk   (clk),
        .reset (reset),
        .incr  (fedp_enqueue),
        .decr  (result_fire),
        `UNUSED_PIN (empty),
        `UNUSED_PIN (alm_empty),
        .full  (landq_credits_full),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    // Admission stalls while a completed result waits on the consumer: this
    // keeps the landing queue shallow so a chained MMA never sees queueing
    // delay behind other warps' results. The credit bound stays as the hard
    // overflow guarantee for the free-running array.
    assign execute_if.ready = exe_ready_extra && acc_ready
                           && (~commits || (~mdata_queue_full && ~landq_credits_full
                                         && (~fedp_done || result_if.ready)));

    wire mdata_push = fedp_enqueue;

    VX_fifo_queue #(
        .DATAW ($bits(tcu_header_t)),
        .DEPTH (MDATA_QUEUE_DEPTH),
        .OUT_REG (1)
    ) mdata_queue (
        .clk    (clk),
        .reset  (reset),
        .push   (mdata_push),
        .pop    (result_fire),
        .data_in(mdata_queue_in),
        .data_out(mdata_queue_out),
        `UNUSED_PIN(empty),
        `UNUSED_PIN(alm_empty),
        .full   (mdata_queue_full),
        `UNUSED_PIN(alm_full),
        `UNUSED_PIN(size)
    );

    assign result_if.data.header = mdata_queue_out;

    // -----------------------------------------------------------------------
    // Accumulators
    // -----------------------------------------------------------------------
    // Micro-op taken in T: register-file read in T+1, data in T+2, into the
    // FEDP at its end, write in T+2+FEDP_LATENCY+2.

    localparam ACC_LATENCY = PIPE_LATENCY + 1;

    typedef struct packed {
        logic                    valid;
        logic [ISSUE_WIS_W-1:0]  wis;
        logic [RV_REGS_BITS-1:0] regno;
        logic                    f16;
        logic                    high;
        logic                    last;
        logic [`VX_CFG_NUM_THREADS-1:0] tmask;
    } acc_op_t;

    // H100 fragment order (VX_tcu_uops): step_n = 2j + e, step_m = h
    wire [RV_REGS_BITS-1:0] acc_regno = h100_f16d ? {step_n[4:1], step_m[0]} : {step_n[3:1], step_m[0], step_n[0]};
    wire [ISSUE_WIS_W-1:0] acc_wis = wid_to_wis(execute_if.data.header.wid);

    acc_op_t acc_in;
    assign acc_in.valid = execute_fire && is_wgmma;
    assign acc_in.wis   = acc_wis;
    assign acc_in.regno = acc_regno;
    assign acc_in.f16   = h100_f16d;
    assign acc_in.high  = step_n[0];
    assign acc_in.last  = execute_if.data.op_args.tcu.is_last_uop;
    assign acc_in.tmask = execute_if.data.header.tmask;

    // acc_pipe[a]: the micro-op taken a cycles ago
    acc_op_t acc_pipe [ACC_LATENCY+1];
    assign acc_pipe[0] = acc_in;
    for (genvar a = 1; a <= ACC_LATENCY; ++a) begin : g_acc_pipe
        reg op_valid_r;
        reg [$bits(acc_op_t)-2:0] op_r;
        always @(posedge clk) begin
            op_valid_r <= acc_pipe[a-1].valid && ~reset;
            op_r       <= ($bits(acc_op_t)-1)'(acc_pipe[a-1]);
        end
        assign acc_pipe[a] = {op_valid_r, op_r};
    end

    assign acc_if.rd_valid = acc_pipe[1].valid;
    assign acc_if.rd_wis   = acc_pipe[1].wis;
    assign acc_if.rd_reg   = acc_pipe[1].regno;

    // The micro-op order leaves at least 8 cycles between two uses of one
    // accumulator of a warp. A longer way to the write needs the comparison.
    localparam ACC_MIN_REUSE = 8;
    wire acc_ready;
    if (ACC_LATENCY > ACC_MIN_REUSE) begin : g_acc_wait
        wire [ACC_LATENCY-1:ACC_MIN_REUSE] acc_match;
        for (genvar a = ACC_MIN_REUSE; a < ACC_LATENCY; ++a) begin : g_acc_match
            assign acc_match[a] = acc_pipe[a].valid && (acc_pipe[a].wis == acc_wis) && (acc_pipe[a].regno == acc_regno);
        end
        assign acc_ready = ~(is_wgmma && (| acc_match));
    end else begin : g_no_acc_wait
        assign acc_ready = 1'b1;
    end
`ifdef SIMULATION
    for (genvar a = 1; a < ACC_LATENCY; ++a) begin : g_acc_check
        `RUNTIME_ASSERT (~(acc_in.valid && acc_pipe[a].valid && (acc_pipe[a].wis == acc_wis) && (acc_pipe[a].regno == acc_regno)),
            ("%t: %s: accumulator read before its write, wid=%0d, reg=f%0d", $time, INSTANCE_ID, execute_if.data.header.wid, acc_regno))
    end
`endif

    // -----------------------------------------------------------------------
    // Operand offset computation
    // -----------------------------------------------------------------------

    wire [OFF_W-1:0] a_off = (OFF_W'(step_m) & OFF_W'(TCU_A_SUB_BLOCKS-1)) << LG_A_BS;
    wire [OFF_W-1:0] b_off_wm;
    assign b_off_wm = (OFF_W'(step_n) & OFF_W'(TCU_B_SUB_BLOCKS-1)) << LG_B_BS;
    wire [WG_B_OFF_W-1:0] b_off_wg =
        (WG_B_OFF_W'(step_n) & WG_B_OFF_W'(TCU_WG_B_SUB_BLOCKS-1)) << LG_WG_B_BS;

    // -----------------------------------------------------------------------
    // FEDP grid: TCU_TC_M × TCU_TC_N compute elements
    // -----------------------------------------------------------------------

    wire [TCU_TC_M-1:0][TCU_TC_N-1:0][31:0] d_val;

    // One A row per i, one B column per j
    wire [TCU_TC_M-1:0][FEDP_K-1:0][31:0] a_rows;
    wire [TCU_TC_N-1:0][FEDP_K-1:0][31:0] b_cols;
    for (genvar k_idx = 0; k_idx < FEDP_K; ++k_idx) begin : g_operands
        for (genvar i = 0; i < TCU_TC_M; ++i) begin : g_a
            wire [31:0] a_wmma;
            if (k_idx < TCU_TC_K) begin : g_lo
                assign a_wmma = 32'(execute_if.data.rs1_data[a_off + i * TCU_TC_K + k_idx]);
            end else begin : g_hi
                assign a_wmma = 32'b0;
            end
            assign a_rows[i][k_idx] = is_wgmma ? 32'(rs1_data[i * TCU_WG_FEDP_K + k_idx]) : a_wmma;
        end
        for (genvar j = 0; j < TCU_TC_N; ++j) begin : g_b
            wire [31:0] b_wmma;
            if (k_idx < TCU_TC_K) begin : g_lo
                assign b_wmma = 32'(rs2_data[b_off_wm + j * TCU_TC_K + k_idx]);
            end else begin : g_hi
                assign b_wmma = 32'b0;
            end
            assign b_cols[j][k_idx] = is_wgmma ? 32'(rs2_data[int'(b_off_wg) + j * TCU_WG_FEDP_K + k_idx]) : b_wmma;
        end
    end

    // They wait for the accumulator before the broadcast, where they are few.
    wire [TCU_TC_M-1:0][FEDP_K-1:0][31:0] a_rows_s;
    wire [TCU_TC_N-1:0][FEDP_K-1:0][31:0] b_cols_s;
    wire [TCU_TC_M*TCU_TC_N-1:0][31:0] c_regs, c_regs_s;
    wire [4:0] fmt_s_s, fmt_d_s;
    wire is_wgmma_s;
    for (genvar l = 0; l < TCU_TC_M * TCU_TC_N; ++l) begin : g_c_regs
        assign c_regs[l] = 32'(execute_if.data.rs3_data[l]);
    end
    VX_pipe_register #(
        .DATAW (1 + 5 + 5 + (TCU_TC_M * TCU_TC_N + (TCU_TC_M + TCU_TC_N) * FEDP_K) * 32),
        .DEPTH (2)
    ) pipe_operands (
        .clk      (clk),
        .reset    (reset),
        .enable   (1'b1),
        .data_in  ({is_wgmma,   fmt_s,   fmt_d,   c_regs,   b_cols,   a_rows}),
        .data_out ({is_wgmma_s, fmt_s_s, fmt_d_s, c_regs_s, b_cols_s, a_rows_s})
    );

    for (genvar i = 0; i < TCU_TC_M; ++i) begin : g_i
        for (genvar j = 0; j < TCU_TC_N; ++j) begin : g_j
            wire [31:0] acc_reg = acc_if.rd_data[i * TCU_TC_N + j];
            wire [31:0] c_val = ~is_wgmma_s      ? c_regs_s[i * TCU_TC_N + j] :
                                 acc_pipe[2].f16 ? {16'b0, (acc_pipe[2].high ? acc_reg[31:16] : acc_reg[15:0])}
                                                 : acc_reg;

        // Dual-side sparse lane mask
        `ifdef VX_CFG_TCU_TYPE_TFR
            wire [TCU_MAX_INPUTS-1:0] vld_mask_r;
            assign vld_mask_r = '1;
        `endif

            wire [4:0] fmt_s_r, fmt_d_r;
            wire [FEDP_K-1:0][31:0] a_row_r, b_col_r;
            wire [31:0] c_val_r;

            VX_pipe_register #(
                .DATAW (32 + 5 + 5 + FEDP_K * 32 + FEDP_K * 32)
            ) pipe_fedp (
                .clk      (clk),
                .reset    (reset),
                .enable   (1'b1),
                .data_in  ({c_val,   fmt_s_s, fmt_d_s, b_cols_s[j], a_rows_s[i]}),
                .data_out ({c_val_r, fmt_s_r, fmt_d_r, b_col_r, a_row_r})
            );

        `ifdef VX_CFG_TCU_TYPE_DPI
            VX_tcu_fedp_dpi #(
                .INSTANCE_ID (INSTANCE_ID),
                .LATENCY (FEDP_LATENCY),
                .N (FEDP_K),
                .SF (FEDP_SF)
            ) fedp (
                .clk   (clk),
                .reset (reset),
                .enable(1'b1),
                .fmt_s (fmt_s_r),
                .fmt_d (fmt_d_r),
                .a_row(a_row_r),
                .b_col(b_col_r),
                .c_val (c_val_r),
                .d_val (d_val[i][j])
            );
        `elsif VX_CFG_TCU_TYPE_BHF
            VX_tcu_fedp_bhf #(
                .INSTANCE_ID (INSTANCE_ID),
                .LATENCY (FEDP_LATENCY),
                .N (FEDP_K)
            ) fedp (
                .clk   (clk),
                .reset (reset),
                .enable(1'b1),
                .fmt_s (fmt_s_r),
                .fmt_d (fmt_d_r),
                .a_row(a_row_r),
                .b_col(b_col_r),
                .c_val (c_val_r),
                .d_val (d_val[i][j])
            );
        `elsif VX_CFG_TCU_TYPE_FPNEW
            VX_tcu_fedp_fpnew #(
                .INSTANCE_ID (INSTANCE_ID),
                .LATENCY (FEDP_LATENCY),
                .N (FEDP_K)
            ) fedp (
                .clk   (clk),
                .reset (reset),
                .enable(1'b1),
                .fmt_s (fmt_s_r),
                .fmt_d (fmt_d_r),
                .a_row (a_row_r),
                .b_col (b_col_r),
                .c_val (c_val_r),
                .d_val (d_val[i][j])
            );
        `elsif VX_CFG_TCU_TYPE_TFR
            VX_tcu_fedp_tfr #(
                .INSTANCE_ID (INSTANCE_ID),
                .LATENCY (FEDP_LATENCY),
                .N (FEDP_K),
                .SF (FEDP_SF),
                .USE_DSP (`VX_CFG_TCU_USE_DSP)
            ) fedp (
                .clk   (clk),
                .reset (reset),
                .enable(1'b1),
                .vld_mask(vld_mask_r),
                .fmt_s (fmt_s_r),
                .fmt_d (fmt_d_r),
                .a_row (a_row_r),
                .b_col (b_col_r),
                .c_val (c_val_r),
                .d_val (d_val[i][j])
            );
        `elsif VX_CFG_TCU_TYPE_DSP
            VX_tcu_fedp_dsp #(
                .INSTANCE_ID (INSTANCE_ID),
                .LATENCY (FEDP_LATENCY),
                .N (FEDP_K)
            ) fedp (
                .clk   (clk),
                .reset (reset),
                .enable(1'b1),
                .fmt_s (fmt_s_r),
                .fmt_d (fmt_d_r),
                .a_row(a_row_r),
                .b_col(b_col_r),
                .c_val (c_val_r),
                .d_val (d_val[i][j])
            );
        `else
            VX_tcu_fedp_no_implementation_selected fedp ();
        `endif

        `ifdef DBG_TRACE_TCU
            always @(posedge clk) begin
                if (execute_if.valid && execute_if.ready) begin
                    `TRACE(3, ("%t: %s FEDP-enq: wid=%0d, cta_id=%0d, i=%0d, j=%0d, m=%0d, n=%0d, a_row=", $time, INSTANCE_ID, execute_if.data.header.wid, execute_if.data.header.cta_id, i, j, step_m, step_n))
                    `TRACE_ARRAY1D(2, "0x%0h", a_rows[i], FEDP_K)
                    `TRACE(3, (", b_col="));
                    `TRACE_ARRAY1D(2, "0x%0h", b_cols[j], FEDP_K)
                    `TRACE(3, (" (#%0d)\n", execute_if.data.header.uuid));
                end
                if (result_if.valid && result_if.ready) begin
                    `TRACE(3, ("%t: %s FEDP-deq: wid=%0d, cta_id=%0d, i=%0d, j=%0d, d_val=0x%0h (#%0d)\n", $time, INSTANCE_ID, result_if.data.header.wid, result_if.data.header.cta_id, i, j, result_if.data.data[i * TCU_TC_N + j][31:0], result_if.data.header.uuid));
                end
                if (acc_if.wr_valid) begin
                    `TRACE(3, ("%t: %s FEDP-acc: wis=%0d, i=%0d, j=%0d, reg=f%0d, high=%b, d_val=0x%0h\n", $time, INSTANCE_ID, acc_if.wr_wis, i, j, acc_if.wr_reg, acc_if.wr_high, acc_if.wr_data[i * TCU_TC_N + j]));
                end
            end
        `endif // DBG_TRACE_TCU
        end
    end

    // -----------------------------------------------------------------------
    // Accumulator writes
    // -----------------------------------------------------------------------
    // Registered: the bank and the scoreboard are at the other end of the slice.

    reg [TCU_TC_M*TCU_TC_N-1:0][31:0] acc_wr_data_r;
    always @(posedge clk) begin
        for (integer l = 0; l < TCU_TC_M * TCU_TC_N; ++l) begin
            acc_wr_data_r[l] <= acc_pipe[ACC_LATENCY-1].f16 ? {2{d_val[l / TCU_TC_N][l % TCU_TC_N][15:0]}}
                                                            : d_val[l / TCU_TC_N][l % TCU_TC_N];
        end
    end
    assign acc_if.wr_valid = acc_pipe[ACC_LATENCY].valid;
    assign acc_if.wr_wis   = acc_pipe[ACC_LATENCY].wis;
    assign acc_if.wr_reg   = acc_pipe[ACC_LATENCY].regno;
    assign acc_if.wr_tmask = acc_pipe[ACC_LATENCY].tmask;
    assign acc_if.wr_f16   = acc_pipe[ACC_LATENCY].f16;
    assign acc_if.wr_high  = acc_pipe[ACC_LATENCY].high;
    assign acc_if.wr_data  = acc_wr_data_r;
    assign acc_if.wr_last  = acc_pipe[ACC_LATENCY].last;

    // -----------------------------------------------------------------------
    // Result landing queue
    // -----------------------------------------------------------------------
    // A stalled consumer parks completing results here (a slot was reserved
    // at admission), so the FEDP grid never needs a backpressure enable. An
    // unblocked result bypasses the queue and retires with no added latency.

    localparam RESULT_DATAW = TCU_TC_M * TCU_TC_N * 32;

    wire [RESULT_DATAW-1:0] landq_data;
    wire landq_empty, landq_full;

    wire landq_bypass = landq_empty && result_if.ready;
    wire landq_push   = fedp_done && ~landq_bypass;
    wire landq_pop    = result_fire && ~landq_empty;

    VX_fifo_queue #(
        .DATAW (RESULT_DATAW),
        .DEPTH (LANDQ_SIZE),
        .OUT_REG (1),
        .LUTRAM (1)
    ) landing_queue (
        .clk    (clk),
        .reset  (reset),
        .push   (landq_push),
        .pop    (landq_pop),
        .data_in(d_val),
        .data_out(landq_data),
        .empty  (landq_empty),
        `UNUSED_PIN(alm_empty),
        .full   (landq_full),
        `UNUSED_PIN(alm_full),
        `UNUSED_PIN(size)
    );

    assign result_if.valid = fedp_done || ~landq_empty;

    wire [RESULT_DATAW-1:0] result_data = landq_empty ? RESULT_DATAW'(d_val) : landq_data;

    `RUNTIME_ASSERT (~(landq_push && landq_full), ("%t: %s: result landing queue overflow", $time, INSTANCE_ID))

    // NaN-box the fp32 results for XLEN=64: upper 32 bits must be all-1s per RVF spec.
    for (genvar e = 0; e < TCU_TC_M * TCU_TC_N; ++e) begin : g_result
        if (`VX_CFG_XLEN > 32) begin : g_nanbox
            assign result_if.data.data[e] = {32'hffffffff, result_data[e * 32 +: 32]};
        end else begin : g_passthrough
            assign result_if.data.data[e] = result_data[e * 32 +: 32];
        end
    end

endmodule
