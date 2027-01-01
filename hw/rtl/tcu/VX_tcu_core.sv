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

// The FEDP array of one block. It computes the micro-ops of two sources: those of
// the WGMMAs come from the sequencer with their operands (VX_tcu_wgmma), have the
// accumulator in the register file, and are never held; a WMMA micro-op comes as
// an instruction with register operands and takes a cycle that they leave free.

module VX_tcu_core import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    input wire          clk,
    input wire          reset,

    // A WGMMA micro-op. a: word kw of row i at [4i + kw]; b: word kw of column q
    // at [4q + kw]
    input wire          wg_valid,
    input tcu_wg_op_t   wg_op,
    input wire [TCU_FMT_WIDTH-1:0] wg_fmt_s,
    input wire [TCU_TC_M*TCU_TC_K-1:0][31:0] wg_a,
    input wire [TCU_TC_N*TCU_TC_K-1:0][31:0] wg_b,

    // WMMA micro-ops
    VX_execute_if.slave execute_if,

    // The accumulators of the WGMMAs, at the register file
    VX_tcu_acc_if.master acc_if,

    // Outputs
    VX_result_if.master result_if
);
    `UNUSED_SPARAM (INSTANCE_ID);

    // FEDP dot-product width in 32-bit words
    localparam FEDP_K = TCU_TC_K;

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

    localparam FEDP_SF = 1;
    `UNUSED_PARAM (FEDP_SF)

    wire [3:0] step_m = execute_if.data.op_args.tcu.step_m;
    wire [4:0] step_n = execute_if.data.op_args.tcu.step_n;

    // Only a WGMMA accumulates in f16, one half of the register per micro-op;
    // a WMMA has an f32 result.
    wire [4:0] fmt_s = wg_valid ? 5'(wg_fmt_s) : execute_if.data.op_args.tcu.fmt_s;
    wire [4:0] fmt_d = (wg_valid && wg_op.f16) ? 5'(TCU_FP16_ID) : 5'(TCU_FP32_ID);

    wire execute_fire = execute_if.valid && execute_if.ready;

    `UNUSED_VAR (execute_if.data)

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
            fedp_delay_pipe <= {execute_fire, fedp_delay_pipe[PIPE_LATENCY-1:1]};
        end
    end

    wire fedp_done = fedp_delay_pipe[0];

    wire landq_credits_full;
    VX_pending_size #(
        .SIZE (LANDQ_SIZE)
    ) landq_credits (
        .clk   (clk),
        .reset (reset),
        .incr  (execute_fire),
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
    assign execute_if.ready = ~wg_valid
                           && ~mdata_queue_full && ~landq_credits_full
                           && (~fedp_done || result_if.ready);

    VX_fifo_queue #(
        .DATAW ($bits(tcu_header_t)),
        .DEPTH (MDATA_QUEUE_DEPTH),
        .OUT_REG (1)
    ) mdata_queue (
        .clk    (clk),
        .reset  (reset),
        .push   (execute_fire),
        .pop    (result_fire),
        .data_in(execute_if.data.header),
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
    `STATIC_ASSERT (ACC_LATENCY == TCU_ACC_LATENCY, ("the sequencer counts with another accumulator latency"))

    typedef struct packed {
        logic       valid;
        tcu_wg_op_t op;
    } acc_op_t;

    // acc_pipe[a]: the micro-op taken a cycles ago
    acc_op_t acc_pipe [ACC_LATENCY+1];
    assign acc_pipe[0] = {wg_valid, wg_op};
    for (genvar a = 1; a <= ACC_LATENCY; ++a) begin : g_acc_pipe
        reg op_valid_r;
        tcu_wg_op_t op_r;
        always @(posedge clk) begin
            op_valid_r <= acc_pipe[a-1].valid && ~reset;
            op_r       <= acc_pipe[a-1].op;
        end
        assign acc_pipe[a] = {op_valid_r, op_r};
    end

    assign acc_if.rd_valid = acc_pipe[1].valid;
    assign acc_if.rd_wis   = acc_pipe[1].op.wis;
    assign acc_if.rd_reg   = acc_pipe[1].op.regno;

`ifdef SIMULATION
    // The sequencer keeps two uses of one accumulator far enough apart. The other
    // half of an f16 register may still be on its way, but not be written in the
    // cycle of the read: the bank then has no defined data for the word.
    for (genvar a = 1; a < ACC_LATENCY; ++a) begin : g_acc_check
        `RUNTIME_ASSERT (~(wg_valid && acc_pipe[a].valid && (acc_pipe[a].op.wis == wg_op.wis) && (acc_pipe[a].op.regno == wg_op.regno)
                        && ((a == ACC_LATENCY-1) || ~acc_pipe[a].op.f16 || ~wg_op.f16 || (acc_pipe[a].op.high == wg_op.high))),
            ("%t: %s: accumulator read before or in its write, wis=%0d, reg=f%0d", $time, INSTANCE_ID, wg_op.wis, wg_op.regno))
    end
`endif

    // -----------------------------------------------------------------------
    // Operand offset computation
    // -----------------------------------------------------------------------

    wire [OFF_W-1:0] a_off = (OFF_W'(step_m) & OFF_W'(TCU_A_SUB_BLOCKS-1)) << LG_A_BS;
    wire [OFF_W-1:0] b_off = (OFF_W'(step_n) & OFF_W'(TCU_B_SUB_BLOCKS-1)) << LG_B_BS;

    // -----------------------------------------------------------------------
    // FEDP grid: TCU_TC_M × TCU_TC_N compute elements
    // -----------------------------------------------------------------------

    wire [TCU_TC_M-1:0][TCU_TC_N-1:0][31:0] d_val;

    // One A row per i, one B column per j
    wire [TCU_TC_M-1:0][FEDP_K-1:0][31:0] a_rows;
    wire [TCU_TC_N-1:0][FEDP_K-1:0][31:0] b_cols;
    for (genvar k_idx = 0; k_idx < FEDP_K; ++k_idx) begin : g_operands
        for (genvar i = 0; i < TCU_TC_M; ++i) begin : g_a
            assign a_rows[i][k_idx] = wg_valid ? wg_a[i * FEDP_K + k_idx]
                                               : 32'(execute_if.data.rs1_data[a_off + i * FEDP_K + k_idx]);
        end
        for (genvar j = 0; j < TCU_TC_N; ++j) begin : g_b
            assign b_cols[j][k_idx] = wg_valid ? wg_b[j * FEDP_K + k_idx]
                                               : 32'(execute_if.data.rs2_data[b_off + j * FEDP_K + k_idx]);
        end
    end

    // They wait for the accumulator before the broadcast, where they are few.
    wire [TCU_TC_M-1:0][FEDP_K-1:0][31:0] a_rows_s;
    wire [TCU_TC_N-1:0][FEDP_K-1:0][31:0] b_cols_s;
    wire [TCU_TC_M*TCU_TC_N-1:0][31:0] c_regs, c_regs_s;
    wire [4:0] fmt_s_s, fmt_d_s;
    wire wg_valid_s;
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
        .data_in  ({wg_valid,   fmt_s,   fmt_d,   c_regs,   b_cols,   a_rows}),
        .data_out ({wg_valid_s, fmt_s_s, fmt_d_s, c_regs_s, b_cols_s, a_rows_s})
    );

    for (genvar i = 0; i < TCU_TC_M; ++i) begin : g_i
        for (genvar j = 0; j < TCU_TC_N; ++j) begin : g_j
            wire [31:0] acc_reg = acc_if.rd_data[i * TCU_TC_N + j];
            wire [31:0] c_val = ~wg_valid_s         ? c_regs_s[i * TCU_TC_N + j] :
                                 acc_pipe[2].op.f16 ? {16'b0, (acc_pipe[2].op.high ? acc_reg[31:16] : acc_reg[15:0])}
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
                if (wg_valid) begin
                    `TRACE(3, ("%t: %s FEDP-wg: wis=%0d, i=%0d, j=%0d, reg=f%0d, high=%b, a_row=", $time, INSTANCE_ID, wg_op.wis, i, j, wg_op.regno, wg_op.high))
                    `TRACE_ARRAY1D(2, "0x%0h", a_rows[i], FEDP_K)
                    `TRACE(3, (", b_col="));
                    `TRACE_ARRAY1D(2, "0x%0h", b_cols[j], FEDP_K)
                    `TRACE(3, ("\n"));
                end
                if (execute_fire) begin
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
            acc_wr_data_r[l] <= acc_pipe[ACC_LATENCY-1].op.f16 ? {2{d_val[l / TCU_TC_N][l % TCU_TC_N][15:0]}}
                                                            : d_val[l / TCU_TC_N][l % TCU_TC_N];
        end
    end
    assign acc_if.wr_valid = acc_pipe[ACC_LATENCY].valid;
    assign acc_if.wr_wis   = acc_pipe[ACC_LATENCY].op.wis;
    assign acc_if.wr_reg   = acc_pipe[ACC_LATENCY].op.regno;
    assign acc_if.wr_tmask = '1;
    assign acc_if.wr_f16   = acc_pipe[ACC_LATENCY].op.f16;
    assign acc_if.wr_high  = acc_pipe[ACC_LATENCY].op.high;
    assign acc_if.wr_data  = acc_wr_data_r;
    assign acc_if.wr_last  = acc_pipe[ACC_LATENCY].op.last;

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
