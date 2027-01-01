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

module VX_scoreboard import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter ISSUE_ID = 0
) (
    input wire              clk,
    input wire              reset,

`ifdef PERF_ENABLE
    output reg [PERF_CTR_BITS-1:0] perf_stalls,
`endif

    input wire [NUM_EX_UNITS-1:0] fu_release,
    VX_writeback_if.slave   writeback_if,
    input warp_drain_t [PER_ISSUE_WARPS-1:0] warp_drain,
`ifdef VX_CFG_EXT_TCU_ENABLE
    // the tensor unit writes the last result of a warp's oldest WGMMA
    input wire              acc_done_valid,
    input wire [ISSUE_WIS_W-1:0] acc_done_wis,
    VX_tcu_seq_if.slave     tcu_seq_if,
`endif
    VX_ibuffer_if.slave     ibuffer_if [PER_ISSUE_WARPS],
    VX_scoreboard_if.master scoreboard_if,

    // the instruction granted this cycle
    output wire             issued_valid,
    output wire [ISSUE_WIS_W-1:0] issued_wis,
    output wire [EX_BITS-1:0] issued_ex
);
    `UNUSED_SPARAM (INSTANCE_ID)
    `UNUSED_PARAM (ISSUE_ID)
    `UNUSED_VAR ({writeback_if.data.sop, writeback_if.data.eop, writeback_if.data.wis})

    assign writeback_if.ready = 1'b1;

    localparam NUM_OPDS  = NUM_SRC_OPDS + 1;
    localparam IN_DATAW  = $bits(ibuffer_t);
    localparam OUT_DATAW = $bits(scoreboard_t) - ISSUE_WIS_W;
    localparam OUT_BUF   = 3; // Use skid buffer (SIZE=2, OUT_REG=1)
    // The special registers with one in-use bit.
    localparam [NUM_XREGS-1:0] XREGS_BUSY_BIT = ~((NUM_XREGS'(1) << XREG_UR) | (NUM_XREGS'(1) << XREG_ACC));
    // Writers of XREG_ACC in flight per warp. They have different destination
    // registers, so the limit is only met by a run of writes to x0.
    localparam ACC_BITS = 6;
    localparam [ACC_BITS-1:0] ACC_LIMIT = '1 - ACC_BITS'(1);

    // A quad source covers UR[idx..idx+3].
    function automatic logic [UREG_COUNT-1:0] ur_bits(input logic [NUM_REGS_BITS-1:0] idx, input logic quad);
        return UREG_COUNT'(quad ? 4'hF : 4'h1) << idx[UREG_BITS-1:0];
    endfunction

    // Per-FU dispatch credits: spent at issue, reclaimed on FU accept, so a
    // credit covers ops still in operand collection (not yet at the queue).
    wire [NUM_EX_UNITS-1:0] fu_issue;
    wire [NUM_EX_UNITS-1:0] fu_goingfull;

    // going-full (not full): a 1-slot guard band keeps outstanding <= queue
    // depth despite the registered suppress lag, so an issued op never stalls
    // in the shared operand-collection path and HoL-blocks another FU.
    // A warp that holds the slice for its uop sequence is exempt: a queue can be
    // shorter than the way from issue to the unit, so the limit would cap the
    // sequence below one uop per cycle, and no other warp may issue meanwhile.
    // Its uops then fill the pipeline up to the unit, which the count covers:
    // four places per collector, five in the buffers around them and the queue's.
    localparam FU_PATH_PLACES = 4 * `VX_CFG_NUM_OPCS + 5;
    wire fu_held;
    for (genvar e = 0; e < NUM_EX_UNITS; ++e) begin : g_fu_goingfull
        wire fu_overflow;
        VX_pending_size #(
            .SIZE     (FU_PATH_PLACES + dispatch_qsize(e) + 1),
            .ALM_FULL (dispatch_qsize(e) - 1)
        ) fu_pending (
            .clk        (clk),
            .reset      (reset),
            .incr       (fu_issue[e]),
            .decr       (fu_release[e]),
            `UNUSED_PIN (empty),
            `UNUSED_PIN (alm_empty),
            .full       (fu_overflow),
            .alm_full   (fu_goingfull[e]),
            `UNUSED_PIN (size)
        );
        `RUNTIME_ASSERT (~fu_overflow, ("%t: too many instructions on the way to unit %0d", $time, e))
    `ifndef SIMULATION
        `UNUSED_VAR (fu_overflow)
    `endif
    end

    VX_ibuffer_if staging_if [PER_ISSUE_WARPS]();
    wire [PER_ISSUE_WARPS-1:0] operands_ready;
`ifdef VX_CFG_EXT_TCU_ENABLE
    wire [PER_ISSUE_WARPS-1:0][TCU_WGMMA_CNT_W-1:0] acc_issued_cnt;
`endif

`ifdef PERF_ENABLE
    wire [PER_ISSUE_WARPS-1:0] stg_valid_in;
    for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_stg_valid_in
        assign stg_valid_in[w] = staging_if[w].valid;
    end

    wire perf_stall_per_cycle = |(stg_valid_in & ~operands_ready);

    always @(posedge clk) begin : g_perf_stalls
        if (reset) begin
            perf_stalls <= '0;
        end else begin
            perf_stalls <= perf_stalls + PERF_CTR_BITS'(perf_stall_per_cycle);
        end
    end
`endif

    for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_stanging_bufs
        VX_pipe_buffer #(
            .DATAW (IN_DATAW)
        ) stanging_buf (
            .clk      (clk),
            .reset    (reset),
            .valid_in (ibuffer_if[w].valid),
            .data_in  (ibuffer_if[w].data),
            .ready_in (ibuffer_if[w].ready),
            .valid_out(staging_if[w].valid),
            .data_out (staging_if[w].data),
            .ready_out(staging_if[w].ready)
        );
    end

    for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_scoreboard
        reg [NUM_REGS-1:0] inuse_regs, inuse_regs_n;
        reg [NUM_XREGS-1:0] inuse_xregs, inuse_xregs_n;

        wire ibuffer_fire = ibuffer_if[w].valid && ibuffer_if[w].ready;
        wire staging_fire = staging_if[w].valid && staging_if[w].ready;

        wire writeback_fire = writeback_if.valid && writeback_if.data.eop_wis[w];

        wire [NUM_OPDS-1:0] [NUM_REGS_BITS-1:0] ibf_opds, stg_opds;
        assign ibf_opds = {ibuffer_if[w].data.rs3, ibuffer_if[w].data.rs2, ibuffer_if[w].data.rs1, ibuffer_if[w].data.rd};
        assign stg_opds = {staging_if[w].data.rs3, staging_if[w].data.rs2, staging_if[w].data.rs1, staging_if[w].data.rd};

        wire [NUM_OPDS-1:0] ibf_used_rs = {ibuffer_if[w].data.used_rs, ibuffer_if[w].data.wb};
        wire [NUM_OPDS-1:0] stg_used_rs = {staging_if[w].data.used_rs, staging_if[w].data.wb};

        // Special-register dependency masks
        // wr_xregs[XREG_UR] marks rd as a UR, tracked per UR below; XREG_ACC has a count.
        wire [NUM_XREGS-1:0] ibf_xregs_mask = (ibuffer_if[w].data.rd_xregs | ibuffer_if[w].data.wr_xregs) & XREGS_BUSY_BIT;
        wire [NUM_XREGS-1:0] stg_xregs_mask = (staging_if[w].data.rd_xregs | staging_if[w].data.wr_xregs) & XREGS_BUSY_BIT;

        wire [UREG_COUNT-1:0] ibf_ur_wr = {UREG_COUNT{ibuffer_if[w].data.wr_xregs[XREG_UR]}} & ur_bits(ibuffer_if[w].data.rd, 1'b0);
        wire [UREG_COUNT-1:0] stg_ur_wr = {UREG_COUNT{staging_if[w].data.wr_xregs[XREG_UR]}} & ur_bits(staging_if[w].data.rd, 1'b0);
        wire [UREG_COUNT-1:0] ibf_ur_mask = ibf_ur_wr
            | ({UREG_COUNT{ibuffer_if[w].data.ur_rs[0] | ibuffer_if[w].data.ur_quad[0]}} & ur_bits(ibuffer_if[w].data.rs1, ibuffer_if[w].data.ur_quad[0]))
            | ({UREG_COUNT{ibuffer_if[w].data.ur_rs[1] | ibuffer_if[w].data.ur_quad[1]}} & ur_bits(ibuffer_if[w].data.rs2, ibuffer_if[w].data.ur_quad[1]))
            | ({UREG_COUNT{ibuffer_if[w].data.ur_rs[2]}} & ur_bits(ibuffer_if[w].data.rs3, 1'b0));
        wire [UREG_COUNT-1:0] stg_ur_mask = stg_ur_wr
            | ({UREG_COUNT{staging_if[w].data.ur_rs[0] | staging_if[w].data.ur_quad[0]}} & ur_bits(staging_if[w].data.rs1, staging_if[w].data.ur_quad[0]))
            | ({UREG_COUNT{staging_if[w].data.ur_rs[1] | staging_if[w].data.ur_quad[1]}} & ur_bits(staging_if[w].data.rs2, staging_if[w].data.ur_quad[1]))
            | ({UREG_COUNT{staging_if[w].data.ur_rs[2]}} & ur_bits(staging_if[w].data.rs3, 1'b0));

        reg [UREG_COUNT-1:0] inuse_urs, wb_inuse_urs, inuse_urs_n;
        always @(*) begin
            wb_inuse_urs = inuse_urs;
            if (writeback_fire && writeback_if.data.wr_xregs[XREG_UR]) begin
                wb_inuse_urs &= ~ur_bits(writeback_if.data.rd, 1'b0);
            end
            inuse_urs_n = wb_inuse_urs;
            if (staging_fire) begin
                inuse_urs_n |= stg_ur_wr;
            end
        end
        always @(posedge clk) begin
            if (reset) begin
                inuse_urs <= '0;
            end else begin
                inuse_urs <= inuse_urs_n;
            end
        end
        // An instruction that only writes XREG_ACC adds to it: such writers do not wait
        // for each other. One that reads it waits for all of them, and if it also writes
        // it (a CSR access to the flags) it holds the younger ones off.
        wire ibf_acc_rd  = ibuffer_if[w].data.rd_xregs[XREG_ACC];
        wire stg_acc_rd  = staging_if[w].data.rd_xregs[XREG_ACC];
        wire ibf_acc_add = ibuffer_if[w].data.wr_xregs[XREG_ACC] && ~ibf_acc_rd;
        wire stg_acc_add = staging_if[w].data.wr_xregs[XREG_ACC] && ~stg_acc_rd;
        wire stg_acc_own = staging_if[w].data.wr_xregs[XREG_ACC] && stg_acc_rd;

        reg [ACC_BITS-1:0] acc_count, wb_acc_count, acc_count_n;
        reg acc_owned, wb_acc_owned, acc_owned_n;
        always @(*) begin
            wb_acc_count = acc_count;
            wb_acc_owned = acc_owned;
            if (writeback_fire && writeback_if.data.wr_xregs[XREG_ACC]) begin
                // the owner has waited for every adder and holds the younger ones off
                if (acc_owned) begin
                    wb_acc_owned = 1'b0;
                end else begin
                    wb_acc_count = acc_count - ACC_BITS'(1);
                end
            end
            acc_count_n = wb_acc_count + ACC_BITS'(staging_fire && stg_acc_add);
            acc_owned_n = wb_acc_owned || (staging_fire && stg_acc_own);
        end
        always @(posedge clk) begin
            if (reset) begin
                acc_count <= '0;
                acc_owned <= 1'b0;
            end else begin
                acc_count <= acc_count_n;
                acc_owned <= acc_owned_n;
            end
        end
        wire acc_any  = (wb_acc_count != '0) || wb_acc_owned;
        wire acc_shut = (wb_acc_count >= ACC_LIMIT) || wb_acc_owned;
        wire ibf_abusy = (ibf_acc_rd && acc_any) || (ibf_acc_add && acc_shut);
        wire stg_abusy = (stg_acc_rd && acc_any) || (stg_acc_add && acc_shut);
        wire ibf_arsv  = (ibf_acc_rd && (stg_acc_add || stg_acc_own)) || (ibf_acc_add && stg_acc_own);
        wire stg_arsv  = stg_acc_own;

        wire ibf_ubusy = | (wb_inuse_urs & ibf_ur_mask);
        wire stg_ubusy = | (wb_inuse_urs & stg_ur_mask);
        wire ibf_ursv  = | (stg_ur_wr & ibf_ur_mask);
        wire stg_ursv  = | stg_ur_wr;

        wire [NUM_OPDS-1:0][REG_TYPES-1:0][RV_REGS-1:0] ibf_opd_mask, stg_opd_mask;

        for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_opd_masks
            for (genvar j = 0; j < REG_TYPES; ++j) begin : g_j
                assign ibf_opd_mask[i][j] = (1 << get_reg_idx(ibf_opds[i])) & {RV_REGS{ibf_used_rs[i] && get_reg_type(ibf_opds[i]) == j}};
                assign stg_opd_mask[i][j] = (1 << get_reg_idx(stg_opds[i])) & {RV_REGS{stg_used_rs[i] && get_reg_type(stg_opds[i]) == j}};
            end
        end

        // Writeback release feeds wb_inuse_regs, which the busy check reads; the
        // staging reserve is added on top to form the next state, inuse_regs_n.
        reg [NUM_REGS-1:0]  wb_inuse_regs;
        reg [NUM_XREGS-1:0] wb_inuse_xregs;
        always @(*) begin
            wb_inuse_regs  = inuse_regs;
            wb_inuse_xregs = inuse_xregs;
            if (writeback_fire) begin
                if (writeback_if.data.wb) begin
                    wb_inuse_regs[writeback_if.data.rd] = 0; // release rd
                end
                wb_inuse_xregs &= ~writeback_if.data.wr_xregs; // release special regs
            end
        end

        always @(*) begin
            inuse_regs_n  = wb_inuse_regs;
            inuse_xregs_n = wb_inuse_xregs;
            if (staging_fire) begin
                if (staging_if[w].data.wb) begin
                    inuse_regs_n |= stg_opd_mask[0]; // reserve rd
                end
                inuse_xregs_n |= staging_if[w].data.wr_xregs & XREGS_BUSY_BIT;
            end
        end

        // Data hazards and FU-congestion are one flop each; FU-lock is enforced
        // downstream by masking the arbiter requests.
        //
        // Whether this warp issues this cycle is decided by the out_arb grant,
        // which depends on every warp's operands_ready_r. Computing readiness
        // after that decision puts the whole arbitration in front of a
        // NUM_REGS-wide hazard reduction. Instead both outcomes are evaluated from state that
        // does not depend on the grant, and staging_fire only selects:
        //   hold: staging keeps its instr (or, if empty, takes the ibuffer's)
        //   fire: staging hands off, its rd is reserved, the ibuffer instr moves in
        // Either way the flop gets the value a post-grant evaluation would.
        //
        // Either outcome checks one of only two instrs, so each is reduced
        // against the released in-use set once and the outcomes select bits.
        wire [NUM_REGS-1:0] ibf_regs_mask = ibf_opd_mask[0] | ibf_opd_mask[1] | ibf_opd_mask[2] | ibf_opd_mask[3];
        wire [NUM_REGS-1:0] stg_regs_mask = stg_opd_mask[0] | stg_opd_mask[1] | stg_opd_mask[2] | stg_opd_mask[3];
        wire ibf_acc_busy, stg_acc_busy; // a WGMMA still computes a register named
        wire ibf_acc_rsv;                // the staging instr is a WGMMA that will
        wire [NUM_REGS-1:0] ibf_acc_mask, stg_acc_mask; // a WGMMA: all its accumulators
        wire stg_acc_wait;               // the staging instr waits for the tensor unit

    `ifdef VX_CFG_EXT_TCU_ENABLE
        // The accumulators of a WGMMA are f0-7, f0-15 or f0-31. Each of these
        // three blocks has the number of the warp's last WGMMA that computes
        // it. A warp's WGMMAs finish in order, so the block is written when the
        // count of finished ones reaches that number. A WGMMA itself waits only
        // for writes of other instructions: the tensor unit starts a warp's
        // WGMMAs in order.
        localparam ACC_CNT_W = TCU_WGMMA_CNT_W;
        reg [ACC_CNT_W-1:0] acc_issued, acc_done;
        reg [2:0][ACC_CNT_W-1:0] acc_number;
        reg [2:0] acc_valid, wb_acc_valid;

        function automatic logic [2:0] acc_blocks(input logic [RV_REGS-1:0] fregs);
            return {| fregs[31:16], | fregs[15:8], | fregs[7:0]};
        endfunction
        function automatic logic [2:0] wgmma_blocks(input logic [1:0] cd_nregs);
            return {cd_nregs[1], | cd_nregs, 1'b1};
        endfunction

        wire ibf_wgmma = (ibuffer_if[w].data.ex_type == EX_BITS'(EX_TCU))
                      && (ibuffer_if[w].data.op_type == INST_OP_BITS'(INST_TCU_WGMMA));
        wire stg_wgmma = (staging_if[w].data.ex_type == EX_BITS'(EX_TCU))
                      && (staging_if[w].data.op_type == INST_OP_BITS'(INST_TCU_WGMMA));
        wire [2:0] ibf_marks = {3{ibf_wgmma}} & wgmma_blocks(ibuffer_if[w].data.op_args.tcu.cd_nregs);
        wire [2:0] stg_marks = {3{stg_wgmma}} & wgmma_blocks(staging_if[w].data.op_args.tcu.cd_nregs);
        assign ibf_acc_mask = NUM_REGS'({{16{ibf_marks[2]}}, {8{ibf_marks[1]}}, {8{ibf_marks[0]}}}) << (REG_TYPE_F * RV_REGS);
        assign stg_acc_mask = NUM_REGS'({{16{stg_marks[2]}}, {8{stg_marks[1]}}, {8{stg_marks[0]}}}) << (REG_TYPE_F * RV_REGS);

        wire acc_done_fire = acc_done_valid && (acc_done_wis == ISSUE_WIS_W'(w));
        wire acc_issue_fire = staging_fire && stg_wgmma;
        wire [ACC_CNT_W-1:0] acc_done_n   = acc_done + ACC_CNT_W'(1);
        wire [ACC_CNT_W-1:0] acc_issued_n = acc_issued + ACC_CNT_W'(1);
        always @(*) begin
            for (integer b = 0; b < 3; ++b) begin
                wb_acc_valid[b] = acc_valid[b] && ~(acc_done_fire && (acc_number[b] == acc_done_n));
            end
        end
        always @(posedge clk) begin
            if (reset) begin
                acc_issued <= '0;
                acc_done   <= '0;
                acc_valid  <= '0;
            end else begin
                if (acc_done_fire) begin
                    acc_done <= acc_done_n;
                end
                if (acc_issue_fire) begin
                    acc_issued <= acc_issued_n;
                end
                acc_valid <= wb_acc_valid | ({3{staging_fire}} & stg_marks);
            end
            for (integer b = 0; b < 3; ++b) begin
                if (staging_fire && stg_marks[b]) begin
                    acc_number[b] <= acc_issued_n;
                end
            end
        end
        `RUNTIME_ASSERT (~acc_issue_fire || (acc_issued_n != acc_done), ("%t: more WGMMAs in flight than the scoreboard counts, wid=%0d", $time, w))
        `RUNTIME_ASSERT (~acc_done_fire || (acc_issued != acc_done), ("%t: a WGMMA finished that was not issued, wid=%0d", $time, w))

        wire [2:0] ibf_blocks = acc_blocks(ibf_regs_mask[REG_TYPE_F * RV_REGS +: RV_REGS]);
        wire [2:0] stg_blocks = acc_blocks(stg_regs_mask[REG_TYPE_F * RV_REGS +: RV_REGS]);
        assign ibf_acc_busy = | (wb_acc_valid & ibf_blocks);
        assign stg_acc_busy = | (wb_acc_valid & stg_blocks);
        assign ibf_acc_rsv  = | (stg_marks & ibf_blocks);

        // The tensor unit keeps the commands of warp 0 of each warpgroup, those
        // that have not started, and has VX_CFG_TCU_WGMMA_QUEUE places for them.
        // The other three warps have the same ones and leave only a count.
        wire queue_full;
        if (ISSUE_ID == 0) begin : g_acc_queue
            reg [ACC_CNT_W-1:0] acc_started;
            wire acc_start_fire = tcu_seq_if.start_valid && (tcu_seq_if.start_wis == ISSUE_WIS_W'(w));
            always @(posedge clk) begin
                if (reset) begin
                    acc_started <= '0;
                end else if (acc_start_fire) begin
                    acc_started <= acc_started + ACC_CNT_W'(1);
                end
            end
            wire [ACC_CNT_W-1:0] acc_queued = acc_issued - acc_started;
            assign queue_full = (acc_queued >= ACC_CNT_W'(`VX_CFG_TCU_WGMMA_QUEUE));
            `RUNTIME_ASSERT (~acc_start_fire || (acc_queued != '0), ("%t: a WGMMA started that was not issued, wid=%0d", $time, w))
        end else begin : g_no_acc_queue
            assign queue_full = 1'b0;
        end
        wire acc_full = (acc_issued_n == acc_done) || queue_full;

        // A WGMMA has left the pipeline when it computes. The warp may not end
        // before: it would free the shared memory and the registers it uses.
        wire stg_tmc = (staging_if[w].data.ex_type == EX_BITS'(EX_SFU))
                    && (staging_if[w].data.op_type == INST_OP_BITS'(INST_SFU_TMC));

        assign stg_acc_wait = (stg_wgmma && acc_full) || (stg_tmc && (acc_issued != acc_done));
        assign acc_issued_cnt[w] = acc_issued;
    `else
        assign ibf_acc_busy = 1'b0;
        assign stg_acc_busy = 1'b0;
        assign ibf_acc_rsv  = 1'b0;
        assign ibf_acc_mask = '0;
        assign stg_acc_mask = '0;
        assign stg_acc_wait = 1'b0;
    `endif

        wire ibf_busy  = (| (wb_inuse_regs & (ibf_regs_mask | ibf_acc_mask))) || ibf_acc_busy;
        wire stg_busy  = (| (wb_inuse_regs & (stg_regs_mask | stg_acc_mask))) || stg_acc_busy;
        wire ibf_xbusy = | (wb_inuse_xregs & ibf_xregs_mask);
        wire stg_xbusy = | (wb_inuse_xregs & stg_xregs_mask);

        // On fire the staging instr also reserves its rd and wr_xregs. Its
        // successor sees that reservation only through a register it names,
        // and a lone staging instr always names its own rd.
        wire [NUM_OPDS-1:0] ibf_reads_rd;
        for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_ibf_reads_rd
            assign ibf_reads_rd[i] = ibf_used_rs[i] && (ibf_opds[i] == stg_opds[0]);
        end
        wire stg_rsv_rd = staging_if[w].data.wb;
        wire ibf_rsv    = (stg_rsv_rd && ((| ibf_reads_rd) || (| (stg_opd_mask[0] & ibf_acc_mask))))
                       || ibf_acc_rsv
                       || (| (staging_if[w].data.wr_xregs & ibf_xregs_mask));
        wire stg_rsv    = stg_rsv_rd
                       || (| (staging_if[w].data.wr_xregs & stg_xregs_mask));

        wire hold_ibf = ibuffer_if[w].valid && ~staging_if[w].valid;
        wire fire_ibf = ibuffer_if[w].valid;

        wire hold_busy = hold_ibf ? (ibf_busy || ibf_xbusy || ibf_ubusy || ibf_abusy)
                                  : (stg_busy || stg_xbusy || stg_ubusy || stg_abusy);
        wire fire_busy = fire_ibf ? (ibf_busy || ibf_xbusy || ibf_ubusy || ibf_abusy || ibf_rsv || ibf_ursv || ibf_arsv)
                                  : (stg_busy || stg_xbusy || stg_ubusy || stg_abusy || stg_rsv || stg_ursv || stg_arsv);

        wire ibf_goingfull = fu_goingfull[ibuffer_if[w].data.ex_type];
        wire stg_goingfull = fu_goingfull[staging_if[w].data.ex_type];

        wire hold_full = hold_ibf ? ibf_goingfull : stg_goingfull;
        wire fire_full = fire_ibf ? ibf_goingfull : stg_goingfull;

        wire operands_ready_n = staging_fire ? ~fire_busy : ~hold_busy;
        reg operands_ready_r;
        reg fu_full_r;

    `ifdef SIMULATION
        // Per-operand busy view of the selected outcome, for the stall trace.
        wire [NUM_REGS-1:0] regs_mask = ibuffer_fire ? ibf_regs_mask : stg_regs_mask;
        wire [REG_TYPES-1:0][RV_REGS-1:0] in_use_mask = inuse_regs_n & regs_mask;
        wire [NUM_OPDS-1:0] operands_busy;
        for (genvar i = 0; i < NUM_OPDS; ++i) begin : g_operands_busy
            wire [REG_TYPE_BITS-1:0] rtype = get_reg_type(stg_opds[i]);
            assign operands_busy[i] = | (in_use_mask[rtype] & stg_opd_mask[i][rtype]);
        end
        wire xregs_busy = (| (inuse_xregs_n & (ibuffer_fire ? ibf_xregs_mask : stg_xregs_mask)))
                       || (ibuffer_fire ? ibf_abusy : stg_abusy);
        `UNUSED_VAR (xregs_busy)
    `else
        `UNUSED_VAR (ibuffer_fire)
    `endif

        always @(posedge clk) begin
            if (reset) begin
                inuse_regs  <= '0;
                inuse_xregs <= '0;
            end else begin
                inuse_regs  <= inuse_regs_n;
                inuse_xregs <= inuse_xregs_n;
            end
            operands_ready_r <= operands_ready_n;
            fu_full_r        <= staging_fire ? fire_full : hold_full;
        end

        // The drain status counts an instruction from the second cycle after its grant.
        reg issued_last;
        always @(posedge clk) begin
            issued_last <= staging_fire && ~reset;
        end
        wire warp_drain_t left = issued_last ? '0 : warp_drain[w];
        wire is_release = staging_if[w].data.op_args.lsu.amo_valid && staging_if[w].data.op_args.lsu.amo_rl;

        // A release is [CFENCE, op] and the CFENCE has waited for all the op waits
        // for. The op waits for the CFENCE itself only if that has writes to drain.
        reg fence_clean;
        always @(posedge clk) begin
            if (reset) begin
                fence_clean <= 1'b0;
            end else if (staging_fire) begin
                fence_clean <= (staging_if[w].data.ex_type == EX_BITS'(EX_LSU))
                            && (staging_if[w].data.op_type == INST_OP_BITS'(INST_LSU_CFENCE))
                            && left.clean;
            end
        end

        wire drain_wait = ((staging_if[w].data.ex_type == EX_BITS'(EX_SFU))
                        && ~inst_sfu_drained(INST_SFU_BITS'(staging_if[w].data.op_type), left))
                       || ((staging_if[w].data.ex_type == EX_BITS'(EX_LSU))
                        && ~inst_lsu_drained(INST_LSU_BITS'(staging_if[w].data.op_type), is_release, left)
                        && ~(is_release && fence_clean));

        assign operands_ready[w] = operands_ready_r && (~fu_full_r || fu_held) && ~drain_wait && ~stg_acc_wait;

    `ifdef SIMULATION
        reg [31:0] timeout_ctr;

        always @(posedge clk) begin
            if (reset) begin
                timeout_ctr <= '0;
            end else begin
                if (staging_if[w].valid && ~staging_if[w].ready) begin
                `ifdef DBG_TRACE_PIPELINE
                    `TRACE(4, ("%t: *** %s-stall: wid=%0d, PC=0x%0h, tmask=%b, cycles=%0d, opds_busy=%b, xregs_busy=%b (#%0d)\n",
                        $time, INSTANCE_ID, w, to_fullPC(staging_if[w].data.PC), staging_if[w].data.tmask, timeout_ctr,
                        operands_busy, xregs_busy, staging_if[w].data.uuid))
                `endif
                    timeout_ctr <= timeout_ctr + 1;
                end else if (ibuffer_fire) begin
                    timeout_ctr <= '0;
                end
            end
        end

        `RUNTIME_ASSERT((timeout_ctr < STALL_TIMEOUT),
            ("timeout: wid=%0d, PC=0x%0h, tmask=%b, cycles=%0d, inuse=%b (#%0d)",
                w, to_fullPC(staging_if[w].data.PC), staging_if[w].data.tmask, timeout_ctr,
                operands_busy, staging_if[w].data.uuid))

        `RUNTIME_ASSERT(~(writeback_fire && writeback_if.data.wb) || inuse_regs[writeback_if.data.rd] != 0,
            ("invalid writeback register: wid=%0d, PC=0x%0h, tmask=%b, rd=%0d (#%0d)",
                w, to_fullPC(writeback_if.data.PC), writeback_if.data.tmask, writeback_if.data.rd, writeback_if.data.uuid))

        `RUNTIME_ASSERT(~writeback_fire || ((writeback_if.data.wr_xregs & XREGS_BUSY_BIT & ~inuse_xregs) == '0),
            ("invalid writeback special register: wid=%0d, PC=0x%0h, tmask=%b, xregs=%b (#%0d)",
                w, to_fullPC(writeback_if.data.PC), writeback_if.data.tmask, writeback_if.data.wr_xregs, writeback_if.data.uuid))
        `RUNTIME_ASSERT(~(writeback_fire && writeback_if.data.wr_xregs[XREG_ACC]) || acc_owned || (acc_count != '0),
            ("invalid writeback of the flags: wid=%0d, PC=0x%0h (#%0d)",
                w, to_fullPC(writeback_if.data.PC), writeback_if.data.uuid))
        `RUNTIME_ASSERT(~(writeback_fire && writeback_if.data.wr_xregs[XREG_UR]) || ((ur_bits(writeback_if.data.rd, 1'b0) & ~inuse_urs) == '0),
            ("invalid writeback uniform register: wid=%0d, PC=0x%0h, ur=%0d (#%0d)",
                w, to_fullPC(writeback_if.data.PC), writeback_if.data.rd, writeback_if.data.uuid))
    `endif

    end

    wire [PER_ISSUE_WARPS-1:0] arb_valid_in;
    wire [PER_ISSUE_WARPS-1:0][OUT_DATAW-1:0] arb_data_in;
    wire [PER_ISSUE_WARPS-1:0] arb_ready_in;

    // FU lock: a sequence must not interleave with another warp at the same FU.
    // fu_locked ('1 = open, one-hot = locked) gates arb_valid_in so only the lock
    // holder is requested while it holds the lock.
    reg [PER_ISSUE_WARPS-1:0] fu_locked;
    reg fu_held_r;
    assign fu_held = fu_held_r;

    for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_arb_data_in
        // operands_ready carries data-hazard + FU-congestion; fu_locked adds the
        // FU-lock gate so only the lock holder is requested during a sequence.
        assign arb_valid_in[w] = staging_if[w].valid && operands_ready[w] && fu_locked[w];

        assign arb_data_in[w] = {
            staging_if[w].data.uuid,
            staging_if[w].data.cta_id,
            staging_if[w].data.tmask,
            staging_if[w].data.PC,
            staging_if[w].data.ex_type,
            staging_if[w].data.op_type,
            staging_if[w].data.op_args,
            staging_if[w].data.wb,
            staging_if[w].data.wr_xregs,
            staging_if[w].data.ur_rs,
            staging_if[w].data.ur_quad,
            staging_if[w].data.used_rs,
            staging_if[w].data.rd,
            staging_if[w].data.bytesel,
            staging_if[w].data.rs1,
            staging_if[w].data.rs2,
            staging_if[w].data.rs3,
            staging_if[w].data.fu_lock,
            staging_if[w].data.fu_unlock
        };
        assign staging_if[w].ready = arb_ready_in[w] && operands_ready[w];
    end

    localparam LOG_NUM_REQS = `LOG2UP(PER_ISSUE_WARPS);

    wire                    arb_valid;
    wire [LOG_NUM_REQS-1:0] arb_index;
    wire [PER_ISSUE_WARPS-1:0] arb_onehot;
    wire                    arb_ready;

    // Matrix arbiter scales better past 8 requesters; RR is cheaper below that.
    VX_generic_arbiter #(
        .NUM_REQS (PER_ISSUE_WARPS),
        .TYPE     ((PER_ISSUE_WARPS > 8) ? "M" : "R"),
        .STICKY   (1) // Greedy
    ) out_arb (
        .clk          (clk),
        .reset        (reset),
        .requests     (arb_valid_in),
        .grant_valid  (arb_valid),
        .grant_index  (arb_index),
        .grant_onehot (arb_onehot),
        .grant_ready  (arb_ready)
    );

    wire valid_out_w;
    wire [OUT_DATAW-1:0] data_out_w;
    wire ready_out_w;

    assign valid_out_w = arb_valid;
    assign data_out_w  = arb_data_in[arb_index];

    for (genvar i = 0; i < PER_ISSUE_WARPS; ++i) begin : g_arb_ready_in
        assign arb_ready_in[i] = ready_out_w && arb_onehot[i];
    end

    assign arb_ready = ready_out_w;

    // A sequence carries fu_lock on its first uop (acquire) and fu_unlock on its
    // last (release); 11 = single-uop default.

    wire issue_fire = valid_out_w && ready_out_w;

    wire [PER_ISSUE_WARPS-1:0][EX_BITS-1:0] staging_ex_vec;
    wire [PER_ISSUE_WARPS-1:0] staging_fu_lock_vec;
    wire [PER_ISSUE_WARPS-1:0] staging_fu_unlock_vec;
    for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_staging_fu_lock
        assign staging_ex_vec[w]        = staging_if[w].data.ex_type;
        assign staging_fu_lock_vec[w]   = staging_if[w].data.fu_lock;
        assign staging_fu_unlock_vec[w] = staging_if[w].data.fu_unlock;
    end

    wire [EX_BITS-1:0] issue_ex = staging_ex_vec[arb_index];

    assign issued_valid = issue_fire;
    assign issued_wis   = ISSUE_WIS_W'(arb_index);
    assign issued_ex    = issue_ex;

`ifdef VX_CFG_EXT_TCU_ENABLE
    // Taken here, where the count is that of the WGMMAs in front of it.
    wire [PER_ISSUE_WARPS-1:0] staging_grp;
    for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_staging_grp
        assign staging_grp[w] = (staging_if[w].data.op_type == INST_OP_BITS'(INST_TCU_COMMIT));
    end
    reg grp_valid_r;
    reg [ISSUE_WIS_W-1:0] grp_wis_r;
    reg [TCU_WGMMA_CNT_W-1:0] grp_number_r;
    always @(posedge clk) begin
        grp_valid_r  <= issue_fire && (issue_ex == EX_BITS'(EX_TCU)) && staging_grp[arb_index] && ~reset;
        grp_wis_r    <= ISSUE_WIS_W'(arb_index);
        grp_number_r <= acc_issued_cnt[arb_index];
    end
    assign tcu_seq_if.grp_valid  = grp_valid_r;
    assign tcu_seq_if.grp_wis    = grp_wis_r;
    assign tcu_seq_if.grp_number = grp_number_r;
    `UNUSED_VAR ({tcu_seq_if.start_valid, tcu_seq_if.start_wis})
`endif

    for (genvar e = 0; e < NUM_EX_UNITS; ++e) begin : g_fu_issue
        assign fu_issue[e] = issue_fire && (issue_ex == EX_BITS'(e));
    end

    // Lock to the granted warp on acquire, hold across its sequence, reopen on
    // release. arb_onehot is the granted warp, registered into fu_locked.
    wire issue_fu_lock   = staging_fu_lock_vec[arb_index];
    wire issue_fu_unlock = staging_fu_unlock_vec[arb_index];

    always @(posedge clk) begin
        if (reset) begin
            fu_locked <= '1;
            fu_held_r <= 1'b0;
        end else if (issue_fire) begin
            if (issue_fu_lock && ~issue_fu_unlock) begin
                fu_locked <= arb_onehot;
                fu_held_r <= 1'b1;
            end else if (issue_fu_unlock) begin
                fu_locked <= '1;
                fu_held_r <= 1'b0;
            end
        end
    end

    VX_elastic_buffer #(
        .DATAW   (LOG_NUM_REQS + OUT_DATAW),
        .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF)),
        .LUTRAM  (`TO_OUT_BUF_LUTRAM(OUT_BUF))
    ) out_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (valid_out_w),
        .ready_in  (ready_out_w),
        .data_in   ({arb_index, data_out_w}),
        .data_out  ({
            scoreboard_if.data.wis,
            scoreboard_if.data.uuid,
            scoreboard_if.data.cta_id,
            scoreboard_if.data.tmask,
            scoreboard_if.data.PC,
            scoreboard_if.data.ex_type,
            scoreboard_if.data.op_type,
            scoreboard_if.data.op_args,
            scoreboard_if.data.wb,
            scoreboard_if.data.wr_xregs,
            scoreboard_if.data.ur_rs,
            scoreboard_if.data.ur_quad,
            scoreboard_if.data.used_rs,
            scoreboard_if.data.rd,
            scoreboard_if.data.bytesel,
            scoreboard_if.data.rs1,
            scoreboard_if.data.rs2,
            scoreboard_if.data.rs3,
            scoreboard_if.data.fu_lock,
            scoreboard_if.data.fu_unlock
        }),
        .valid_out (scoreboard_if.valid),
        .ready_out (scoreboard_if.ready)
    );

endmodule
