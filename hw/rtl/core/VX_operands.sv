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

module VX_operands import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter ISSUE_ID  = 0
) (
    input wire              clk,
    input wire              reset,

`ifdef PERF_ENABLE
    output wire [PERF_CTR_BITS-1:0] perf_stalls,
`endif

    VX_writeback_if.slave   writeback_if,
`ifdef VX_CFG_EXT_TCU_ENABLE
    VX_tcu_acc_if.slave     tcu_acc_if,
`endif
    VX_scoreboard_if.slave  scoreboard_if,
    VX_operands_if.master   operands_if
);
    `UNUSED_SPARAM (ISSUE_ID)

    localparam OUT_DATAW = $bits(operands_t);

    // LSU cannot handle partial requests from multiple warps at the same time:
    // an instruction's SIMD packets leave the collectors back to back
    localparam OUT_ARB_STICKY = (`VX_CFG_NUM_OPCS != 1) && (SIMD_COUNT != 1);

`ifdef PERF_ENABLE
    wire [`VX_CFG_NUM_OPCS-1:0][PERF_CTR_BITS-1:0] per_opc_perf_stalls;
`endif

    VX_operands_if per_opc_operands_if[`VX_CFG_NUM_OPCS]();

    wire [NUM_OPCS_W-1:0] sb_opc, wb_opc;
    if (`VX_CFG_NUM_OPCS != 1) begin : g_wis_opc
        assign sb_opc = scoreboard_if.data.wis[NUM_OPCS_W-1:0];
        assign wb_opc = writeback_if.data.wis[NUM_OPCS_W-1:0];
    end else begin : g_wis_opc
        assign sb_opc = 0;
        assign wb_opc = 0;
    end

    wire [`VX_CFG_NUM_OPCS-1:0] writeback_ready_in;
    assign writeback_if.ready = writeback_ready_in[wb_opc];

`ifdef VX_CFG_EXT_TCU_ENABLE
    `UNUSED_VAR (tcu_acc_if.wr_last)
    wire [NUM_OPCS_W-1:0] acc_rd_opc, acc_wr_opc;
    if (`VX_CFG_NUM_OPCS != 1) begin : g_acc_opc
        assign acc_rd_opc = tcu_acc_if.rd_wis[NUM_OPCS_W-1:0];
        assign acc_wr_opc = tcu_acc_if.wr_wis[NUM_OPCS_W-1:0];
    end else begin : g_acc_opc
        assign acc_rd_opc = 0;
        assign acc_wr_opc = 0;
    end
    reg [NUM_OPCS_W-1:0] acc_rd_opc_r;
    always @(posedge clk) begin
        acc_rd_opc_r <= acc_rd_opc;
    end
    wire [`VX_CFG_NUM_OPCS-1:0][`VX_CFG_SIMD_WIDTH-1:0][31:0] acc_rd_data;
    assign tcu_acc_if.rd_data = acc_rd_data[acc_rd_opc_r];
`endif

    wire [`VX_CFG_NUM_OPCS-1:0] scoreboard_ready_in;
    assign scoreboard_if.ready = scoreboard_ready_in[sb_opc];

    for (genvar i = 0; i < `VX_CFG_NUM_OPCS; i++) begin : g_collectors
        // select scoreboard interface
        VX_scoreboard_if opc_scoreboard_if();
        assign opc_scoreboard_if.valid = scoreboard_if.valid && (sb_opc == i);
        assign opc_scoreboard_if.data  = scoreboard_if.data;
        assign scoreboard_ready_in[i]  = opc_scoreboard_if.ready;

        // select writeback interface
        VX_writeback_if opc_writeback_if();
        assign opc_writeback_if.valid = writeback_if.valid && (writeback_if.data.wb || writeback_if.data.wr_xregs[XREG_UR]) && (wb_opc == i);
        assign opc_writeback_if.data  = writeback_if.data;
        assign writeback_ready_in[i]  = opc_writeback_if.ready;

    `ifdef VX_CFG_EXT_TCU_ENABLE
        VX_tcu_acc_if opc_acc_if();
        assign opc_acc_if.rd_valid = tcu_acc_if.rd_valid && (acc_rd_opc == i);
        assign opc_acc_if.rd_wis   = tcu_acc_if.rd_wis;
        assign opc_acc_if.rd_reg   = tcu_acc_if.rd_reg;
        assign acc_rd_data[i]      = opc_acc_if.rd_data;
        assign opc_acc_if.wr_valid = tcu_acc_if.wr_valid && (acc_wr_opc == i);
        assign opc_acc_if.wr_wis   = tcu_acc_if.wr_wis;
        assign opc_acc_if.wr_reg   = tcu_acc_if.wr_reg;
        assign opc_acc_if.wr_tmask = tcu_acc_if.wr_tmask;
        assign opc_acc_if.wr_f16   = tcu_acc_if.wr_f16;
        assign opc_acc_if.wr_high  = tcu_acc_if.wr_high;
        assign opc_acc_if.wr_data  = tcu_acc_if.wr_data;
        assign opc_acc_if.wr_last  = tcu_acc_if.wr_last;
    `endif

        VX_opc_unit #(
            .INSTANCE_ID  (`SFORMATF(("%s-collector%0d", INSTANCE_ID, i))),
            .NUM_BANKS    (`VX_CFG_NUM_GPR_BANKS),
            .OUT_BUF      (3)
        ) opc_unit (
            .clk          (clk),
            .reset        (reset),
        `ifdef PERF_ENABLE
            .perf_stalls  (per_opc_perf_stalls[i]),
        `endif
            .writeback_if (opc_writeback_if),
        `ifdef VX_CFG_EXT_TCU_ENABLE
            .tcu_acc_if   (opc_acc_if),
        `endif
            .scoreboard_if(opc_scoreboard_if),
            .operands_if  (per_opc_operands_if[i])
        );
    end

    `ITF_TO_AOS (per_opc_operands, per_opc_operands_if, `VX_CFG_NUM_OPCS, OUT_DATAW)

    wire [`VX_CFG_NUM_OPCS-1:0] arb_valid_in, arb_ready_in;
    wire [`VX_CFG_NUM_OPCS-1:0] packet_allowed, seq_allowed;
    assign arb_valid_in = per_opc_operands_valid & packet_allowed & seq_allowed;
    assign per_opc_operands_ready = arb_ready_in & packet_allowed & seq_allowed;

    if (`VX_CFG_NUM_OPCS != 1) begin : g_seq_lock
        // Warps leave their collectors out of issue order, so a unit takes a uop
        // sequence from one collector until its last uop has passed. The other
        // units stay open to the other collectors.
        reg [NUM_EX_UNITS-1:0] seq_open;
        reg [NUM_EX_UNITS-1:0][NUM_OPCS_W-1:0] seq_opc;
        wire [`VX_CFG_NUM_OPCS-1:0][EX_BITS-1:0] opc_ex;
        wire [`VX_CFG_NUM_OPCS-1:0] opc_first, opc_last;
        for (genvar i = 0; i < `VX_CFG_NUM_OPCS; ++i) begin : g_allowed
            wire fire = arb_valid_in[i] && per_opc_operands_ready[i];
            assign opc_ex[i] = per_opc_operands_if[i].data.ex_type;
            assign opc_first[i] = fire && per_opc_operands_if[i].data.fu_lock && ~per_opc_operands_if[i].data.fu_unlock;
            assign opc_last[i] = fire && per_opc_operands_if[i].data.fu_unlock && per_opc_operands_if[i].data.eop;
            assign seq_allowed[i] = ~seq_open[opc_ex[i]] || (seq_opc[opc_ex[i]] == NUM_OPCS_W'(i));
        end
        always @(posedge clk) begin
            if (reset) begin
                seq_open <= '0;
            end else begin
                for (integer i = 0; i < `VX_CFG_NUM_OPCS; ++i) begin
                    if (opc_first[i]) begin
                        seq_open[opc_ex[i]] <= 1;
                        seq_opc[opc_ex[i]] <= NUM_OPCS_W'(i);
                    end
                    if (opc_last[i]) begin
                        seq_open[opc_ex[i]] <= 0;
                    end
                end
            end
        end
    end else begin : g_no_seq_lock
        assign seq_allowed = '1;
    end

    if (OUT_ARB_STICKY) begin : g_opc_lock
        // A collector can drop valid between the SIMD packets of one instruction
        // (operand bank conflict), which ends a sticky grant; the lock holds the
        // other collectors off until that instruction's eop packet is accepted.
        reg locked;
        reg [NUM_OPCS_W-1:0] locked_opc;
        wire [`VX_CFG_NUM_OPCS-1:0] opc_eop;
        for (genvar i = 0; i < `VX_CFG_NUM_OPCS; ++i) begin : g_allowed
            assign opc_eop[i] = per_opc_operands_if[i].data.eop;
            assign packet_allowed[i] = ~locked || (locked_opc == NUM_OPCS_W'(i));
        end
        always @(posedge clk) begin
            if (reset) begin
                locked <= 0;
                locked_opc <= '0;
            end else begin
                for (integer i = 0; i < `VX_CFG_NUM_OPCS; ++i) begin
                    if (arb_valid_in[i] && per_opc_operands_ready[i]) begin
                        locked <= ~opc_eop[i];
                        locked_opc <= NUM_OPCS_W'(i);
                    end
                end
            end
        end
    end else begin : g_no_opc_lock
        assign packet_allowed = '1;
    end

    // Round-robin (not fixed-priority): collectors are fed by wis % NUM_OPCS,
    // so a fixed-priority merge starves the highest-index collector once
    // NUM_OPCS > 2 (e.g. warp 3 -> OPC 3 at 16 warps), stalling its operand
    // reads indefinitely. Round-robin guarantees each collector is served.
    VX_stream_arb #(
        .NUM_INPUTS  (`VX_CFG_NUM_OPCS),
        .NUM_OUTPUTS (1),
        .DATAW       (OUT_DATAW),
        .ARBITER     ("R"),
        .STICKY      (OUT_ARB_STICKY),
        .OUT_BUF     ((`VX_CFG_NUM_OPCS > 1) ? 3 : 0)
    ) output_arb (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (arb_valid_in),
        .data_in   (per_opc_operands_data),
        .ready_in  (arb_ready_in),
        .valid_out (operands_if.valid),
        .data_out  (operands_if.data),
        .ready_out (operands_if.ready),
        `UNUSED_PIN (sel_out)
    );

`ifdef PERF_ENABLE
    wire [PERF_CTR_BITS-1:0] perf_stalls_w;
    VX_reduce_tree #(
        .IN_W (PERF_CTR_BITS),
        .N    (`VX_CFG_NUM_OPCS),
        .OP   ("+")
    ) perf_stalls_reduce (
        .data_in  (per_opc_perf_stalls),
        .data_out (perf_stalls_w)
    );
    `BUFFER(perf_stalls, perf_stalls_w);
`endif

endmodule
