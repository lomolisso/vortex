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

// VX_lane_dispatch with flat ports, a fixed number of them for every shape. The
// tag travels in the PC; each operand word names its instruction, thread and
// operand, so a packet whose data and header belong to different instructions
// is seen.
module VX_lane_dispatch_top import VX_gpu_pkg::*; #(
    parameter NUM_LANES  = 16,
    parameter BLOCK_SIZE = 1,
    parameter MAX_FANOUT = 8,
    parameter MAX_PORTS  = 8
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire [MAX_PORTS-1:0]         in_valid,
    input  wire [MAX_PORTS-1:0][31:0]   in_tag,
    input  wire [MAX_PORTS-1:0][31:0]   in_tmask,
    output wire [MAX_PORTS-1:0]         in_ready,

    output wire [MAX_PORTS-1:0]         out_valid,
    output wire [MAX_PORTS-1:0][31:0]   out_tag,
    output wire [MAX_PORTS-1:0][31:0]   out_wid,
    output wire [MAX_PORTS-1:0][31:0]   out_tmask,  // by thread, not by lane
    output wire [MAX_PORTS-1:0]         out_sop,
    output wire [MAX_PORTS-1:0]         out_eop,
    output wire [MAX_PORTS-1:0]         out_data_ok,
    input  wire [MAX_PORTS-1:0]         out_ready
);
    localparam SIMD = `VX_CFG_SIMD_WIDTH;
    `STATIC_ASSERT (SIMD == `VX_CFG_NUM_THREADS && SIMD <= 32, ("unsupported shape"))
    `STATIC_ASSERT (`VX_CFG_ISSUE_WIDTH <= MAX_PORTS, ("too many issue slots"))

    `DECL_EXECUTE_T (pe, NUM_LANES);

    VX_dispatch_if dispatch_if [`VX_CFG_ISSUE_WIDTH]();
    VX_execute_if #(.data_t (pe_execute_t)) execute_if [BLOCK_SIZE]();

    function automatic [`VX_CFG_XLEN-1:0] operand(input [23:0] tag, input [5:0] thread, input [1:0] opd);
        operand = `VX_CFG_XLEN'({tag, thread, opd});
    endfunction

    for (genvar i = 0; i < MAX_PORTS; ++i) begin : g_in
        if (i < `VX_CFG_ISSUE_WIDTH) begin : g_slot
            dispatch_t data;
            always @(*) begin
                data       = '0;
                data.wis   = ISSUE_WIS_W'(in_tag[i]);
                data.tmask = SIMD'(in_tmask[i]);
                data.PC    = PC_BITS'(in_tag[i]);
                data.sop   = 1'b1;
                data.eop   = 1'b1;
                for (integer t = 0; t < SIMD; ++t) begin
                    data.rs1_data[t] = operand(in_tag[i][23:0], 6'(t), 2'd1);
                    data.rs2_data[t] = operand(in_tag[i][23:0], 6'(t), 2'd2);
                    data.rs3_data[t] = operand(in_tag[i][23:0], 6'(t), 2'd3);
                end
            end
            assign dispatch_if[i].valid = in_valid[i];
            assign dispatch_if[i].data  = data;
            assign in_ready[i] = dispatch_if[i].ready;
            `UNUSED_VAR (in_tmask[i])
        end else begin : g_none
            assign in_ready[i] = 1'b0;
            `UNUSED_VAR ({in_valid[i], in_tag[i], in_tmask[i]})
        end
    end

    VX_lane_dispatch #(
        .BLOCK_SIZE (BLOCK_SIZE),
        .NUM_LANES  (NUM_LANES),
        .OUT_BUF    (3),
        .MAX_FANOUT (MAX_FANOUT)
    ) lane_dispatch (
        .clk         (clk),
        .reset       (reset),
        .dispatch_if (dispatch_if),
        .execute_if  (execute_if)
    );

    for (genvar b = 0; b < MAX_PORTS; ++b) begin : g_out
        if (b < BLOCK_SIZE) begin : g_block
            pe_execute_t data;
            assign data = execute_if[b].data;

            wire [23:0] tag = 24'(data.header.PC);
            wire [31:0] first_thread = 32'(data.header.pid) * NUM_LANES;

            reg data_ok;
            always @(*) begin
                data_ok = 1'b1;
                for (integer l = 0; l < NUM_LANES; ++l) begin
                    if (data.header.tmask[l]
                     && (data.rs1_data[l] != operand(tag, 6'(first_thread + l), 2'd1)
                      || data.rs2_data[l] != operand(tag, 6'(first_thread + l), 2'd2)
                      || data.rs3_data[l] != operand(tag, 6'(first_thread + l), 2'd3))) begin
                        data_ok = 1'b0;
                    end
                end
            end

            assign out_valid[b]   = execute_if[b].valid;
            assign out_tag[b]     = 32'(data.header.PC);
            assign out_wid[b]     = 32'(data.header.wid);
            assign out_tmask[b]   = 32'(data.header.tmask) << first_thread;
            assign out_sop[b]     = data.header.sop;
            assign out_eop[b]     = data.header.eop;
            assign out_data_ok[b] = data_ok;
            assign execute_if[b].ready = out_ready[b];
            `UNUSED_VAR (data)
        end else begin : g_none
            assign out_valid[b]   = 1'b0;
            assign out_tag[b]     = '0;
            assign out_wid[b]     = '0;
            assign out_tmask[b]   = '0;
            assign out_sop[b]     = 1'b0;
            assign out_eop[b]     = 1'b0;
            assign out_data_ok[b] = 1'b0;
            `UNUSED_VAR (out_ready[b])
        end
    end

endmodule
