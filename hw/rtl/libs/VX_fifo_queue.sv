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

`include "VX_platform.vh"

`TRACING_OFF
module VX_fifo_queue #(
    parameter DATAW     = 32,
    parameter DEPTH     = 32,
    parameter ALM_FULL  = (DEPTH - 1),
    parameter ALM_EMPTY = 1,
    parameter OUT_REG   = 0,
    parameter LUTRAM    = 0,
    parameter RAM_LATENCY  = 1, // of the memory of a deep queue; the queue's timing does not change
    parameter RAM_INTERVAL = 1,
    parameter SIZEW     = `CLOG2(DEPTH+1)
) (
    input  wire             clk,
    input  wire             reset,
    input  wire             push,
    input  wire             pop,
    input  wire [DATAW-1:0] data_in,
    output wire [DATAW-1:0] data_out,
    output wire             empty,
    output wire             alm_empty,
    output wire             full,
    output wire             alm_full,
    output wire [SIZEW-1:0] size
);
    `STATIC_ASSERT(OUT_REG == 0 || OUT_REG == 1, ("OUT_REG must be 0 or 1!"))
    `STATIC_ASSERT(ALM_FULL > 0, ("alm_full must be greater than 0!"))
    `STATIC_ASSERT(ALM_FULL < DEPTH, ("alm_full must be smaller than size!"))
    `STATIC_ASSERT(ALM_EMPTY > 0, ("alm_empty must be greater than 0!"))
    `STATIC_ASSERT(ALM_EMPTY < DEPTH, ("alm_empty must be smaller than size!"))
    `STATIC_ASSERT(`IS_POW2(DEPTH), ("depth must be a power of 2!"))

    // Deep queues live in SRAM. An FPGA's block RAM has two ports and needs no wide rows.
`ifdef QUARTUS
    localparam IN_SRAM = 0;
`elsif VIVADO
    localparam IN_SRAM = 0;
`else
    localparam IN_SRAM = `RAM_IS_LARGE(DEPTH, DATAW);
`endif

    VX_pending_size #(
        .SIZE      (DEPTH),
        .ALM_EMPTY (ALM_EMPTY),
        .ALM_FULL  (ALM_FULL)
    ) pending_size (
        .clk   (clk),
        .reset (reset),
        .incr  (push),
        .decr  (pop),
        .empty (empty),
        .full  (full),
        .alm_empty(alm_empty),
        .alm_full(alm_full),
        .size  (size)
    );

    if (DEPTH == 1) begin : g_depth_1
        `UNUSED_PARAM (OUT_REG)
        `UNUSED_PARAM (LUTRAM)

        reg [DATAW-1:0] head_r;

        always @(posedge clk) begin
            if (push) begin
                head_r <= data_in;
            end
        end

        assign data_out = head_r;

    end else if (IN_SRAM) begin : g_sram
        `UNUSED_PARAM (OUT_REG)
        `UNUSED_PARAM (LUTRAM)

        VX_fifo_ram #(
            .DATAW    (DATAW),
            .DEPTH    (DEPTH),
            .LATENCY  (RAM_LATENCY),
            .INTERVAL (RAM_INTERVAL)
        ) fifo_ram (
            .clk      (clk),
            .reset    (reset),
            .push     (push),
            .pop      (pop),
            .data_in  (data_in),
            .data_out (data_out)
        );

    end else begin : g_depth_n
        `UNUSED_PARAM (RAM_LATENCY)
        `UNUSED_PARAM (RAM_INTERVAL)

        localparam ADDRW = `CLOG2(DEPTH);

        wire [DATAW-1:0] data_out_w;
        reg [ADDRW-1:0] rd_ptr_r;
        reg [ADDRW-1:0] wr_ptr_r;

        wire [ADDRW-1:0] rd_ptr_n = rd_ptr_r + ADDRW'(pop);

        always @(posedge clk) begin
            if (reset) begin
                wr_ptr_r <= '0;
                rd_ptr_r <= (OUT_REG != 0) ? 1 : 0;
            end else begin
                wr_ptr_r <= wr_ptr_r + ADDRW'(push);
                rd_ptr_r <= rd_ptr_n;
            end
        end

        // OUT_REG=0: asynchronous read of the head, from flip-flops. A full queue
        //   may pop the slot it pushes into.
        // OUT_REG=1: synchronous read. rd_ptr_r already leads the head by one, so
        //   present the look-ahead address (rd_ptr_n, the next read pointer): the
        //   registered read then returns ram[rd_ptr_r], maybe the word pushed now.
        //   The word read stays, so read again only when the pointer moves or the word
        //   it waits for is pushed.
        wire [ADDRW-1:0] rd_addr = (OUT_REG != 0) ? rd_ptr_n : rd_ptr_r;
        wire rd_en = (OUT_REG == 0) || pop || (push && (wr_ptr_r == rd_ptr_r));

        VX_ram #(
            .DATAW     (DATAW),
            .SIZE      (DEPTH),
            .LATENCY   ((OUT_REG != 0) ? 1 : 0),
            .COLLISION ((OUT_REG != 0) ? "NEW" : "OLD"),
            .STORE     (((OUT_REG != 0) && (LUTRAM == 0)) ? "AUTO" : "FLOPS")
        ) ram (
            .clk   (clk),
            .reset (reset),
            .read  (rd_en),
            .raddr (rd_addr),
            `UNUSED_PIN (rd_ready),
            .rdata (data_out_w),
            .write (push),
            .wmask (1'b1),
            .waddr (wr_ptr_r),
            .wdata (data_in),
            `UNUSED_PIN (wr_ready)
        );

        if (OUT_REG != 0) begin : g_out_reg
            reg [DATAW-1:0] data_out_r;
            wire going_empty = (ALM_EMPTY == 1) ? alm_empty : (size[ADDRW-1:0] == ADDRW'(1));
            wire bypass = push && (empty || (going_empty && pop));
            always @(posedge clk) begin
                if (bypass) begin
                    data_out_r <= data_in;
                end else if (pop) begin
                    data_out_r <= data_out_w;
                end
            end
            assign data_out = data_out_r;
        end else begin : g_no_out_reg
            assign data_out = data_out_w;
        end
    end

    `RUNTIME_ASSERT(~(push && ~pop) || ~full, ("runtime error: incrementing full queue"))
    `RUNTIME_ASSERT(~(pop && ~push) || ~empty, ("runtime error: decrementing empty queue"))

endmodule
`TRACING_ON
