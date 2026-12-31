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

// One word bank of the SM array: sub-banks that take one access per cycle, each
// with a short queue of writes. A write always enters its queue and goes into the
// memory in the first cycle without a read there; a write to a row that already
// waits joins it, so a row waits at most once. A read takes the waiting bytes
// (sw/common/smem_bank_ref.h WriteQueues).
//
// The user keeps the room: no read of a sub-bank that is `full`, no client write
// to one that is `blocked`. A write-back is never refused: `blocked` leaves it
// its place, and a full sub-bank writes in every cycle.
module VX_sm_sram_bank #(
    parameter ROWS  = 512,      // of all sub-banks
    parameter SUBS  = 4,
    parameter DEPTH = 3,
    parameter BYTES = 4,
    parameter ROWW  = `CLOG2(ROWS)
) (
    input  wire                clk,
    input  wire                reset,

    output wire [SUBS-1:0]     full,
    output wire [SUBS-1:0]     blocked,
    output wire [SUBS-1:0]     beside,    // blocked, and this cycle's write-back goes there

    // data in the next cycle: with every write up to the read's own cycle, and
    // with the write-back of the cycle after it, whose atomic read before it
    input  wire                read,
    input  wire [ROWW-1:0]     raddr,
    output reg  [BYTES*8-1:0]  rdata,

    // write-back of an atomic
    input  wire                wb,
    input  wire [ROWW-1:0]     wb_addr,
    input  wire [BYTES-1:0]    wb_mask,
    input  wire [BYTES*8-1:0]  wb_data,

    // client write, after the write-back of the same cycle
    input  wire                write,
    input  wire [ROWW-1:0]     waddr,
    input  wire [BYTES-1:0]    wmask,
    input  wire [BYTES*8-1:0]  wdata
);
    localparam SUBW = `LOG2UP(SUBS);
    localparam IDXW = `LOG2UP(ROWS / SUBS);

    `STATIC_ASSERT(DEPTH >= 2, ("an atomic's write-back needs a place beside a waiting write"))

    wire [SUBW-1:0] r_sub, b_sub, w_sub;
    wire [IDXW-1:0] r_idx, b_idx, w_idx;
    VX_sm_sram_sub #(.SUBS (SUBS), .ROWS (ROWS)) sub_r (.row (raddr),   .sub (r_sub), .index (r_idx));
    VX_sm_sram_sub #(.SUBS (SUBS), .ROWS (ROWS)) sub_b (.row (wb_addr), .sub (b_sub), .index (b_idx));
    VX_sm_sram_sub #(.SUBS (SUBS), .ROWS (ROWS)) sub_w (.row (waddr),   .sub (w_sub), .index (w_idx));

    // The queues; entry 0 is the oldest and there are no gaps.
    reg [SUBS-1:0][DEPTH-1:0]              q_v;
    reg [SUBS-1:0][DEPTH-1:0][IDXW-1:0]    q_idx;
    reg [SUBS-1:0][DEPTH-1:0][BYTES-1:0]   q_be;
    reg [SUBS-1:0][DEPTH-1:0][BYTES*8-1:0] q_data;

    wire [SUBS-1:0]              ram_rd, ram_wr;
    wire [SUBS-1:0][BYTES-1:0]   ram_wmask;
    wire [SUBS-1:0][IDXW-1:0]    ram_waddr;
    wire [SUBS-1:0][BYTES*8-1:0] ram_wdata, ram_rdata;

    // Which entries wait for the rows written now.
    wire [DEPTH-1:0] b_same, w_same;
    for (genvar i = 0; i < DEPTH; ++i) begin : g_same
        assign b_same[i] = q_v[b_sub][i] && (q_idx[b_sub][i] == b_idx);
        assign w_same[i] = q_v[w_sub][i] && (q_idx[w_sub][i] == w_idx);
    end
    wire bw_same = (b_idx == w_idx);

    for (genvar s = 0; s < SUBS; ++s) begin : g_subs
        wire rd_s = read  && (r_sub == SUBW'(s));
        wire wb_s = wb    && (b_sub == SUBW'(s));
        wire wr_s = write && (w_sub == SUBW'(s));

        assign full[s]    = q_v[s][DEPTH-1];
        assign blocked[s] = q_v[s][DEPTH-1] || (wb_s && q_v[s][DEPTH-2]);
        assign beside[s]  = wb_s && q_v[s][DEPTH-2];

        wire pop = q_v[s][0] && ~rd_s;

        assign ram_rd[s]    = rd_s;
        assign ram_wr[s]    = pop && (|q_be[s][0]);
        assign ram_wmask[s] = q_be[s][0];
        assign ram_waddr[s] = q_idx[s][0];
        assign ram_wdata[s] = q_data[s][0];

        // the queue behind the write that leaves, then behind the write-back
        wire [DEPTH-1:0] v0      = pop ? (q_v[s] >> 1) : q_v[s];
        wire [DEPTH-1:0] b_join  = pop ? (b_same >> 1) : b_same;
        wire [DEPTH-1:0] b_place = (|b_join) ? b_join : (~v0 & DEPTH'({v0, 1'b1}));
        wire [DEPTH-1:0] b_here  = wb_s ? b_place : '0;
        wire [DEPTH-1:0] v1      = v0 | b_here;
        wire [DEPTH-1:0] w_join  = (pop ? (w_same >> 1) : w_same) | (bw_same ? b_here : '0);
        wire [DEPTH-1:0] w_place = (|w_join) ? w_join : (~v1 & DEPTH'({v1, 1'b1}));
        wire [DEPTH-1:0] w_here  = wr_s ? w_place : '0;

        always @(posedge clk) begin
            if (reset) begin
                q_v[s] <= '0;
            end else begin
                q_v[s] <= v1 | w_here;
            end
        end

        for (genvar i = 0; i < DEPTH; ++i) begin : g_entries
            wire [IDXW-1:0]    idx0;
            wire [BYTES-1:0]   be0;
            wire [BYTES*8-1:0] data0;
            if (i == DEPTH - 1) begin : g_last
                assign idx0  = q_idx[s][i];
                assign be0   = q_be[s][i];
                assign data0 = q_data[s][i];
            end else begin : g_shift
                assign idx0  = pop ? q_idx[s][i+1] : q_idx[s][i];
                assign be0   = pop ? q_be[s][i+1] : q_be[s][i];
                assign data0 = pop ? q_data[s][i+1] : q_data[s][i];
            end
            always @(posedge clk) begin
                if (pop || b_here[i] || w_here[i]) begin
                    q_idx[s][i] <= v0[i] ? idx0 : (b_here[i] ? b_idx : w_idx);
                    q_be[s][i]  <= (v0[i] ? be0 : '0) | (b_here[i] ? wb_mask : '0) | (w_here[i] ? wmask : '0);
                    for (integer k = 0; k < BYTES; ++k) begin
                        q_data[s][i][k*8 +: 8] <= (w_here[i] && wmask[k])   ? wdata[k*8 +: 8]
                                                : (b_here[i] && wb_mask[k]) ? wb_data[k*8 +: 8]
                                                                            : data0[k*8 +: 8];
                    end
                end
            end
        end

        `RUNTIME_ASSERT(~(rd_s && full[s]), ("%t: *** read of sub-bank %0d while its write queue is full", $time, s))
        `RUNTIME_ASSERT(~(wr_s && blocked[s]), ("%t: *** write to sub-bank %0d without a place in its queue", $time, s))
        `RUNTIME_ASSERT(~((wb_s && ~(|b_here)) || (wr_s && ~(|w_here))), ("%t: *** write queue %0d overflow", $time, s))
    end

    VX_ram #(
        .DATAW   (BYTES * 8),
        .SIZE    (ROWS / SUBS),
        .MASKW   (BYTES),
        .PORTS   ("1RW"),
        .BANKS   (SUBS),
        .LATENCY (1),
        .STORE   ("SRAM")
    ) memories (
        .clk      (clk),
        .reset    (reset),
        .read     (ram_rd),
        .raddr    ({SUBS{r_idx}}),
        `UNUSED_PIN (rd_ready),
        .rdata    (ram_rdata),
        .write    (ram_wr),
        .wmask    (ram_wmask),
        .waddr    (ram_waddr),
        .wdata    (ram_wdata),
        `UNUSED_PIN (wr_ready)
    );

    // Every write up to the read's cycle is in the memory or waits now.
    reg [SUBW-1:0] rsub_r;
    reg [IDXW-1:0] ridx_r;
    always @(posedge clk) begin
        if (read) begin
            rsub_r <= r_sub;
            ridx_r <= r_idx;
        end
    end
    always @(*) begin
        rdata = ram_rdata[rsub_r];
        for (integer k = 0; k < BYTES; ++k) begin
            for (integer i = 0; i < DEPTH; ++i) begin
                if (q_v[rsub_r][i] && (q_idx[rsub_r][i] == ridx_r) && q_be[rsub_r][i][k])
                    rdata[k*8 +: 8] = q_data[rsub_r][i][k*8 +: 8];
            end
            if (wb && (b_sub == rsub_r) && (b_idx == ridx_r) && wb_mask[k])
                rdata[k*8 +: 8] = wb_data[k*8 +: 8];
        end
    end

endmodule
