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

// The sending half of the ordering of stores into other SMs. A target
// acknowledges stores by the count, so the SM counts what it sent, under a
// phase bit that every store carries. A release flips the bit and waits until
// the old phase alone is acknowledged: stores sent meanwhile, by any warp,
// belong to the new phase and cannot prolong it.
//
// One wait at a time serves every requester that asked before it began, one
// per LSU block, and any warp that leaves its slot. Without an unacknowledged
// store a release goes on at once. Golden: dsm_release_ref.h.
module VX_dlmem_release import VX_gpu_pkg::*, VX_dlmem_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_REQS = `VX_CFG_NUM_LSU_BLOCKS,
    parameter CNT_W    = 16
) (
    input  wire                     clk,
    input  wire                     reset,

    // A release at the head of a requester, held until it leaves; it leaves
    // only when granted.
    input  wire [NUM_REQS-1:0]      request,
    input  wire [NUM_REQS-1:0]      leave,
    output wire [NUM_REQS-1:0]      granted,

    // Per warp, no store it sent is unacknowledged. exiting: a warp that is
    // not clean waits to be.
    input  wire                     exiting,
    output wire [`VX_CFG_NUM_WARPS-1:0] warp_clean,

    // A store leaves with this phase and is counted in the same cycle.
    output wire                     phase,
    input  wire                     sent_valid,
    input  wire [NW_WIDTH-1:0]      sent_wid,

    input  wire                     ack_valid,
    input  wire                     ack_phase,
    input  wire [DLMEM_ACK_W-1:0]   ack_count,

    output wire                     empty
);
    `UNUSED_SPARAM (INSTANCE_ID)

    reg                 phase_r, waiting_r;
    reg [1:0]           zero_r;         // per phase: nothing unacknowledged
    reg [1:0][CNT_W-1:0] count_r;
    reg [1:0][`VX_CFG_NUM_WARPS-1:0] dirty_r;
    reg [NUM_REQS-1:0]  served_r, done_r;

    wire clean = & zero_r;
    // The old phase takes no more stores, so its zero is final.
    wire ends  = waiting_r && zero_r[~phase_r];
    wire [NUM_REQS-1:0] open = request & ~done_r & ~leave;
    wire start = ~waiting_r && ~clean && ((| open) || exiting);

    always @(posedge clk) begin
        if (reset) begin
            phase_r   <= 1'b0;
            waiting_r <= 1'b0;
            served_r  <= '0;
            done_r    <= '0;
        end else begin
            phase_r   <= phase_r ^ start;
            waiting_r <= (waiting_r && ~ends) || start;
            // Once granted, a release stays so: a store that leaves meanwhile is a later one.
            done_r    <= (done_r | (served_r & {NUM_REQS{ends}}) | (open & {NUM_REQS{clean}})) & ~leave;
            if (start) begin
                served_r <= open;
            end else if (ends) begin
                served_r <= '0;
            end
        end
    end

    for (genvar p = 0; p < 2; ++p) begin : g_phases
        wire inc = sent_valid && (phase_r == 1'(p));
        wire dec = ack_valid && (ack_phase == 1'(p));
        wire [CNT_W-1:0] count_n = count_r[p] + CNT_W'(inc) - (dec ? CNT_W'(ack_count) : '0);
        wire zero_n = (count_n == '0);
        always @(posedge clk) begin
            if (reset) begin
                count_r[p] <= '0;
                zero_r[p]  <= 1'b1;
                dirty_r[p] <= '0;
            end else begin
                count_r[p] <= count_n;
                zero_r[p]  <= zero_n;
                if (zero_n) begin
                    dirty_r[p] <= '0;
                end else if (inc) begin
                    dirty_r[p][sent_wid] <= 1'b1;
                end
            end
        end
        `RUNTIME_ASSERT (~dec || (CNT_W'(ack_count) <= count_r[p]), ("%t: *** %s: %0d stores of phase %0d acknowledged, %0d sent", $time, INSTANCE_ID, ack_count, p, count_r[p]))
        `RUNTIME_ASSERT (~inc || ~(& count_r[p]), ("%t: *** %s: the store counter of phase %0d overflows", $time, INSTANCE_ID, p))
    end

    assign phase      = phase_r;
    assign granted    = {NUM_REQS{clean}} | done_r;
    assign warp_clean = ~(dirty_r[0] | dirty_r[1]);
    assign empty      = clean && ~waiting_r;

    `RUNTIME_ASSERT ((leave & ~(request & granted)) == '0, ("%t: *** %s: a release left before it was granted: %b", $time, INSTANCE_ID, leave))

`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (~reset && start) begin
            `TRACE(2, ("%t: %s release-wait: phase=%0d, stores=%0d, blocks=%b, exit=%b\n", $time, INSTANCE_ID,
                phase_r, count_r[phase_r], open, exiting))
        end
    end
`endif

endmodule
