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

// wgmma commit and wait groups of the warps of one TCU block.
//
// The boundary that a commit_group sets is the number of the warp's last WGMMA
// in front of it; the scoreboard gives it when the commit_group issues. It is
// pending until that WGMMA is done. wait_group N releases its warp once at most N
// groups are pending. N is at most 7, so the 8 newest boundaries decide, and
// a further one takes the place of the oldest.
//
// Timing: a wait accepted in cycle T is compared in T+1 and releases its warp in
// T+2; the last write of a WGMMA in cycle D counts from D+1. One release per
// cycle, lowest warp first.

module VX_tcu_groups import VX_gpu_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter BLOCK_ID = 0
) (
    input wire                       clk,
    input wire                       reset,

    // a commit_group behind the warp's WGMMA grp_number
    input wire                       grp_valid,
    input wire [ISSUE_WIS_W-1:0]     grp_wis,
    input wire [TCU_WGMMA_CNT_W-1:0] grp_number,

    // the last write of the warp's oldest WGMMA
    input wire                       done_valid,
    input wire [ISSUE_WIS_W-1:0]     done_wis,

    // a wait_group wait_n
    input wire                       wait_valid,
    input wire [ISSUE_WIS_W-1:0]     wait_wis,
    input wire [2:0]                 wait_n,

    VX_sched_unlock_if.master        unlock_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam PW     = PER_ISSUE_WARPS;
    localparam GROUPS = 8;
    localparam PTR_W  = `CLOG2(GROUPS);
    localparam SIZE_W = `CLOG2(GROUPS + 1);
    localparam CNT_W  = TCU_WGMMA_CNT_W;

    // The warps of one block are those of one issue slice.
    `STATIC_ASSERT (`VX_CFG_NUM_TCU_BLOCKS == `VX_CFG_ISSUE_WIDTH,
        ("wgmma groups need one TCU block per issue slice"))

    wire [PW-1:0] sat;   // a waiting warp whose groups are done

    for (genvar w = 0; w < PW; ++w) begin : g_warps
        reg [CNT_W-1:0]             done_r;
        reg [GROUPS-1:0][CNT_W-1:0] number_r;
        reg [GROUPS-1:0]            pending_r;
        reg [PTR_W-1:0]             next_r;
        reg                         waiting_r;
        reg [2:0]                   wait_n_r;

        wire grp_fire  = grp_valid && (grp_wis == ISSUE_WIS_W'(w));
        wire done_fire = done_valid && (done_wis == ISSUE_WIS_W'(w));
        wire wait_fire = wait_valid && (wait_wis == ISSUE_WIS_W'(w));

        // With what is done in this cycle: a boundary set now would miss it later.
        wire [CNT_W-1:0] done_n = done_r + CNT_W'(done_fire);

        always @(posedge clk) begin
            if (reset) begin
                done_r    <= '0;
                pending_r <= '0;
                next_r    <= '0;
                waiting_r <= 1'b0;
            end else begin
                done_r <= done_n;
                for (integer i = 0; i < GROUPS; ++i) begin
                    if (grp_fire && (next_r == PTR_W'(i))) begin
                        pending_r[i] <= (grp_number != done_n);
                    end else if (number_r[i] == done_n) begin
                        pending_r[i] <= 1'b0;
                    end
                end
                next_r    <= next_r + PTR_W'(grp_fire);
                waiting_r <= wait_fire || (waiting_r && ~sat[w]);
            end
            if (grp_fire) begin
                number_r[next_r] <= grp_number;
            end
            if (wait_fire) begin
                wait_n_r <= wait_n;
            end
        end

        wire [SIZE_W-1:0] size;
        `POP_COUNT (size, pending_r);
        assign sat[w] = waiting_r && (size <= SIZE_W'(wait_n_r));

        `RUNTIME_ASSERT (~wait_fire || ~waiting_r, ("%t: %s second wgmma wait of a warp: wid=%0d",
            $time, INSTANCE_ID, wis_to_wid(ISSUE_WIS_W'(w), ISSUE_ISW_W'(BLOCK_ID))))

    `ifdef DBG_TRACE_TCU
        always @(posedge clk) begin
            if (~reset && grp_fire) begin
                `TRACE(2, ("%t: %s commit_group: wid=%0d, issued=%0d, done=%0d\n",
                    $time, INSTANCE_ID, wis_to_wid(ISSUE_WIS_W'(w), ISSUE_ISW_W'(BLOCK_ID)), grp_number, done_n))
            end
            if (~reset && wait_fire) begin
                `TRACE(2, ("%t: %s wait_group: wid=%0d, n=%0d, pending=%0d\n",
                    $time, INSTANCE_ID, wis_to_wid(ISSUE_WIS_W'(w), ISSUE_ISW_W'(BLOCK_ID)), wait_n, size))
            end
            if (~reset && done_fire) begin
                `TRACE(2, ("%t: %s wgmma done: wid=%0d, number=%0d\n",
                    $time, INSTANCE_ID, wis_to_wid(ISSUE_WIS_W'(w), ISSUE_ISW_W'(BLOCK_ID)), done_n))
            end
        end
    `endif
    end

    reg [PW-1:0] ready_r;
    wire [PW-1:0] ready_n = ready_r | sat;
    wire [PW-1:0] pick;
    wire [`LOG2UP(PW)-1:0] pick_wis;
    wire pick_valid;

    VX_priority_encoder #(
        .N (PW)
    ) pick_enc (
        .data_in    (ready_n),
        .onehot_out (pick),
        .index_out  (pick_wis),
        .valid_out  (pick_valid)
    );

    reg unlock_valid_r;
    reg [NW_WIDTH-1:0] unlock_wid_r;
    always @(posedge clk) begin
        if (reset) begin
            ready_r        <= '0;
            unlock_valid_r <= 1'b0;
        end else begin
            ready_r        <= ready_n & ~pick;
            unlock_valid_r <= pick_valid;
        end
        unlock_wid_r <= wis_to_wid(ISSUE_WIS_W'(pick_wis), ISSUE_ISW_W'(BLOCK_ID));
    end

    assign unlock_if.valid = unlock_valid_r;
    assign unlock_if.wid   = unlock_wid_r;

`ifdef DBG_TRACE_TCU
    always @(posedge clk) begin
        if (~reset && unlock_valid_r) begin
            `TRACE(2, ("%t: %s wait-unlock: wid=%0d\n", $time, INSTANCE_ID, unlock_wid_r))
        end
    end
`endif

endmodule
