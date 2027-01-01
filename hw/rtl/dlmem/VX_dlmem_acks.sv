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

// The receiving half: counts, per source SM and phase, the stores performed
// here and returns the count in one acknowledgement, so a store costs no reply
// of its own. A count is due when it reaches THRESHOLD, or once a whole epoch
// of FLUSH cycles has passed without a further store of its kind, so none is
// kept for ever. The due counts leave in turn, one per cycle. Golden:
// dsm_release_ref.h.
module VX_dlmem_acks import VX_gpu_pkg::*, VX_dlmem_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_SRCS  = DLMEM_NCC,
    parameter THRESHOLD = `VX_CFG_DSM_ACK_THRESHOLD,
    parameter FLUSH     = `VX_CFG_DSM_ACK_FLUSH
) (
    input  wire                     clk,
    input  wire                     reset,

    // A store of (src, phase) is performed. It waits only for a full counter,
    // whose acknowledgement is then due.
    input  wire                     store_valid,
    input  wire [DLMEM_CORE_W-1:0]  store_src,
    input  wire                     store_phase,
    output wire                     store_ready,

    output wire                     ack_valid,
    output wire [DLMEM_CORE_W-1:0]  ack_dst,
    output wire                     ack_phase,
    output wire [DLMEM_ACK_W-1:0]   ack_count,
    input  wire                     ack_ready,

    output wire                     empty
);
    `UNUSED_SPARAM (INSTANCE_ID)

    localparam N      = NUM_SRCS * 2;
    localparam IDX_W  = `CLOG2(N);
    localparam EPOCH_W = `CLOG2(FLUSH);

    `STATIC_ASSERT (THRESHOLD >= 1 && THRESHOLD < (1 << DLMEM_ACK_W), ("the threshold does not fit the counters"))
    `STATIC_ASSERT (FLUSH >= 2 && `IS_POW2(FLUSH), ("an epoch must be a power of two of cycles"))

    reg [N-1:0][DLMEM_ACK_W-1:0] count_r;   // by source, then phase
    reg [N-1:0] due_r;
    reg [N-1:0] seen_r;                     // counted something in this epoch
    reg [N-1:0] used_r;                     // the count is not zero
    reg [EPOCH_W-1:0] epoch_r;

    wire wrap = (& epoch_r);
    always @(posedge clk) begin
        if (reset) begin
            epoch_r <= '0;
        end else begin
            epoch_r <= epoch_r + EPOCH_W'(1);
        end
    end

    wire [N-1:0] pick;
    wire ack_fire = ack_valid && ack_ready;
    VX_noc_pick #(
        .N (N)
    ) ack_pick (
        .clk      (clk),
        .reset    (reset),
        .requests (due_r),
        .used     (ack_fire),
        .pick     (pick)
    );

    wire [IDX_W-1:0] pick_idx;
    VX_onehot_encoder #(
        .N (N)
    ) pick_enc (
        .data_in   (pick),
        .data_out  (pick_idx),
        `UNUSED_PIN (valid_out)
    );

    assign ack_valid = (| due_r);
    assign ack_dst   = DLMEM_CORE_W'(pick_idx >> 1);
    assign ack_phase = pick_idx[0];
    assign ack_count = count_r[pick_idx];

    wire [IDX_W-1:0] store_idx = IDX_W'({store_src, store_phase});
    assign store_ready = ~(& count_r[store_idx]);
    wire store_fire = store_valid && store_ready;

    for (genvar i = 0; i < N; ++i) begin : g_counts
        wire in  = store_fire && (store_idx == IDX_W'(i));
        wire out = ack_fire && pick[i];
        // A store counted in the cycle its acknowledgement leaves goes into the next one.
        wire [DLMEM_ACK_W-1:0] count_n = (out ? '0 : count_r[i]) + DLMEM_ACK_W'(in);
        always @(posedge clk) begin
            if (reset) begin
                count_r[i] <= '0;
                due_r[i]   <= 1'b0;
                seen_r[i]  <= 1'b0;
                used_r[i]  <= 1'b0;
            end else begin
                count_r[i] <= count_n;
                used_r[i]  <= in || (used_r[i] && ~out);
                due_r[i]   <= (due_r[i] && ~out)
                           || (in && (count_n >= DLMEM_ACK_W'(THRESHOLD)))
                           || (wrap && ~seen_r[i] && used_r[i] && ~out && ~in);
                seen_r[i]  <= in || (seen_r[i] && ~wrap);
            end
        end
    end

    assign empty = ~(| used_r);

    `RUNTIME_ASSERT (~store_valid || (32'(store_src) < NUM_SRCS), ("%t: *** %s: a store from SM %0d", $time, INSTANCE_ID, store_src))

endmodule
