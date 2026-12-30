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

// Fences. A mark goes through every lane behind what the same input brought
// before; the fence has passed when all marks are through and memory has
// answered the I/O accesses that were under way. A plain fence, or an
// invalidate, leaves its input at once and is answered when it has passed. One
// that also reads, and a flush, keep their input until then: the read goes to
// its lane afterwards, and the flush empties the tags first. An invalidate
// finds nothing to do, because no other home has its lines here.
module VX_l2_fence import VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter N = L2_LANES
) (
    input  wire                         clk,
    input  wire                         reset,
    input  noc_node_t                   self,

    // the flits at the inputs
    input  wire                         first_side,     // served before the other
    input  wire [1:0]                   valid,
    input  noc_req_flit_t [1:0]         flit,
    input  wire [1:0]                   all_room,       // in the queues of all lanes
    input  wire [1:0]                   lane_room,      // in that of the lane of its line
    output wire [1:0]                   take,
    output wire [1:0]                   mark,           // goes into all lanes now
    output wire [L2_FENCEW-1:0]         mark_id,
    output wire [1:0]                   look,           // its read goes to its lane now

    input  wire [N-1:0]                 passes,         // a mark
    input  wire [N-1:0][L2_FENCEW-1:0]  pass_id,
    input  wire [N-1:0]                 coherent,       // copies elsewhere are gone
    input  wire [L2_IOS-1:0]            io_busy,

    output wire                         flush_start,
    output wire                         flush_stop,
    output wire                         flush_walk,
    input  wire [N-1:0]                 drained,
    input  wire [N-1:0]                 walked,
    input  wire                         all_acked,

    output wire [1:0][L2_FENCES-1:0]    answer_valid,   // of each side
    output l2_answer_t [L2_FENCES-1:0]  answer,
    input  wire [1:0][L2_FENCES-1:0]    answer_taken
);
    localparam F = L2_FENCES;

    typedef enum logic [1:0] {
        IDLE    = 2'd0,
        DRAIN   = 2'd1,     // the misses come home, no look enters
        WALKING = 2'd2,
        FLUSHED = 2'd3
    } flush_e;

    reg         [F-1:0]             used, open;         // open: its answer may go
    reg         [F-1:0][N-1:0]      lanes;
    reg         [F-1:0][L2_IOS-1:0] ios;
    l2_answer_t [F-1:0]             entries;
    flush_e                         flush;
    reg                             flush_owner;

    reg  [1:0]                      waits;              // an input that is kept
    reg  [1:0][L2_FENCEW-1:0]       mine;

    wire [F-1:0] passed;
    for (genvar n = 0; n < F; ++n) begin : g_passed
        assign passed[n] = (lanes[n] == '0) && (ios[n] == '0) && (& coherent);
    end

    wire                 free_valid;
    wire [F-1:0]         free_onehot;
    VX_priority_encoder #(
        .N (F)
    ) free_entry (
        .data_in    (~used),
        .onehot_out (free_onehot),
        .index_out  (mark_id),
        .valid_out  (free_valid)
    );

    wire [1:0] is_flush, reads, asks, goes, starts;
    for (genvar i = 0; i < 2; ++i) begin : g_sides
        noc_req_hdr_t hdr;
        assign hdr = flit[i].hdr;
        assign is_flush[i] = (hdr.op == NOC_FLUSH);
        assign reads[i]    = (hdr.smask != '0);
        assign asks[i]     = valid[i] && ~waits[i] && free_valid && all_room[i];

        wire flushed   = (flush == FLUSHED) && (flush_owner == 1'(i));
        wire ends      = valid[i] && waits[i] && passed[mine[i]];
        assign starts[i] = ends && is_flush[i] && (flush == IDLE);
        assign goes[i]   = ends && (~is_flush[i] || flushed) && (~reads[i] || lane_room[i]);
        assign look[i]   = goes[i] && reads[i];
        assign take[i]   = goes[i] || (mark[i] && ~is_flush[i] && ~reads[i]);
        `UNUSED_VAR (hdr)
    end
    assign mark[0] = asks[0] && (~first_side || ~asks[1]);
    assign mark[1] = asks[1] && (first_side || ~asks[0]);

    wire start_side = starts[first_side] ? first_side : ~first_side;

    for (genvar n = 0; n < F; ++n) begin : g_entries
        wire begins = (| mark) && free_onehot[n];
        wire [1:0] ends;
        assign ends[0] = goes[0] && (mine[0] == L2_FENCEW'(n));
        assign ends[1] = goes[1] && (mine[1] == L2_FENCEW'(n));
        wire [N-1:0] left;
        for (genvar l = 0; l < N; ++l) begin : g_lanes
            assign left[l] = passes[l] && (pass_id[l] == L2_FENCEW'(n));
        end

        always @(posedge clk) begin
            if (begins) begin
                used[n]          <= 1'b1;
                open[n]          <= (| (take & mark));
                lanes[n]         <= '1;
                ios[n]           <= io_busy;
                entries[n].dst   <= flit[mark[1]].hdr.ret;
                entries[n].tag   <= flit[mark[1]].hdr.tag;
                entries[n].smask <= '0;
            `ifdef SIMULATION
                entries[n].trace <= flit[mark[1]].trace;
            `endif
            end else begin
                lanes[n] <= lanes[n] & ~left;
                ios[n]   <= ios[n] & io_busy;
                if (| ends) begin
                    open[n] <= 1'b1;
                end
                // the answer of one that reads comes from its lane
                if ((| (ends & look)) || answer_taken[0][n] || answer_taken[1][n]) begin
                    used[n] <= 1'b0;
                end
            end
            if (reset) begin
                used[n] <= 1'b0;
            end
        end

        assign answer[n] = entries[n];
        wire away = (entries[n].dst.part != self.part);
        assign answer_valid[L2_XBAR][n] = used[n] && open[n] && passed[n] && ~away;
        assign answer_valid[L2_LINK][n] = used[n] && open[n] && passed[n] && away;
    end

    always @(posedge clk) begin
        for (integer i = 0; i < 2; ++i) begin
            if (mark[i]) begin
                waits[i] <= ~take[i];
                mine[i]  <= mark_id;
            end else if (goes[i]) begin
                waits[i] <= 1'b0;
            end
        end
        case (flush)
        IDLE: begin
            if (| starts) begin
                flush       <= DRAIN;
                flush_owner <= start_side;
            end
        end
        DRAIN: begin
            if (& drained) begin
                flush <= WALKING;
            end
        end
        WALKING: begin
            if ((& walked) && all_acked) begin
                flush <= FLUSHED;
            end
        end
        default: begin
            if (goes[flush_owner]) begin
                flush <= IDLE;
            end
        end
        endcase
        if (reset) begin
            waits <= '0;
            flush <= IDLE;
        end
    end

    assign flush_start = (flush == IDLE) && (| starts);
    assign flush_stop  = (flush == DRAIN) || (flush == WALKING);
    assign flush_walk  = (flush == WALKING);
    `UNUSED_VAR (self)

endmodule
