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

// The replies of a slice through one of its outputs. Every lane keeps a place
// here at hand, so that a request that is answered never finds the table full
// behind the decision stage. A place is armed with the header of its reply and
// is complete when all its sectors have come. One reply goes per cycle, in turn
// with the answers to I/O and fences, with pushes that carry no data and,
// towards the crossbars, with replies that other partitions send to the SMs of
// this one.
module VX_l2_reply import VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter OUT = L2_XBAR,
    parameter N   = L2_LANES,
    parameter B   = L2_BANKS,
    parameter S   = NOC_SECTORS
) (
    input  wire                         clk,
    input  wire                         reset,

    output wire [N-1:0]                 place_valid,
    output wire [N-1:0][L2_SLOTW-1:0]   place_index,
    input  wire [N-1:0]                 place_take,
    input  l2_place_t [N-1:0]           drop,
    input  l2_arm_t [N-1:0]             arm,
    input  l2_place_t [N-1:0]           recv_write,
    input  noc_push_t [N-1:0]           recv_data,

    // sectors; bank b has those of sector b % S
    input  l2_place_t [B-1:0]           done,
    input  l2_place_t [B-1:0]           write,
    input  wire [B-1:0][NOC_SECTOR_BITS-1:0] wdata,
    input  l2_place_t                   ret_done,
    input  wire [L2_SECTW-1:0]          ret_done_sector,
    input  l2_place_t                   ret_write,
    input  wire [L2_SECTW-1:0]          ret_sector,
    input  wire [NOC_SECTOR_BITS-1:0]   ret_data,

    input  wire [L2_IOS-1:0]            io_valid,
    input  l2_answer_t [L2_IOS-1:0]     io_answer,
    input  wire [L2_IOS-1:0][NOC_LINE_BITS-1:0] io_data,
    output wire [L2_IOS-1:0]            io_taken,

    input  wire [L2_FENCES-1:0]         fence_valid,
    input  l2_answer_t [L2_FENCES-1:0]  fence_answer,
    output wire [L2_FENCES-1:0]         fence_taken,

    input  wire [L2_BLANKS-1:0]         blank_valid,
    input  l2_blank_t [L2_BLANKS-1:0]   blank,
    output wire [L2_BLANKS-1:0]         blank_taken,

    input  wire                         lrsp_valid,
    input  noc_rsp_flit_t               lrsp,
    output wire                         lrsp_ready,

    output wire                         rsp_valid,
    output noc_rsp_flit_t               rsp,
    input  wire                         rsp_ready
);
    localparam M     = L2_SLOTS;
    localparam ALL   = L2_SLOTS + L2_IOS + L2_FENCES + L2_BLANKS;
    localparam ALLW  = `LOG2UP(ALL);

    typedef struct packed {
    `ifdef SIMULATION
        logic [NOC_TRACE_WIDTH-1:0] trace;
    `endif
        noc_rsp_hdr_t hdr;
    } head_t;

    ///////////////////////////////////////////////////////////////////////////
    // Places

    reg    [M-1:0]        used, armed;
    reg    [M-1:0][S-1:0] left;
    head_t [M-1:0]        heads;
    reg    [M-1:0][S-1:0][NOC_SECTOR_BITS-1:0] data;

    wire [M-1:0] sent, dropped, given;

    for (genvar m = 0; m < M; ++m) begin : g_slots
        wire [N-1:0] arms, drops, recvs;
        for (genvar l = 0; l < N; ++l) begin : g_lanes
            assign arms[l]  = arm[l].place.valid && (arm[l].place.out == 1'(OUT)) && (arm[l].place.slot == L2_SLOTW'(m));
            assign drops[l] = drop[l].valid && (drop[l].out == 1'(OUT)) && (drop[l].slot == L2_SLOTW'(m));
            assign recvs[l] = recv_write[l].valid && (recv_write[l].out == 1'(OUT)) && (recv_write[l].slot == L2_SLOTW'(m));
        end
        assign dropped[m] = (| drops);

        head_t        head_n;
        noc_push_t    recv;
        logic [S-1:0] left_n;
        always @(*) begin
            head_n = '0;
            left_n = '0;
            recv   = '0;
            for (integer l = 0; l < N; ++l) begin
                if (arms[l]) begin
                    head_n.hdr.op     = noc_rsp_op_e'(head_n.hdr.op | arm[l].op);
                    head_n.hdr.dst   |= arm[l].dst;
                    head_n.hdr.tag   |= arm[l].tag;
                    head_n.hdr.smask |= arm[l].smask;
                    left_n           |= arm[l].left;
                `ifdef SIMULATION
                    head_n.trace     |= arm[l].trace;
                `endif
                end
                if (recvs[l]) begin
                    recv |= recv_data[l];
                end
            end
        end

        always @(posedge clk) begin
            if (reset) begin
                used[m] <= 1'b0;
            end else begin
                used[m] <= (used[m] || given[m]) && ~sent[m] && ~dropped[m];
            end
            if (| arms) begin
                armed[m] <= 1'b1;
                heads[m] <= head_n;
            end else if (given[m]) begin
                armed[m] <= 1'b0;
            end
            // a push learns its receivers after it was armed
            if (| recvs) begin
                heads[m].hdr.dst   <= recv.group;
                heads[m].hdr.rmask <= recv.rmask;
                heads[m].hdr.ux    <= recv.ux;
            end
        end

        for (genvar s = 0; s < S; ++s) begin : g_sectors
            wire [L2_GROUPS:0] dones, writes;
            for (genvar g = 0; g < L2_GROUPS; ++g) begin : g_groups
                assign dones[g]  = done[g*S+s].valid && (done[g*S+s].out == 1'(OUT)) && (done[g*S+s].slot == L2_SLOTW'(m));
                assign writes[g] = write[g*S+s].valid && (write[g*S+s].out == 1'(OUT)) && (write[g*S+s].slot == L2_SLOTW'(m));
            end
            assign dones[L2_GROUPS]  = ret_done.valid && (ret_done.out == 1'(OUT)) && (ret_done.slot == L2_SLOTW'(m))
                                    && (ret_done_sector == L2_SECTW'(s));
            assign writes[L2_GROUPS] = ret_write.valid && (ret_write.out == 1'(OUT)) && (ret_write.slot == L2_SLOTW'(m))
                                    && (ret_sector == L2_SECTW'(s));

            logic [NOC_SECTOR_BITS-1:0] sector;
            always @(*) begin
                sector = ret_data & {NOC_SECTOR_BITS{writes[L2_GROUPS]}};
                for (integer g = 0; g < L2_GROUPS; ++g) begin
                    sector |= wdata[g*S+s] & {NOC_SECTOR_BITS{writes[g]}};
                end
            end
            always @(posedge clk) begin
                if (| arms) begin
                    left[m][s] <= left_n[s];
                end else if (| dones) begin
                    left[m][s] <= 1'b0;
                end
                if (| writes) begin
                    data[m][s] <= sector;
                end
            end
            `RUNTIME_ASSERT(~(| dones) || (used[m] && armed[m] && left[m][s]), ("a sector nobody waits for"))
        end
        `RUNTIME_ASSERT($onehot0(arms) && (~(| arms) || (used[m] && ~armed[m])), ("two replies in one place"))
    end

    ///////////////////////////////////////////////////////////////////////////
    // A place at hand for every lane: two are handed out per cycle.

    reg [N-1:0]               held;
    reg [N-1:0][L2_SLOTW-1:0] held_index;
    reg [L2_LANEW-1:0]        hand_turn;

    wire [M-1:0] free = ~used;
    wire [M-1:0] first1, second1;
    wire [1:0]   free_valid;
    wire [1:0][L2_SLOTW-1:0] free_index;

    VX_priority_encoder #(
        .N (M)
    ) free_first (
        .data_in    (free),
        .onehot_out (first1),
        .index_out  (free_index[0]),
        .valid_out  (free_valid[0])
    );
    VX_priority_encoder #(
        .N (M)
    ) free_second (
        .data_in    (free & ~first1),
        .onehot_out (second1),
        .index_out  (free_index[1]),
        .valid_out  (free_valid[1])
    );

    wire [N-1:0] needs = ~held | place_take;
    wire [N-1:0] one1, two1;
    wire         one, two;
    VX_l2_pick #(
        .N (N)
    ) hand_first (
        .requests (needs),
        .first    (hand_turn),
        .valid    (one),
        .onehot   (one1),
        `UNUSED_PIN (index)
    );
    VX_l2_pick #(
        .N (N)
    ) hand_second (
        .requests (needs & ~one1),
        .first    (hand_turn),
        .valid    (two),
        .onehot   (two1),
        `UNUSED_PIN (index)
    );
    assign given = (first1 & {M{one && free_valid[0]}}) | (second1 & {M{two && free_valid[1]}});

    always @(posedge clk) begin
        for (integer l = 0; l < N; ++l) begin
            if (one1[l] && one && free_valid[0]) begin
                held[l]       <= 1'b1;
                held_index[l] <= free_index[0];
            end else if (two1[l] && two && free_valid[1]) begin
                held[l]       <= 1'b1;
                held_index[l] <= free_index[1];
            end else if (place_take[l]) begin
                held[l]       <= 1'b0;
            end
        end
        hand_turn <= (hand_turn == L2_LANEW'(N-1)) ? '0 : (hand_turn + L2_LANEW'(1));
        if (reset) begin
            held      <= '0;
            hand_turn <= '0;
        end
    end
    assign place_valid = held;
    assign place_index = held_index;
    `RUNTIME_ASSERT((place_take & ~held) == '0, ("a lane takes a place it does not have"))

    ///////////////////////////////////////////////////////////////////////////
    // The next reply, and the output register behind it

    reg            pick_valid;
    reg [ALLW-1:0] pick;
    reg [ALLW-1:0] reply_turn;
    reg            valid_r, lrsp_turn;
    noc_rsp_flit_t rsp_r, rsp_n;

    wire lrsp_first = (OUT == L2_XBAR) && (lrsp_turn || ~pick_valid);
    wire room       = ~valid_r || rsp_ready;
    assign lrsp_ready = room && lrsp_first;
    wire lrsp_go    = lrsp_valid && lrsp_ready;
    wire pick_go    = room && pick_valid && ~lrsp_go;

    wire [ALL-1:0] picked = ALL'(pick_go) << pick;
    assign sent        = picked[M-1:0];
    assign io_taken    = picked[M +: L2_IOS];
    assign fence_taken = picked[M + L2_IOS +: L2_FENCES];
    assign blank_taken = picked[M + L2_IOS + L2_FENCES +: L2_BLANKS];

    wire [M-1:0]   complete;
    for (genvar m = 0; m < M; ++m) begin : g_complete
        assign complete[m] = used[m] && armed[m] && (left[m] == '0);
    end
    wire [ALL-1:0]  asks = {blank_valid, fence_valid, io_valid, complete} & ~picked;
    wire            next_valid;
    wire [ALLW-1:0] next;
    VX_l2_pick #(
        .N (ALL)
    ) reply_pick (
        .requests (asks),
        .first    (reply_turn),
        .valid    (next_valid),
        .index    (next),
        `UNUSED_PIN (onehot)
    );

    // the answer to an I/O access or a fence
    localparam OTHERW = `LOG2UP(L2_IOS + L2_FENCES);
    wire [OTHERW-1:0] other = OTHERW'(pick - ALLW'(M));
    l2_answer_t [L2_FENCES+L2_IOS-1:0] answers;
    l2_answer_t answer;
    assign answers = {fence_answer, io_answer};
    assign answer  = answers[other];

    l2_blank_t pushed;
    assign pushed = blank[L2_BLANKW'(pick - ALLW'(M + L2_IOS + L2_FENCES))];

    always @(*) begin
        rsp_n = '0;
        if (32'(pick) < M) begin
            rsp_n.hdr  = heads[pick[L2_SLOTW-1:0]].hdr;
            rsp_n.data = data[pick[L2_SLOTW-1:0]];
        `ifdef SIMULATION
            rsp_n.trace = heads[pick[L2_SLOTW-1:0]].trace;
        `endif
        end else if (32'(pick) >= M + L2_IOS + L2_FENCES) begin
            rsp_n.hdr.op    = NOC_PUSH;
            rsp_n.hdr.dst   = pushed.push.group;
            rsp_n.hdr.rmask = pushed.push.rmask;
            rsp_n.hdr.ux    = pushed.push.ux;
            rsp_n.hdr.tag   = pushed.tag;
            rsp_n.hdr.smask = pushed.smask;
        `ifdef SIMULATION
            rsp_n.trace     = pushed.trace;
        `endif
        end else begin
            rsp_n.hdr.op    = (answer.smask != '0) ? NOC_DATA : NOC_ACK;
            rsp_n.hdr.dst   = answer.dst;
            rsp_n.hdr.tag   = answer.tag;
            rsp_n.hdr.smask = answer.smask;
            if (32'(other) < L2_IOS) begin
                rsp_n.data = io_data[other[L2_IOW-1:0]];
            end
        `ifdef SIMULATION
            rsp_n.trace = answer.trace;
        `endif
        end
        if (lrsp_go) begin
            rsp_n = lrsp;
        end
    end

    always @(posedge clk) begin
        if (~pick_valid || pick_go) begin
            pick_valid <= next_valid;
            pick       <= next;
            if (next_valid) begin
                reply_turn <= (next == ALLW'(ALL-1)) ? '0 : (next + ALLW'(1));
            end
        end
        if (room) begin
            valid_r <= lrsp_go || pick_go;
            rsp_r   <= rsp_n;
        end
        if (lrsp_go) begin
            lrsp_turn <= 1'b0;
        end else if (pick_go) begin
            lrsp_turn <= (OUT == L2_XBAR);
        end
        if (reset) begin
            pick_valid <= 1'b0;
            reply_turn <= '0;
            valid_r    <= 1'b0;
            lrsp_turn  <= 1'b0;
        end
    end

    assign rsp_valid = valid_r;
    assign rsp       = rsp_r;

endmodule
