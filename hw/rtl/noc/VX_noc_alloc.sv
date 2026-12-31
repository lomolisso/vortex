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

// Who may send where: one block of a switch, NUM_IN inputs with a queue per
// output, NUM_OUT outputs with CREDITS places each behind their links. An output
// carries one packet at a time. A packet asks for its output once it is here
// whole, so the output never waits for the sender.
//
// Every output chooses an input, then every input takes one of the outputs that
// chose it. The first half is done a cycle ahead: what an output will find
// depends on its own grant alone, so it chooses for both outcomes and the
// grant, which comes late, selects. A flit waits no longer for that.
//
// Outputs leave out a busy input, one whose packet will go on next cycle, or they
// would choose it in vain and stand still (5-flit packets: 0.96 with this, 0.60
// without). Alone it would let an input that streams to one output be passed over
// by another for ever. So an output notes whom it passed over, also when it stood
// idle because all its inputs were busy, and holds itself for one of them: it
// takes that input next, waits if it must, and the others leave that input to it.
// Outputs take turns, one hold at a time in a block, so holding costs little
// however many inputs are owed. An output without a credit may take its turn as
// well: it reserves nobody before the credit is there, and one that gets a credit
// only now and then would else never be the one to ask.
//
// The wait. A packet at the head of its queue is passed over by each other input
// at most once before its output owes it. Then come the turns of the outputs that
// are owed as well, then the open packets of its own input: the input serves
// these first, then the output that holds, then the rest.
//
// No circle. A hold waits for an input, and an input never waits for an output:
// it serves any that offers. Outputs without a credit offer nothing, so an input
// whose packet is stuck is not busy, and an output that is stuck reserves nobody
// and passes its turn on.
//
// Packets of one flit leave no input busy, so nobody is passed over and the
// switch is built without holds.
//
// A link that takes several cycles per flit has one flit in front of it at most;
// `ahead_r` counts the cycles from a flit chosen now to the end of the one before.
module VX_noc_alloc #(
    parameter NUM_IN      = 1,
    parameter NUM_OUT     = 1,
    parameter CREDITS     = 2,
    parameter MAX_LEN     = 1,          // flits of a packet
    parameter LOSES       = 0,          // a packet that is ready may have to wait again (VX_noc_share)
    parameter LATE        = 3,          // cycles from a grant to the wires
    parameter FLIT_CYCLES = 1,          // of a link
    parameter CLK_DIV     = 1
) (
    input  wire                             clk,
    input  wire                             reset,

    // next cycle, see VX_noc_damq
    input  wire [NUM_IN-1:0][NUM_OUT-1:0]   ready_stay,
    input  wire [NUM_IN-1:0][NUM_OUT-1:0]   ready_less,
    input  wire [NUM_IN-1:0][NUM_OUT-1:0]   tail,       // of the first flit in each queue
    output wire [NUM_IN-1:0][NUM_OUT-1:0]   pop,

    input  wire [NUM_OUT-1:0]               out_credit, // the wire, one per link cycle
    output wire [NUM_OUT-1:0][`CLOG2(CREDITS + 1)-1:0] credits,

    // the grants of the last cycle
    output wire [NUM_OUT-1:0]               grant,
    output wire [NUM_OUT-1:0]               grant_tail,
    output wire [NUM_OUT-1:0][NUM_IN-1:0]   grant_from,

    // Nothing sent before this cycle is on the way or in a far buffer.
    output wire                             empty
);
    localparam CRW = `CLOG2(CREDITS + 1);
    localparam T   = FLIT_CYCLES;

    wire [NUM_IN-1:0][NUM_OUT-1:0] offers;      // outputs that chose this input and could send
    wire [NUM_IN-1:0][NUM_OUT-1:0] taken;
    wire [NUM_IN-1:0][NUM_OUT-1:0] going_on;    // to a packet that goes on next cycle
    wire [NUM_IN-1:0][NUM_OUT-1:0] opened;      // offers to go on with a packet
    wire [NUM_IN-1:0][NUM_OUT-1:0] kept;        // offers of outputs that hold for this input
    wire [NUM_IN-1:0][NUM_OUT-1:0] reserved;
    wire [NUM_IN-1:0]              busy;        // next cycle

    // the turns to hold
    wire [NUM_OUT-1:0] asks;        // outputs that owe an input something
    wire [NUM_OUT-1:0] in_turn;     // the output whose turn is not over
    wire [NUM_OUT-1:0] starts;
    wire               turn_free = ~(| in_turn);

    wire [NUM_OUT-1:0] all_credits;
    assign empty = (& all_credits);

    wire last;
    VX_link_phase #(
        .CLK_DIV (CLK_DIV)
    ) phase (
        .clk   (clk),
        .reset (reset),
        `UNUSED_PIN (first),
        .last  (last)
    );

    for (genvar i = 0; i < NUM_IN; ++i) begin : g_take
        if (MAX_LEN > 1) begin : g_classes
            // Three searches side by side: which class counts is known long
            // before they end.
            reg  [NUM_OUT-1:0]      behind_r;
            wire [2:0][NUM_OUT-1:0] class_reqs, class_pick, class_after;
            wire [2:0]              serve;
            assign class_reqs = {offers[i], kept[i], opened[i]};
            assign serve[0]   = (| opened[i]);
            assign serve[1]   = (| kept[i]) && ~(| opened[i]);
            assign serve[2]   = ~((| kept[i]) || (| opened[i]));
            for (genvar c = 0; c < 3; ++c) begin : g_class
                VX_noc_search #(
                    .N (NUM_OUT)
                ) search (
                    .requests (class_reqs[c]),
                    .behind   (behind_r),
                    .pick     (class_pick[c]),
                    .after    (class_after[c])
                );
            end
            assign taken[i] = ({NUM_OUT{serve[0]}} & class_pick[0])
                            | ({NUM_OUT{serve[1]}} & class_pick[1])
                            | ({NUM_OUT{serve[2]}} & class_pick[2]);
            always @(posedge clk) begin
                if (reset) begin
                    behind_r <= '1;
                end else if (| offers[i]) begin
                    behind_r <= ({NUM_OUT{serve[0]}} & class_after[0])
                              | ({NUM_OUT{serve[1]}} & class_after[1])
                              | ({NUM_OUT{serve[2]}} & class_after[2]);
                end
            end
        end else begin : g_single
            VX_noc_pick #(
                .N (NUM_OUT)
            ) picker (
                .clk      (clk),
                .reset    (reset),
                .requests (offers[i]),
                .used     (| offers[i]),
                .pick     (taken[i])
            );
            `UNUSED_VAR (opened[i])
            `UNUSED_VAR (kept[i])
        end
        assign busy[i] = (| going_on[i]) || (| reserved[i]);
    end
    assign pop = taken;

    if (MAX_LEN > 1) begin : g_turns
        VX_noc_pick #(
            .N (NUM_OUT)
        ) turns (
            .clk      (clk),
            .reset    (reset),
            .requests (asks & {NUM_OUT{turn_free}}),
            .used     (| starts),
            .pick     (starts)
        );
    end else begin : g_no_turns
        assign starts = '0;
        `UNUSED_VAR (asks)
        `UNUSED_VAR (turn_free)
    end

    for (genvar o = 0; o < NUM_OUT; ++o) begin : g_out
        reg              open_r;        // a packet is
        reg [NUM_IN-1:0] choice_r;      // stays on its input while a packet is open
        reg [NUM_IN-1:0] behind_r;
        reg [NUM_IN-1:0] from_r;
        reg              grant_r, tail_r;
        reg [CRW-1:0]    credits_r;
        reg              has_credit_r;
        wire [NUM_IN-1:0] held;         // the input this output takes next
        wire              link_open;    // a flit given now finds nobody waiting for the link
        wire              open_next;    // and in the next cycle, if none is given now
        wire              open_after;   // and if one is

        // of the flit at the head of the chosen queue
        wire [NUM_IN-1:0] tails, granted;
        for (genvar i = 0; i < NUM_IN; ++i) begin : g_tail
            assign tails[i] = choice_r[i] && tail[i][o];
        end
        wire picked_tail = (| tails);

        wire can_send = has_credit_r && link_open;
        for (genvar i = 0; i < NUM_IN; ++i) begin : g_offer
            assign offers[i][o]   = choice_r[i] && can_send;
            assign opened[i][o]   = choice_r[i] && can_send && open_r;
            assign kept[i][o]     = choice_r[i] && can_send && held[i];
            assign going_on[i][o] = choice_r[i] && has_credit_r
                                 && (link_open ? (~picked_tail && open_after) : (open_r && open_next));
            assign reserved[i][o] = held[i] && has_credit_r;
            assign granted[i]     = taken[i][o];
        end
        wire push = (| granted);

        if (T > 1) begin : g_slow_link
            localparam AW = `CLOG2(2 * T + CLK_DIV);
            reg  [AW-1:0] ahead_r;
            wire [AW-1:0] pad;          // from now + LATE to the next link edge
            if (CLK_DIV > 1) begin : g_edge
                localparam PW = `CLOG2(CLK_DIV);
                localparam [PW-1:0] PAD0 = PW'((CLK_DIV - (LATE % CLK_DIV)) % CLK_DIV);
                reg [PW-1:0] pad_r;
                always @(posedge clk) begin
                    if (reset || last) begin
                        pad_r <= PAD0;
                    end else begin
                        pad_r <= (pad_r == '0) ? PW'(CLK_DIV - 1) : (pad_r - 1'b1);
                    end
                end
                assign pad = AW'(pad_r);
            end else begin : g_no_edge
                assign pad = '0;
            end
            wire [AW-1:0] starts_in = (ahead_r != '0) ? ahead_r : pad;
            assign link_open  = (ahead_r <= AW'(T));
            assign open_next  = (ahead_r <= AW'(T + 1));
            assign open_after = (starts_in <= AW'(1));
            always @(posedge clk) begin
                if (reset) begin
                    ahead_r <= '0;
                end else if (push) begin
                    ahead_r <= starts_in + AW'(T - 1);
                end else if (ahead_r != '0) begin
                    ahead_r <= ahead_r - 1'b1;
                end
            end
        end else begin : g_fast_link
            assign link_open  = 1'b1;
            assign open_next  = 1'b1;
            assign open_after = 1'b1;
        end

        // The next choice, if no flit is granted now and if a last one is.
        wire [NUM_IN-1:0] wants_stay, wants_less;
        for (genvar i = 0; i < NUM_IN; ++i) begin : g_want
            assign wants_stay[i] = ready_stay[i][o];
            assign wants_less[i] = choice_r[i] ? ready_less[i][o] : ready_stay[i][o];
        end

        // The inputs above the chosen one.
        wire [NUM_IN-1:0] behind_less;
        for (genvar i = 0; i < NUM_IN; ++i) begin : g_behind
            if (i == 0) begin : g_first
                assign behind_less[i] = 1'b0;
            end else begin : g_rest
                assign behind_less[i] = (| choice_r[i-1:0]);
            end
        end

        wire [NUM_IN-1:0] choice_stay, choice_less;
        VX_noc_search #(
            .N (NUM_IN)
        ) search_stay (
            .requests   (wants_stay & ~busy),
            .behind     (behind_r),
            .pick       (choice_stay),
            `UNUSED_PIN (after)
        );
        VX_noc_search #(
            .N (NUM_IN)
        ) search_less (
            .requests   (wants_less & ~busy),
            .behind     (behind_less),
            .pick       (choice_less),
            `UNUSED_PIN (after)
        );

        // An input that lost what it was held for is let go.
        wire [NUM_IN-1:0] held_stay = LOSES ? (held & wants_stay) : held;
        wire [NUM_IN-1:0] held_less = LOSES ? (held & wants_less) : held;

        wire serves = ~open_r && (| (choice_r & held));

        if (MAX_LEN > 1) begin : g_hold
            reg [NUM_IN-1:0] ready_r;
            reg [NUM_IN-1:0] passed_r;  // passed over since they were served last
            reg [NUM_IN-1:0] held_r;
            reg              turn_r;

            wire holds = (| held);

            // The inputs from the round's place up to the chosen one.
            wire [NUM_IN-1:0] below = ~(behind_less | choice_r);
            wire [NUM_IN-1:0] over  = (| (choice_r & behind_r)) ? (behind_r & below) : (behind_r | below);
            wire [NUM_IN-1:0] kept_in = (LOSES == 0) ? '1 : push ? wants_less : wants_stay;
            wire              idle  = can_send && ~open_r && ~(| choice_r);

            wire [NUM_IN-1:0] owed = ready_r & passed_r;
            wire [NUM_IN-1:0] owed_first;
            VX_noc_search #(
                .N (NUM_IN)
            ) search_owed (
                .requests   (owed),
                .behind     (behind_r),
                .pick       (owed_first),
                `UNUSED_PIN (after)
            );
            assign asks[o]    = ~holds && (| owed);
            assign in_turn[o] = turn_r && has_credit_r && (holds || open_r);

            always @(posedge clk) begin
                if (reset) begin
                    passed_r <= '0;
                    held_r   <= '0;
                    turn_r   <= 1'b0;
                    ready_r  <= '0;
                end else begin
                    if (push && ~open_r) begin
                        passed_r <= (passed_r | (ready_r & over)) & ~choice_r;
                    end else if (idle) begin
                        passed_r <= passed_r | ready_r;
                    end
                    if (starts[o]) begin
                        // unless that input is served just now
                        held_r <= owed_first & ~((push && ~open_r) ? choice_r : '0) & kept_in;
                    end else if (push && serves) begin
                        held_r <= '0;
                    end else begin
                        held_r <= held_r & kept_in;
                    end
                    if (turn_free) begin
                        turn_r <= starts[o];
                    end
                    ready_r <= push ? wants_less : wants_stay;
                end
            end
            assign held = held_r;
        end else begin : g_no_hold
            assign held       = '0;
            assign asks[o]    = 1'b0;
            assign in_turn[o] = 1'b0;
            `UNUSED_VAR (starts[o])
        end

        wire           back         = last && out_credit[o];
        wire [CRW-1:0] credits_stay = credits_r + CRW'(back);
        wire [CRW-1:0] credits_less = credits_stay - 1'b1;

        always @(posedge clk) begin
            if (reset) begin
                open_r       <= 1'b0;
                choice_r     <= '0;
                behind_r     <= '1;
                grant_r      <= 1'b0;
                credits_r    <= CRW'(CREDITS);
                has_credit_r <= 1'b1;
            end else begin
                if (push) begin
                    open_r   <= ~picked_tail;
                    behind_r <= behind_less;
                    if (picked_tail) begin
                        choice_r <= ((| held_less) && ~serves) ? held_less : choice_less;
                    end
                end else if (~open_r) begin
                    choice_r <= (| held_stay) ? held_stay : choice_stay;
                end
                grant_r      <= push;
                credits_r    <= push ? credits_less : credits_stay;
                has_credit_r <= push ? (credits_less != '0) : (credits_stay != '0);
            end
            from_r <= choice_r;
            tail_r <= picked_tail;
        end

        assign credits[o] = credits_r;
        assign all_credits[o] = (credits_r == CRW'(CREDITS));

        assign grant[o]      = grant_r;
        assign grant_tail[o] = tail_r;
        assign grant_from[o] = from_r;
        `RUNTIME_ASSERT(reset || ~back || ~all_credits[o], ("%t: *** %m: a credit too many", $time))
    end

endmodule
