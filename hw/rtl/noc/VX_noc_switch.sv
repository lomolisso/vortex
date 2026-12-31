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

// A switch of the network between the SMs and the L2 slices, from the wires of the
// links in front of it to the wires of the links behind it. Each input is one store
// with a queue per output; the credits of the link in front are its places. There is
// no buffer at the outputs: a flit leaves its store only when its link is free and
// the buffer at the link's far end has a place for it.
//
//   cycle  a             the last beat of a flit arrives and is written
//          t > a         an output is given to it
//          t+1           its store is read, its place credited
//          t+1+READ      it passes the crosspoint
//          t+2+READ      it is on the wires, or in front of a busy slow link
//
// Outputs can be split into blocks: output o belongs to block o % BLOCKS. The blocks
// share the stores, and each has its own read port and decides alone, so an input can
// send a flit in every block at once.
//
// Several destinations may share the far buffer behind an output (SHARERS > 1, the
// slices of an MP). An input then has SUBS queues per output, each for one
// destination. None of these takes more than its share, and the inputs that wait
// for one go in rounds (VX_noc_share). The far end says with each credit whose
// place came back.
//
// The switch does not know what a destination is: `arr_data` shows the flit that
// arrives, and `arr_out` says which output it needs, in the same cycle.
//
// With PLACES above 0 a packet may need a place in a store beyond the destination, for
// its answer. Each output counts PLACES of them, shared by GROUPS groups of neighbouring
// inputs, and a head that needs one waits in front of its queue until its group may take
// it (VX_noc_places). `arr_need` says with a head which kind it needs: bit 0 for an
// answer, bit 1 for a push. The switch that has that store shows each flit that leaves it
// in `left_data`, one per input and cycle, when its place is free.
//
// With COPIES above 1, `arr_out` has a bit per output, and a flit may need several: at
// most one in each of COPIES groups, output o being in group (o / SPAN) % COPIES. It
// takes one place in the
// store, credited when the last copy has been read. Each copy leaves when its own
// output is free, so one that waits holds back nothing but the place.
module VX_noc_switch #(
    parameter `STRING INSTANCE_ID = "",
    parameter DATAW       = 1,
    parameter NUM_IN      = 1,
    parameter NUM_OUT     = 1,
    parameter BLOCKS      = 1,
    parameter COPIES      = 1,          // outputs a flit can go to
    parameter SPAN        = NUM_OUT / COPIES,
    parameter DEPTH       = 8,          // flits per input
    parameter SRAM        = 0,          // stores in one-port macros of 64 rows
    parameter MAX_LEN     = 1,          // flits per packet
    parameter IN_SER      = 1,
    parameter IN_DIV      = 1,
    parameter IN_MUL      = 1,
    parameter OUT_SER     = 1,
    parameter OUT_DIV     = 1,
    parameter OUT_MUL     = 1,
    parameter OUT_CREDITS = 2,
    parameter SUBS        = 1,
    parameter SHARERS     = 1,
    parameter PLACES      = 0,
    parameter GROUPS      = 1,
    parameter GROUPW      = `LOG2UP(GROUPS),
    parameter SUBW        = `LOG2UP(SUBS),
    parameter SHAREW      = `LOG2UP(SHARERS),
    parameter OUTW        = (COPIES > 1) ? NUM_OUT : `LOG2UP(NUM_OUT),
    parameter IN_BEATW    = `CDIV(DATAW, IN_SER) * IN_MUL,
    parameter OUT_BEATW   = `CDIV(DATAW, OUT_SER) * OUT_MUL
) (
    input  wire                               clk,
    input  wire                               reset,

    input  wire [NUM_IN-1:0]                  in_valid,
    input  wire [NUM_IN-1:0]                  in_tail,
    input  wire [NUM_IN-1:0][IN_BEATW-1:0]    in_data,
    output wire [NUM_IN-1:0]                  in_credit,
    output wire [NUM_IN-1:0][OUTW-1:0]        in_credit_out,    // whose flit left; with one block and no copies

    output wire [NUM_IN-1:0]                  arr_valid,
    output wire [NUM_IN-1:0][DATAW-1:0]       arr_data,
    input  wire [NUM_IN-1:0][OUTW-1:0]        arr_out,
    input  wire [NUM_IN-1:0][SUBW-1:0]        arr_sub,
    input  wire [NUM_IN-1:0][1:0]             arr_need,
    // Constant: the destination of each queue, among those behind its output.
    input  wire [NUM_IN-1:0][NUM_OUT-1:0][SUBS-1:0][SHAREW-1:0] sub_sharer,

    output wire [NUM_OUT-1:0]                 out_valid,
    output wire [NUM_OUT-1:0]                 out_head,
    output wire [NUM_OUT-1:0]                 out_tail,
    output wire [NUM_OUT-1:0][OUT_BEATW-1:0]  out_data,
    input  wire [NUM_OUT-1:0]                 out_credit,
    input  wire [NUM_OUT-1:0][SHAREW-1:0]     out_credit_from,

    // A place beyond an output is free again.
    input  wire [NUM_OUT-1:0]                 place_back,
    input  wire [NUM_OUT-1:0][GROUPW-1:0]     place_group,
    input  wire [NUM_OUT-1:0]                 place_push,

    // A flit whose last copy has left the store; with one block.
    output wire [NUM_IN-1:0]                  left_valid,
    output wire [NUM_IN-1:0][DATAW-1:0]       left_data,

    // Nothing it sent is on the way or in a far buffer, or has a place beyond. What it
    // still holds, the links in front of it wait for.
    output wire                               empty
);
    localparam IN_BEATS  = IN_SER / IN_MUL;
    localparam OUT_BEATS = OUT_SER / OUT_MUL;
    localparam PER_BLOCK = NUM_OUT / BLOCKS;
    // One bank more than the depth needs, see VX_noc_damq.
    localparam BANK_ROWS = SRAM ? 64 : (1 << `CLOG2(DEPTH));
    localparam BANKS     = SRAM ? (`CDIV(DEPTH, BANK_ROWS) + 1) : 1;
    localparam ROWS      = BANKS * BANK_ROWS;
    localparam PTRW      = `LOG2UP(ROWS);
    localparam ROWW      = `LOG2UP(BANK_ROWS);
    localparam BANKW     = `LOG2UP(BANKS);
    localparam READ      = SRAM ? 2 : 1;        // latency of the store
    localparam LATE      = READ + 2;
    localparam TAGW      = (PLACES > 0) ? 3 : 1;

    `STATIC_ASSERT(PER_BLOCK * BLOCKS == NUM_OUT, ("the blocks share the outputs evenly"))
    `STATIC_ASSERT((BLOCKS == 1) || (SRAM == 0), ("a store in macros has one read port"))
    `STATIC_ASSERT((SUBS == 1) || (SHARERS > 1), ("queues per destination serve to share"))
    `STATIC_ASSERT((COPIES == 1) || (SHARERS == 1), ("no shares for flits with several destinations"))
    `STATIC_ASSERT((PLACES == 0) || (SHARERS == 1), ("an output counts places or shares its credits"))
    `STATIC_ASSERT(NUM_IN % GROUPS == 0, ("the groups share the inputs evenly"))
    `STATIC_ASSERT(MAX_LEN <= DEPTH, ("a switch input must hold a whole packet"))

    wire [NUM_IN-1:0][NUM_OUT-1:0]           ready_stay, ready_less, tails, pop;
    wire [BLOCKS-1:0][NUM_IN-1:0][DATAW-1:0] stored;
    wire [NUM_IN-1:0][NUM_OUT-1:0][SUBS-1:0] pops;
    wire [NUM_IN-1:0][NUM_OUT-1:0][SUBS-1:0] whole;     // a whole packet, this cycle
    wire [NUM_OUT-1:0][SHARERS-1:0][NUM_IN-1:0] may;
    wire [NUM_OUT-1:0][GROUPS-1:0]           fits_answer, fits_push;
    wire [NUM_OUT-1:0][NUM_IN-1:0]           takes, takes_push;
    wire [NUM_OUT-1:0]                       places_home;

    for (genvar i = 0; i < NUM_IN; ++i) begin : g_in
        wire first, last;
        VX_link_phase #(
            .CLK_DIV (IN_DIV)
        ) phase (
            .clk   (clk),
            .reset (reset),
            .first (first),
            .last  (last)
        );

        // The beats of a flit follow each other without a gap.
        wire [IN_BEATS*IN_BEATW-1:0] flit;
        wire arrive;
        if (IN_BEATS > 1) begin : g_collect
            localparam BW = `LOG2UP(IN_BEATS);
            reg [BW-1:0] beat_r;
            reg [IN_BEATS-2:0][IN_BEATW-1:0] early_r;
            always @(posedge clk) begin
                if (reset) begin
                    beat_r <= '0;
                end else if (in_valid[i] && last) begin
                    beat_r <= arrive ? '0 : (beat_r + 1'b1);
                end
            end
            for (genvar b = 0; b < IN_BEATS - 1; ++b) begin : g_beat
                always @(posedge clk) begin
                    if (in_valid[i] && last && (beat_r == BW'(b))) begin
                        early_r[b] <= in_data[i];
                    end
                end
            end
            assign flit   = {in_data[i], early_r};
            assign arrive = in_valid[i] && last && (beat_r == BW'(IN_BEATS - 1));
        end else begin : g_whole
            assign flit   = in_data[i];
            assign arrive = in_valid[i] && last;
        end
        `UNUSED_VAR (flit)
        assign arr_data[i]  = flit[DATAW-1:0];
        assign arr_valid[i] = arrive;

        // queue s * NUM_OUT + o is number s for output o
        wire [SUBS-1:0][NUM_OUT-1:0] q_stay, q_less, q_known, q_pop, q_whole;
        wire [SUBS-1:0][NUM_OUT-1:0][TAGW-1:0] q_tag, q_tag_stay, q_tag_less;
        wire [TAGW-1:0]              in_tag;
        if (PLACES > 0) begin : g_need
            assign in_tag = {arr_need[i], in_tail[i]};
        end else begin : g_no_need
            assign in_tag = in_tail[i];
            `UNUSED_VAR (arr_need[i])
        end

        wire                        write;
        wire [PTRW-1:0]             write_ptr;
        wire [BLOCKS-1:0]           read;
        wire [BLOCKS-1:0][PTRW-1:0] read_ptr;
        wire [BLOCKS-1:0]           freed;

        localparam QW = (COPIES > 1) ? NUM_OUT : `LOG2UP(SUBS * NUM_OUT);
        wire [QW-1:0] arr_queue;
        if (COPIES > 1) begin : g_queues
            assign arr_queue = arr_out[i];
        end else begin : g_queue_number
            assign arr_queue = QW'(32'(arr_sub[i]) * NUM_OUT + 32'(arr_out[i]));
        end

        VX_noc_damq #(
            .QUEUES    (SUBS * NUM_OUT),
            .DEPTH     (DEPTH),
            .BANKS     (BANKS),
            .BANK_ROWS (BANK_ROWS),
            .READS     (BLOCKS),
            .COPIES    (COPIES),
            .SPAN      ((COPIES > 1) ? SPAN : (SUBS * NUM_OUT)),
            .TAGW      (TAGW)
        ) queues (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (arrive),
            .in_queue   (arr_queue),
            .in_tag     (in_tag),
            .ready_stay (q_stay),
            .ready_less (q_less),
            .whole      (q_whole),
            .tag        (q_tag),
            .tag_stay   (q_tag_stay),
            .tag_less   (q_tag_less),
            .less_known (q_known),
            .pop        (q_pop),
            .write      (write),
            .write_ptr  (write_ptr),
            .read       (read),
            .read_ptr   (read_ptr),
            .freed      (freed)
        );
        if (COPIES == 1) begin : g_known
            `RUNTIME_ASSERT(~arrive || (32'(arr_out[i]) < NUM_OUT), ("%t: *** %s: input %0d: no output %0d", $time, INSTANCE_ID, i, arr_out[i]))
        end

        for (genvar o = 0; o < NUM_OUT; ++o) begin : g_queue
            wire [SUBS-1:0] s_stay, s_less, s_tail;
            for (genvar s = 0; s < SUBS; ++s) begin : g_sub
                assign s_stay[s]   = q_stay[s][o];
                assign s_less[s]   = q_less[s][o];
                assign s_tail[s]   = q_tag[s][o][0];
                assign q_pop[s][o] = pops[i][o][s];
                assign whole[i][o][s]  = q_whole[s][o];
                `UNUSED_VAR ({q_tag_stay[s][o], q_tag_less[s][o], q_known[s][o]})
            end
            if (PLACES > 0) begin : g_placed
                localparam G = i / (NUM_IN / GROUPS);
                wire [1:0] need      = q_tag[0][o][TAGW-1 -: 2];
                wire [1:0] need_stay = q_tag_stay[0][o][TAGW-1 -: 2];
                wire [1:0] need_less = q_known[0][o] ? q_tag_less[0][o][TAGW-1 -: 2] : 2'b10;
                assign ready_stay[i][o] = s_stay[0] && (~need_stay[0] || fits_answer[o][G]) && (~need_stay[1] || fits_push[o][G]);
                assign ready_less[i][o] = s_less[0] && (~need_less[0] || fits_answer[o][G]) && (~need_less[1] || fits_push[o][G]);
                assign tails[i][o]      = s_tail[0];
                assign pops[i][o]       = pop[i][o];
                assign takes[o][i]      = pop[i][o] && (| need);
                assign takes_push[o][i] = pop[i][o] && need[1];
            end else if (SHARERS > 1) begin : g_shared
                wire [SUBS-1:0] s_may;
                for (genvar s = 0; s < SUBS; ++s) begin : g_may
                    assign s_may[s] = may[o][sub_sharer[i][o][s]][i];
                end
                VX_noc_subs #(
                    .SUBS (SUBS)
                ) subs (
                    .clk        (clk),
                    .reset      (reset),
                    .ready_stay (s_stay),
                    .ready_less (s_less),
                    .tails      (s_tail),
                    .may        (s_may),
                    .any_stay   (ready_stay[i][o]),
                    .any_less   (ready_less[i][o]),
                    .tail       (tails[i][o]),
                    .pop        (pop[i][o]),
                    .pops       (pops[i][o])
                );
            end else begin : g_own
                assign ready_stay[i][o] = s_stay[0];
                assign ready_less[i][o] = s_less[0];
                assign tails[i][o]      = s_tail[0];
                assign pops[i][o]       = pop[i][o];
            end
        end

        // The read data is there READ cycles after the read.
        if (BLOCKS == 1) begin : g_leaves
            reg [READ-1:0] leaves_r;
            always @(posedge clk) begin
                if (reset) begin
                    leaves_r <= '0;
                end else begin
                    leaves_r <= READ'({leaves_r, freed[0]});
                end
            end
            assign left_valid[i] = leaves_r[READ-1];
            assign left_data[i]  = stored[0][i];
        end else begin : g_no_leaves
            assign left_valid[i] = 1'b0;
            assign left_data[i]  = '0;
        end

        // credits

        reg  [NUM_OUT-1:0] pop_r;
        wire [OUTW-1:0]    left;    // the output of the flit read in this cycle
        always @(posedge clk) begin
            pop_r <= pop[i];
        end
        if ((BLOCKS == 1) && (COPIES == 1)) begin : g_left
            VX_onehot_encoder #(
                .N (NUM_OUT)
            ) encoder (
                .data_in    (pop_r),
                .data_out   (left),
                `UNUSED_PIN (valid_out)
            );
        end else begin : g_no_left
            assign left = '0;
            `UNUSED_VAR (pop_r)
        end

        if ((IN_DIV > 1) || (BLOCKS > 1)) begin : g_owed
            // One per link cycle, and the wire changes only at a link edge.
            localparam OWEW = `CLOG2(DEPTH + 1);
            reg [OWEW-1:0] owed_r;
            reg            wire_r;
            logic [OWEW-1:0] owed;
            always @(*) begin
                owed = owed_r;
                for (integer b = 0; b < BLOCKS; ++b) begin
                    owed = owed + OWEW'(freed[b]);
                end
            end
            wire send = first && ((owed_r != '0) || (| freed));
            always @(posedge clk) begin
                if (reset) begin
                    owed_r <= '0;
                    wire_r <= 1'b0;
                end else begin
                    owed_r <= owed - OWEW'(send);
                    if (first) begin
                        wire_r <= send;
                    end
                end
            end
            assign in_credit[i] = first ? send : wire_r;

            if ((BLOCKS == 1) && (COPIES == 1)) begin : g_owed_out
                localparam FW = `LOG2UP(DEPTH);
                reg  [FW-1:0]   put_r, get_r;
                reg  [OUTW-1:0] out_r;
                wire [OUTW-1:0] oldest;
                wire waits = (owed_r != '0);
                VX_ram #(
                    .DATAW   (OUTW),
                    .SIZE    (1 << FW),
                    .PORTS   ("1R1W"),
                    .BANKS   (1),
                    .LATENCY (0),
                    .STORE   ("FLOPS")
                ) owed_outs (
                    .clk        (clk),
                    .reset      (reset),
                    .read       (waits),
                    .raddr      (get_r),
                    `UNUSED_PIN (rd_ready),
                    .rdata      (oldest),
                    .write      (read[0]),
                    .wmask      ('1),
                    .waddr      (put_r),
                    .wdata      (left),
                    `UNUSED_PIN (wr_ready)
                );
                wire [OUTW-1:0] next = waits ? oldest : left;
                always @(posedge clk) begin
                    if (reset) begin
                        put_r <= '0;
                        get_r <= '0;
                    end else begin
                        put_r <= put_r + FW'(read[0]);
                        get_r <= get_r + FW'(send);
                    end
                    if (first) begin
                        out_r <= next;
                    end
                end
                assign in_credit_out[i] = first ? next : out_r;
            end else begin : g_no_owed_out
                assign in_credit_out[i] = left;
            end
        end else begin : g_credit
            `UNUSED_VAR (first)
            assign in_credit[i]     = freed[0];
            assign in_credit_out[i] = left;
        end

        // store

        if (BLOCKS > 1) begin : g_many_reads
            wire [ROWS-1:0] row_write, row_read;
            wire [ROWS-1:0][DATAW-1:0] rows;
            for (genvar w = 0; w < ROWS; ++w) begin : g_row
                wire [BLOCKS-1:0] here;
                for (genvar b = 0; b < BLOCKS; ++b) begin : g_block
                    assign here[b] = read[b] && (read_ptr[b] == PTRW'(w));
                end
                assign row_read[w]  = (| here);
                assign row_write[w] = write && (write_ptr == PTRW'(w));
            end
            VX_ram #(
                .DATAW   (DATAW),
                .SIZE    (1),
                .PORTS   ("1R1W"),
                .BANKS   (ROWS),
                .LATENCY (0),
                .STORE   ("FLOPS")
            ) store (
                .clk        (clk),
                .reset      (reset),
                .read       (row_read),
                .raddr      ('0),
                `UNUSED_PIN (rd_ready),
                .rdata      (rows),
                .write      (row_write),
                .wmask      ('1),
                .waddr      ('0),
                .wdata      ({ROWS{arr_data[i]}}),
                `UNUSED_PIN (wr_ready)
            );
            for (genvar b = 0; b < BLOCKS; ++b) begin : g_read
                wire [DATAW-1:0] row;
                reg  [DATAW-1:0] row_r;
                VX_onehot_mux #(
                    .DATAW (DATAW),
                    .N     (ROWS)
                ) row_mux (
                    .data_in  (rows),
                    .sel_in   (ROWS'(1) << read_ptr[b]),
                    .data_out (row)
                );
                always @(posedge clk) begin
                    if (read[b]) begin
                        row_r <= row;
                    end
                end
                assign stored[b][i] = row_r;
            end
        end else begin : g_one_read
            wire [BANKS-1:0] bank_read, bank_write;
            wire [BANKS-1:0][DATAW-1:0] bank_data;
            for (genvar b = 0; b < BANKS; ++b) begin : g_bank
                assign bank_read[b]  = read[0] && ((32'(read_ptr[0]) / BANK_ROWS) == b);
                assign bank_write[b] = write && ((32'(write_ptr) / BANK_ROWS) == b);
            end
            VX_ram #(
                .DATAW   (DATAW),
                .SIZE    (BANK_ROWS),
                .PORTS   ((BANKS > 1) ? "1RW" : "1R1W"),
                .BANKS   (BANKS),
                .LATENCY (READ),
                .STORE   (SRAM ? "SRAM" : "FLOPS")
            ) store (
                .clk        (clk),
                .reset      (reset),
                .read       (bank_read),
                .raddr      ({BANKS{ROWW'(read_ptr[0])}}),
                `UNUSED_PIN (rd_ready),
                .rdata      (bank_data),
                .write      (bank_write),
                .wmask      ('1),
                .waddr      ({BANKS{ROWW'(write_ptr)}}),
                .wdata      ({BANKS{arr_data[i]}}),
                `UNUSED_PIN (wr_ready)
            );
            if (BANKS > 1) begin : g_banks
                wire [BANKW-1:0] bank;
                VX_shift_register #(
                    .DATAW (BANKW),
                    .DEPTH (READ)
                ) which (
                    .clk      (clk),
                    .reset    (reset),
                    .enable   (1'b1),
                    .data_in  (BANKW'(32'(read_ptr[0]) / BANK_ROWS)),
                    .data_out (bank)
                );
                VX_onehot_mux #(
                    .DATAW (DATAW),
                    .N     (BANKS)
                ) bank_mux (
                    .data_in  (bank_data),
                    .sel_in   (BANKS'(1) << bank),
                    .data_out (stored[0][i])
                );
            end else begin : g_bank_only
                assign stored[0][i] = bank_data[0];
            end
        end
    end

    // decisions, the crosspoint and the far side

    wire last_out;
    VX_link_phase #(
        .CLK_DIV (OUT_DIV)
    ) phase_out (
        .clk   (clk),
        .reset (reset),
        `UNUSED_PIN (first),
        .last  (last_out)
    );
    if (SHARERS == 1) begin : g_nobody_shares
        `UNUSED_VAR ({last_out, arr_sub, sub_sharer, out_credit_from, whole, may})
        assign may = '1;
    end

    if (PLACES > 0) begin : g_places
        for (genvar o = 0; o < NUM_OUT; ++o) begin : g_out
            VX_noc_places #(
                .NUM_IN (NUM_IN),
                .GROUPS (GROUPS),
                .PLACES (PLACES)
            ) places (
                .clk         (clk),
                .reset       (reset),
                .take        (takes[o]),
                .take_push   (takes_push[o]),
                .back        (place_back[o]),
                .back_group  (place_group[o]),
                .back_push   (place_push[o]),
                .fits_answer (fits_answer[o]),
                .fits_push   (fits_push[o]),
                .none        (places_home[o])
            );
        end
    end else begin : g_no_places
        `UNUSED_VAR ({place_back, place_group, place_push, fits_answer, fits_push, takes, takes_push})
        assign fits_answer = '1;
        assign fits_push   = '1;
        assign takes       = '0;
        assign takes_push  = '0;
        assign places_home = '1;
    end

    wire [BLOCKS-1:0] block_empty;
    assign empty = (& block_empty) && (& places_home);

    for (genvar b = 0; b < BLOCKS; ++b) begin : g_block
        wire [NUM_IN-1:0][PER_BLOCK-1:0] b_ready_stay, b_ready_less, b_tails, b_pop;
        wire [PER_BLOCK-1:0]             b_credit;
        wire [PER_BLOCK-1:0][`CLOG2(OUT_CREDITS + 1)-1:0] b_credits;
        wire [PER_BLOCK-1:0]             grant, grant_tail;
        wire [PER_BLOCK-1:0][NUM_IN-1:0] grant_from;

        for (genvar l = 0; l < PER_BLOCK; ++l) begin : g_own
            localparam O = l * BLOCKS + b;
            for (genvar i = 0; i < NUM_IN; ++i) begin : g_in
                assign b_ready_stay[i][l] = ready_stay[i][O];
                assign b_ready_less[i][l] = ready_less[i][O];
                assign b_tails[i][l]      = tails[i][O];
                assign pop[i][O]          = b_pop[i][l];
            end
            assign b_credit[l] = out_credit[O];

            if (SHARERS > 1) begin : g_share
                wire [SHARERS-1:0][NUM_IN-1:0] wait_for, take;
                for (genvar d = 0; d < SHARERS; ++d) begin : g_take
                    for (genvar i = 0; i < NUM_IN; ++i) begin : g_in
                        wire [SUBS-1:0] own;
                        for (genvar s = 0; s < SUBS; ++s) begin : g_sub
                            assign own[s] = (sub_sharer[i][O][s] == SHAREW'(d));
                        end
                        assign take[d][i]     = (| (pops[i][O] & own));
                        assign wait_for[d][i] = (| (whole[i][O] & own));
                    end
                end
                VX_noc_share #(
                    .SHARERS (SHARERS),
                    .NUM_IN  (NUM_IN),
                    .CREDITS (OUT_CREDITS),
                    .MAX_LEN (MAX_LEN)
                ) share (
                    .clk       (clk),
                    .reset     (reset),
                    .credits   (b_credits[l]),
                    .waits     (wait_for),
                    .take      (take),
                    .back      (last_out && out_credit[O]),
                    .back_from (out_credit_from[O]),
                    .may       (may[O])
                );
            end else begin : g_no_share
                `UNUSED_VAR (b_credits[l])
            end
        end

        VX_noc_alloc #(
            .NUM_IN      (NUM_IN),
            .NUM_OUT     (PER_BLOCK),
            .CREDITS     (OUT_CREDITS),
            .MAX_LEN     (MAX_LEN),
            .LOSES       ((SHARERS > 1) || (PLACES > 0)),
            .LATE        (LATE),
            .FLIT_CYCLES (OUT_BEATS * OUT_DIV),
            .CLK_DIV     (OUT_DIV)
        ) alloc (
            .clk        (clk),
            .reset      (reset),
            .ready_stay (b_ready_stay),
            .ready_less (b_ready_less),
            .tail       (b_tails),
            .pop        (b_pop),
            .out_credit (b_credit),
            .credits    (b_credits),
            .grant      (grant),
            .grant_tail (grant_tail),
            .grant_from (grant_from),
            .empty      (block_empty[b])
        );

        for (genvar l = 0; l < PER_BLOCK; ++l) begin : g_out
            localparam O = l * BLOCKS + b;
            wire              valid, tail;
            wire [NUM_IN-1:0] from;
            wire [DATAW-1:0]  crossed;
            VX_shift_register #(
                .DATAW  (2 + NUM_IN),
                .RESETW (1),
                .DEPTH  (READ)
            ) beside (
                .clk      (clk),
                .reset    (reset),
                .enable   (1'b1),
                .data_in  ({grant[l], grant_tail[l], grant_from[l]}),
                .data_out ({valid, tail, from})
            );
            VX_onehot_mux #(
                .DATAW (DATAW),
                .N     (NUM_IN)
            ) cross_mux (
                .data_in  (stored[b]),
                .sel_in   (from),
                .data_out (crossed)
            );
            VX_noc_drive #(
                .DATAW   (DATAW),
                .SER     (OUT_SER),
                .CLK_DIV (OUT_DIV),
                .CLK_MUL (OUT_MUL)
            ) drive (
                .clk        (clk),
                .reset      (reset),
                .in_valid   (valid),
                .in_tail    (tail),
                .in_data    (crossed),
                .link_valid (out_valid[O]),
                .link_head  (out_head[O]),
                .link_tail  (out_tail[O]),
                .link_data  (out_data[O])
            );
        end
    end
    `UNUSED_PARAM (INSTANCE_ID)

endmodule
