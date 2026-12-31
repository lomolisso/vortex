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

// The queues of one switch input: QUEUES linked lists in one store, without
// the data. The store has BANKS one-port banks, or one bank with a write port and
// READS read ports. A write goes to a bank that is not being read, so with the
// sender's credits limited to (BANKS-1) * BANK_ROWS there is always a row.
//
// Queue q belongs to read port q % READS: each port serves the outputs of one block
// of the switch, and pops at most one flit per cycle.
//
// A flit popped in cycle t has its row looked up in t+1. What the allocator
// needs, whether a whole packet waits and the tag of the first flit, is known
// a cycle ahead for a pop in every cycle: next to the pointers each queue keeps the
// tags of its first two flits, and each row the tag of the flit two behind it.
module VX_noc_damq #(
    parameter QUEUES    = 1,
    parameter DEPTH     = 8,            // credits of the sender
    parameter BANKS     = 1,
    parameter BANK_ROWS = 8,
    parameter READS     = 1,
    parameter TAGW      = 1,            // bit 0: last flit of its packet
    parameter QW        = `LOG2UP(QUEUES),
    parameter PTRW      = `LOG2UP(BANKS * BANK_ROWS)
) (
    input  wire                        clk,
    input  wire                        reset,

    input  wire                        in_valid,
    input  wire [QW-1:0]               in_queue,
    input  wire [TAGW-1:0]             in_tag,

    // next cycle: a whole packet waits, or the rest of one, unless `pop` takes
    // a last flit now, and if it does
    output wire [QUEUES-1:0]           ready_stay,
    output wire [QUEUES-1:0]           ready_less,
    output wire [QUEUES-1:0]           whole,   // this cycle: a whole packet waits
    output wire [QUEUES-1:0][TAGW-1:0] tag,     // of the first flit
    input  wire [QUEUES-1:0]           pop,     // one-hot per read port

    output wire                        write,
    output wire [PTRW-1:0]             write_ptr,
    output wire [READS-1:0]            read,    // the row is free from now on
    output wire [READS-1:0][PTRW-1:0]  read_ptr
);
    localparam CNTW = `CLOG2(DEPTH + 1);
    localparam ROWS = BANKS * BANK_ROWS;
    localparam ROWW = `LOG2UP(BANK_ROWS);

    `STATIC_ASSERT(`IS_POW2(BANK_ROWS), ("rows of a bank must be a power of two"))
    `STATIC_ASSERT(QUEUES % READS == 0, ("the read ports share the queues evenly"))
    `STATIC_ASSERT((READS == 1) || (BANKS == 1), ("several reads need a store of one bank"))
    `STATIC_ASSERT((BANKS == 1) ? (DEPTH <= BANK_ROWS) : (DEPTH <= (BANKS - 1) * BANK_ROWS), ("more credits than rows a write can always find"))

    reg [QUEUES-1:0][CNTW-1:0] flits_r;
    reg [QUEUES-1:0][CNTW-1:0] packets_r;
    reg [QUEUES-1:0][PTRW-1:0] head_r, tail_r, before_r;    // first, last, last but one
    reg [QUEUES-1:0][TAGW-1:0] tag0_r, tag1_r;
    reg [PTRW-1:0]             next_r [ROWS-1:0];
    reg [TAGW-1:0]             tag2_r [ROWS-1:0];

    reg [QUEUES-1:0]           popped_r;

    // the rows of the flits popped last cycle

    // Selects over many queues or outputs are written as reductions: synthesis
    // makes a tree of those and a chain of an OR in a loop.
    wire [READS-1:0][PTRW-1:0] ptr, ptr_next;
    wire [READS-1:0][TAGW-1:0] ptr_tag2;
    for (genvar r = 0; r < READS; ++r) begin : g_read
        localparam OWN = QUEUES / READS;
        wire [OWN-1:0] popped;
        for (genvar k = 0; k < OWN; ++k) begin : g_popped
            assign popped[k] = popped_r[k * READS + r];
        end
        for (genvar p = 0; p < PTRW; ++p) begin : g_ptr
            wire [OWN-1:0] bits;
            for (genvar k = 0; k < OWN; ++k) begin : g_queue
                assign bits[k] = popped[k] && head_r[k * READS + r][p];
            end
            assign ptr[r][p] = (| bits);
        end
        assign ptr_next[r] = next_r[ptr[r]];
        assign ptr_tag2[r] = tag2_r[ptr[r]];
        assign read[r]     = (| popped);
        `RUNTIME_ASSERT($onehot0(popped), ("%t: *** %m: more than one pop", $time))
    end
    assign read_ptr = ptr;

    // free rows, with one candidate per bank ready to use

    wire [BANKS-1:0]           cand_valid;
    wire [BANKS-1:0]           cand_use;
    wire [BANKS-1:0][PTRW-1:0] cand_ptr;

    for (genvar b = 0; b < BANKS; ++b) begin : g_bank
        reg [BANK_ROWS-1:0] free_r;
        reg                 valid_r;
        reg [ROWW-1:0]      row_r;

        // rows of this bank given back
        wire [READS-1:0]    back;
        wire [BANK_ROWS-1:0] back_rows;
        for (genvar r = 0; r < READS; ++r) begin : g_back
            assign back[r] = read[r] && ((32'(ptr[r]) / BANK_ROWS) == b);
        end
        for (genvar w = 0; w < BANK_ROWS; ++w) begin : g_back_row
            wire [READS-1:0] bits;
            for (genvar r = 0; r < READS; ++r) begin : g_from
                assign bits[r] = back[r] && (ROWW'(ptr[r]) == ROWW'(w));
            end
            assign back_rows[w] = (| bits);
        end

        wire [ROWW-1:0]     free_row;
        wire                free_any;
        VX_priority_encoder #(
            .N (BANK_ROWS)
        ) encoder (
            .data_in    (free_r),
            .index_out  (free_row),
            `UNUSED_PIN (onehot_out),
            .valid_out  (free_any)
        );

        // The sender hears of a row in the cycle it is read, so with short wires
        // its next flit needs that row before the encoder has seen it.
        logic [ROWW-1:0] back_row;      // the first of them
        always @(*) begin
            back_row = ROWW'(ptr[READS-1]);
            for (integer r = READS - 2; r >= 0; --r) begin
                if (back[r]) back_row = ROWW'(ptr[r]);
            end
        end
        wire want = ~valid_r || cand_use[b];
        wire load = want && free_any;
        wire skip = want && ~free_any && (| back);

        always @(posedge clk) begin
            if (reset) begin
                free_r  <= ~BANK_ROWS'(1);
                valid_r <= 1'b1;
                row_r   <= '0;
            end else begin
                for (integer w = 0; w < BANK_ROWS; ++w) begin
                    if (back_rows[w]) begin
                        free_r[w] <= ~(skip && (back_row == ROWW'(w)));
                    end else if (load && (free_row == ROWW'(w))) begin
                        free_r[w] <= 1'b0;
                    end
                end
                valid_r <= load || skip || (valid_r && ~cand_use[b]);
                if (want) begin
                    row_r <= free_any ? free_row : back_row;
                end
            end
        end

        assign cand_valid[b] = valid_r && ((BANKS == 1) || ~(| back));
        assign cand_ptr[b]   = PTRW'(b * BANK_ROWS) | PTRW'(row_r);
    end

    wire [BANKS-1:0] cand_pick = cand_valid & (~cand_valid + 1'b1);
    assign cand_use = cand_pick & {BANKS{in_valid}};

    logic [PTRW-1:0] row;
    always @(*) begin
        row = '0;
        for (integer b = 0; b < BANKS; ++b) begin
            row |= {PTRW{cand_pick[b]}} & cand_ptr[b];
        end
    end
    assign write     = in_valid;
    assign write_ptr = row;

    // lists

    for (genvar q = 0; q < QUEUES; ++q) begin : g_queue
        wire push = in_valid && (in_queue == QW'(q));
        wire push_tail = push && in_tag[0];
        wire pop_tail  = pop[q] && tag0_r[q][0];
        wire [TAGW-1:0] tag1 = popped_r[q] ? ptr_tag2[q % READS] : tag1_r[q];

        // `pop` ends the longest path, so it only chooses between results.
        wire none_left  = pop[q] ? (flits_r[q] == CNTW'(1)) : (flits_r[q] == '0);
        wire one_left   = pop[q] ? (flits_r[q] == CNTW'(2)) : (flits_r[q] == CNTW'(1));
        assign ready_stay[q] = push_tail || (packets_r[q] != '0);
        assign ready_less[q] = push_tail || (packets_r[q] != CNTW'(1));
        assign whole[q]      = (packets_r[q] != '0);

        always @(posedge clk) begin
            if (reset) begin
                flits_r[q]   <= '0;
                packets_r[q] <= '0;
            end else begin
                if (push != pop[q]) begin
                    flits_r[q] <= pop[q] ? (flits_r[q] - 1'b1) : (flits_r[q] + 1'b1);
                end
                if (push_tail != pop_tail) begin
                    packets_r[q] <= pop_tail ? (packets_r[q] - 1'b1) : (packets_r[q] + 1'b1);
                end
            end

            if (push && (flits_r[q] == '0)) begin
                head_r[q] <= row;
            end else if (popped_r[q]) begin
                head_r[q] <= ptr_next[q % READS];
            end
            if (push) begin
                tail_r[q]   <= row;
                before_r[q] <= tail_r[q];
            end

            tag0_r[q] <= (push && none_left) ? in_tag : (pop[q] ? tag1 : tag0_r[q]);
            if (push && one_left) begin
                tag1_r[q] <= in_tag;
            end else if (popped_r[q]) begin
                tag1_r[q] <= ptr_tag2[q % READS];
            end
        end

        `RUNTIME_ASSERT(~pop[q] || (flits_r[q] != '0), ("%t: *** %m: pop of empty queue %0d", $time, q))
    end

    wire [CNTW-1:0] in_flits = flits_r[in_queue];

    always @(posedge clk) begin
        if (reset) begin
            popped_r <= '0;
        end else begin
            popped_r <= pop;
        end
        if (in_valid && (in_flits != '0)) begin
            next_r[tail_r[in_queue]] <= row;
        end
        if (in_valid && (in_flits > CNTW'(1))) begin
            tag2_r[before_r[in_queue]] <= in_tag;
        end
    end

    assign tag = tag0_r;

    `RUNTIME_ASSERT(~in_valid || (| cand_valid), ("%t: *** %m: no free row", $time))

endmodule
