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

// The data banks, one per group of lanes and sector, each with one port. Every
// lane has a queue before each bank of its group. In each cycle a bank takes
// the result of an atomic, whose turn was fixed when it started, or else the
// first access of one of its lanes. A lane reads one operand per cycle. There
// is one atomic unit; it is given to a lane before it is known whether that
// lane gets the bank, so that the two choices do not wait for each other.
//
// Steps of an access that starts in cycle 0, with the latencies OL of the
// operands, DL of the banks and FL of a float atomic:
//
//   1             operand and its place
//   OL            sector of a fill
//   OL+1          the bank; receivers of a push
//   OL+DL         a read sector counts as there
//   OL+1+DL = X   it is written into its reply or victim line; atomic starts
//   X+1           what an atomic returns
//   X+FL          the bank takes its result
//
// An access to the row of an atomic that is not done waits, unless it is an
// atomic too: that one takes the value from the atomic unit.
module VX_l2_banks import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter N = L2_LANES,
    parameter B = L2_BANKS,
    parameter S = NOC_SECTORS
) (
    input  wire                             clk,
    input  wire                             reset,

    input  wire [N-1:0][S-1:0]              push,
    input  l2_access_t [N-1:0][S-1:0]       data_in,
    output wire [N-1:0][S-1:0]              done,

    output wire [N-1:0]                     oper_read,
    output wire [N-1:0][L2_OPERW-1:0]       oper_place,
    input  wire [N-1:0][NOC_SECTOR_SIZE-1:0] oper_bytes,
    input  wire [N-1:0][NOC_SECTOR_BITS-1:0] oper_data,

    // a sector of a fill, which leaves its place with that
    output wire [B-1:0]                     beat_read,
    output wire [B-1:0][L2_LANEW-1:0]       beat_lane,
    output wire [B-1:0][L2_BEATW-1:0]       beat_index,
    input  wire [B-1:0][NOC_SECTOR_BITS-1:0] beat_data,

    // what the banks have read
    output wire [B-1:0][NOC_SECTOR_BITS-1:0] rdata,
    output wire [B-1:0]                     line_write,
    output wire [B-1:0][L2_LANEW-1:0]       line_lane,
    output wire [B-1:0][L2_LINEW-1:0]       line_index,
    output l2_place_t [B-1:0]               slot_done,      // a cycle before slot_write
    output l2_place_t [B-1:0]               slot_write,

    // what an atomic returns
    output l2_place_t                       ret_done,       // likewise
    output wire [L2_SECTW-1:0]              ret_done_sector,
    output l2_place_t                       ret_write,
    output wire [L2_SECTW-1:0]              ret_sector,
    output wire [NOC_SECTOR_BITS-1:0]       ret_data,

    output l2_place_t [N-1:0]               recv_write,
    output noc_push_t [N-1:0]               recv_data,

    output wire [B-1:0]                     ram_reads,
    output wire [B-1:0]                     ram_writes
);
    localparam G     = L2_GROUPS;
    localparam P     = L2_PER_GROUP;
    localparam OL    = L2_OPER_LATENCY;
    localparam DL    = L2_DATA_LATENCY;
    localparam FL    = L2_FLOAT_LATENCY;
    localparam ACC   = OL + 1;
    localparam X     = ACC + DL;
    localparam LAST  = DL + FL;         // from an atomic's read of the bank to its write
    localparam WB    = X + FL;
    localparam GB    = `CLOG2(G);
    localparam PW    = `LOG2UP(P);
    localparam AGEW  = `CLOG2(LAST + 1);
    localparam WAYSW = L2_ROWW - `CLOG2(P);
    localparam CNTW  = `CLOG2(L2_BANK_QUEUE + 1);

    `STATIC_ASSERT(FL >= 1 && DL >= 1 && OL >= 1, ("invalid parameter"))

    function automatic logic is_float(input noc_ekind_e ekind);
        return (ekind == NOC_ELEM_FLOAT) || (ekind == NOC_ELEM_BFLOAT);
    endfunction

    typedef struct packed {
        logic                 valid;
        logic [L2_BANKW-1:0]  bank;
        logic [L2_ROWW-1:0]   row;
        logic [L2_LANEW-1:0]  lane;
        logic                 has_slot;
        logic                 out;
        logic [L2_SLOTW-1:0]  slot;
        logic                 sc_fail;
        logic                 is_float;
        logic [4:0]           aop;
        logic [1:0]           esize;
        noc_ekind_e           ekind;
        logic                 take;     // the value from the atomic that started `age` cycles before
        logic [AGEW-1:0]      age;
    } atomic_t;

    // An atomic under way that has the row of a queue's head.
    typedef struct packed {
        logic                 some;
        logic                 early;    // its value comes too late to be taken
        logic [AGEW-1:0]      age;
    } flight_t;

    typedef struct packed {
        logic                 read;     // the bank
        logic                 write;
        logic                 evict;
        logic                 refill;
        logic                 has_slot;
        logic                 out;
        logic [L2_SLOTW-1:0]  slot;
        logic [L2_LANEW-1:0]  lane;
        logic [L2_ROWW-1:0]   row;
        logic [L2_LINEW-1:0]  line;
        logic [L2_BEATW-1:0]  beat;
    } step_t;

    typedef struct packed {
        logic                 valid;
        logic                 recv;     // the operand names the receivers of a push
        logic                 out;
        logic [L2_SLOTW-1:0]  slot;
    } oper_t;

    ///////////////////////////////////////////////////////////////////////////
    // Queues. What an atomic under way means for a head is worked out a cycle
    // ahead, for the head that stays and for the one behind it. The rows of two
    // lanes never meet in a bank, so only a queue's own atomics count.

    atomic_t        at_n;
    atomic_t [WB:1] at_r;
    atomic_t [WB:0] at;     // so many cycles after its start
    assign at = {at_r, at_n};

    l2_access_t [N-1:0][S-1:0] heads;
    flight_t [N-1:0][S-1:0]    flights;
    wire  [N-1:0][S-1:0]       some, evicts, operand, atomic;
    reg   [N-1:0][S-1:0]       evicted;     // the victim of the first access was read
    wire  [N-1:0][S-1:0]       start;

    for (genvar l = 0; l < N; ++l) begin : g_queues
        for (genvar s = 0; s < S; ++s) begin : g_sectors
            wire [CNTW-1:0] size;
            l2_access_t [1:0] first;
            VX_l2_queue #(
                .DATAW ($bits(l2_access_t)),
                .DEPTH (L2_BANK_QUEUE),
                .HEADS (2)
            ) queue (
                .clk     (clk),
                .reset   (reset),
                .push    (push[l][s]),
                .pop     (done[l][s]),
                .data_in (data_in[l][s]),
                .heads   (first),
                .size    (size)
            );
            assign heads[l][s]   = first[0];
            assign some[l][s]    = (size != '0);
            assign evicts[l][s]  = heads[l][s].evict && ~evicted[l][s];
            assign operand[l][s] = ~evicts[l][s] && heads[l][s].has_operand;
            assign atomic[l][s]  = ~evicts[l][s] && (heads[l][s].kind == L2_ATOMIC);
            assign done[l][s]    = start[l][s] && ~(evicts[l][s] && heads[l][s].op);

            always @(posedge clk) begin
                if (reset || done[l][s]) begin
                    evicted[l][s] <= 1'b0;
                end else if (start[l][s]) begin
                    evicted[l][s] <= 1'b1;
                end
            end
            `RUNTIME_ASSERT(~(some[l][s] && atomic[l][s]) || operand[l][s], ("an atomic has no operand"))

            wire [1:0][WAYSW-1:0] rows;
            assign rows[0] = WAYSW'((size != '0) ? first[0].row : data_in[l][s].row);
            assign rows[1] = WAYSW'((size > CNTW'(1)) ? first[1].row : data_in[l][s].row);
            flight_t [1:0] flight_n;
            always @(*) begin
                for (integer c = 0; c < 2; ++c) begin
                    flight_n[c] = '0;
                    for (integer k = LAST-1; k >= 2; --k) begin
                        if (at[k-1].valid && (at[k-1].lane == L2_LANEW'(l)) && (at[k-1].bank[L2_SECTW-1:0] == L2_SECTW'(s))
                         && (at[k-1].row[WAYSW-1:0] == rows[c])) begin
                            flight_n[c] = {1'b1, at[k-1].is_float && (k <= FL), AGEW'(k)};
                        end
                    end
                end
                if (atomic[l][s] && (first[0].row[WAYSW-1:0] == rows[1])) begin
                    flight_n[1] = {1'b1, is_float(first[0].ekind), AGEW'(1)};
                end
            end
            flight_t flight_r;
            always @(posedge clk) begin
                flight_r <= flight_n[done[l][s]];
            end
            assign flights[l][s] = flight_r;
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // What may start: no atomic that is under way has its row, or passes its
    // value on in time, and the bank is free now and when an atomic is done.

    reg [B-1:0]         results;    // the result of an atomic that started LAST cycles ago has its turn
    reg [B-1:0]         used;       // by what started a cycle ago
    wire [N-1:0][S-1:0] may;

    wire [B-1:0] free_now, free_then;
    for (genvar b = 0; b < B; ++b) begin : g_free
        always @(posedge clk) begin
            results[b] <= ~reset && at[LAST-1].valid && (at[LAST-1].bank == L2_BANKW'(b));
        end
        if (L2_DATA_INTERVAL == 1) begin : g_one
            assign free_now[b]  = ~results[b];
            assign free_then[b] = 1'b1;
            `UNUSED_VAR (used[b])
        end else begin : g_two
            assign free_now[b]  = ~results[b] && ~used[b]
                               && ~(at[LAST-1].valid && (at[LAST-1].bank == L2_BANKW'(b)));
            assign free_then[b] = ~(at[1].valid && (at[1].bank == L2_BANKW'(b)));
        end
    end

    for (genvar l = 0; l < N; ++l) begin : g_may
        for (genvar s = 0; s < S; ++s) begin : g_sectors
            localparam BANK = (l % G) * S + s;
            assign may[l][s] = some[l][s]
                            && (atomic[l][s] ? ((flights[l][s].some ? ~flights[l][s].early : free_now[BANK]) && free_then[BANK])
                                             : (~flights[l][s].some && free_now[BANK]));
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Turns. The first lane of every group comes first, then the second ones;
    // which lane is the first one moves on in every cycle.

    reg [L2_LANEW-1:0] turn;
    always @(posedge clk) begin
        if (reset) begin
            turn <= '0;
        end else begin
            turn <= (turn == L2_LANEW'(N-1)) ? '0 : (turn + L2_LANEW'(1));
        end
    end

    // the k-th lane in the order of this cycle
    function automatic logic [L2_LANEW-1:0] lane_at(input integer k, input logic [L2_LANEW-1:0] first);
        return L2_LANEW'((k + 32'(first)) % G + G * ((k / G + 32'(first) / G) % P));
    endfunction

    logic                 atomic_some;
    logic [L2_LANEW-1:0]  atomic_lane;
    always @(*) begin
        atomic_some = 1'b0;
        atomic_lane = '0;
        for (integer k = N-1; k >= 0; --k) begin
            if (| (may[lane_at(k, turn)] & atomic[lane_at(k, turn)])) begin
                atomic_some = 1'b1;
                atomic_lane = lane_at(k, turn);
            end
        end
    end

    reg  [N-1:0][L2_SECTW-1:0]        bank_turn;
    wire [G-1:0][P-1:0][S-1:0]        rank_start;   // by the place in this cycle's order
    wire [G-1:0][P-1:0]               rank_reads;
    wire [G-1:0][P-1:0][L2_SECTW-1:0] rank_sector;
    wire [G-1:0][P-1:0][PW-1:0]       rank_sub;

    for (genvar g = 0; g < G; ++g) begin : g_groups
        wire [P:0][S-1:0] taken;
        assign taken[0] = '0;
        for (genvar j = 0; j < P; ++j) begin : g_ranks
            wire [PW-1:0]       sub  = (P == 1) ? '0 : (PW'(j) + PW'(turn >> GB));
            wire [L2_LANEW-1:0] lane = L2_LANEW'((32'(sub) << GB) + g);
            wire [S-1:0] open  = may[lane] & ~taken[j];
            wire [S-1:0] wants = open & operand[lane] & ~(atomic[lane] & {S{atomic_lane != lane}});
            wire [S-1:0] one;
            VX_l2_pick #(
                .N (S)
            ) operand_pick (
                .requests (wants),
                .first    (bank_turn[lane]),
                .valid    (rank_reads[g][j]),
                .onehot   (one),
                .index    (rank_sector[g][j])
            );
            assign rank_sub[g][j]   = sub;
            assign rank_start[g][j] = (open & ~operand[lane]) | one;
            assign taken[j+1]       = taken[j] | rank_start[g][j];
        end
        `UNUSED_VAR (taken[P])
    end

    ///////////////////////////////////////////////////////////////////////////
    // Step 0

    oper_t [N-1:0]               oper_n;
    wire [N-1:0][L2_OPERW-1:0]   place_n;
    step_t [B-1:0]               step_n;

    for (genvar l = 0; l < N; ++l) begin : g_start
        localparam GRP = l % G;
        localparam SUB = l / G;
        wire [PW-1:0] rank = (P == 1) ? '0 : (PW'(SUB) - PW'(turn >> GB));
        wire          reads = rank_reads[GRP][rank];
        wire [L2_SECTW-1:0] sector = rank_sector[GRP][rank];
        assign start[l] = rank_start[GRP][rank];

        l2_access_t access;
        assign access          = heads[l][sector];
        assign oper_n[l].valid = reads;
        assign oper_n[l].recv  = (access.kind == L2_READ);
        assign oper_n[l].out   = access.out;
        assign oper_n[l].slot  = access.slot;
        assign place_n[l]      = access.operand;
        `UNUSED_VAR (access)

        always @(posedge clk) begin
            if (reset) begin
                bank_turn[l] <= '0;
            end else if (reads) begin
                bank_turn[l] <= sector + L2_SECTW'(1);
            end
        end
    end

    for (genvar b = 0; b < B; ++b) begin : g_step
        localparam GRP = b / S;
        localparam SEC = b % S;
        logic                go;
        logic [L2_LANEW-1:0] lane;
        l2_access_t          access;
        always @(*) begin
            go   = 1'b0;
            lane = '0;
            for (integer j = 0; j < P; ++j) begin
                go |= rank_start[GRP][j][SEC];
                if (rank_start[GRP][j][SEC]) begin
                    lane |= L2_LANEW'((32'(rank_sub[GRP][j]) << GB) + GRP);
                end
            end
            access = heads[lane][SEC];
        end
        wire evict  = evicts[lane][SEC];
        wire is_at  = atomic[lane][SEC];
        wire reads  = evict || (access.kind == L2_READ) || (is_at && ~flights[lane][SEC].some);
        assign step_n[b].read     = go && reads;
        assign step_n[b].write    = go && ~evict && ((access.kind == L2_WRITE) || (access.kind == L2_REFILL));
        assign step_n[b].evict    = go && evict;
        assign step_n[b].refill   = go && ~evict && (access.kind == L2_REFILL);
        assign step_n[b].has_slot = go && ~evict && (access.kind == L2_READ);
        assign step_n[b].out      = access.out;
        assign step_n[b].slot     = access.slot;
        assign step_n[b].lane     = lane;
        assign step_n[b].row      = access.row | (L2_ROWW'(32'(lane) >> GB) << WAYSW);
        assign step_n[b].line     = access.line;
        assign step_n[b].beat     = access.beat;
        `UNUSED_VAR (access)

        always @(posedge clk) begin
            used[b] <= ~reset && (results[b] || step_n[b].read || step_n[b].write);
        end
    end

    // The one atomic of this cycle: its lane was chosen, its sector is the one
    // whose operand that lane reads.
    wire [L2_LANEW-1:0] at_group = atomic_lane & L2_LANEW'(G - 1);
    wire [PW-1:0]       at_rank  = (P == 1) ? '0 : (PW'(atomic_lane >> GB) - PW'(turn >> GB));
    wire [L2_SECTW-1:0] at_sector = rank_sector[at_group][at_rank];
    // the lane first, which is known sooner
    l2_access_t [S-1:0] at_heads;
    flight_t    [S-1:0] at_flights;
    assign at_heads   = heads[atomic_lane];
    assign at_flights = flights[atomic_lane];
    l2_access_t at_access;
    flight_t    at_flight;
    assign at_access = at_heads[at_sector];
    assign at_flight = at_flights[at_sector];
    `UNUSED_VAR (at_access)
    `UNUSED_VAR (at_flight.early)
    wire [S-1:0] at_atomics = atomic[atomic_lane];
    always @(*) begin
        at_n.valid    = atomic_some && rank_reads[at_group][at_rank] && at_atomics[at_sector];
        at_n.bank     = L2_BANKW'(32'(at_group) * S + 32'(at_sector));
        at_n.row      = at_access.row | (L2_ROWW'(32'(atomic_lane) >> GB) << WAYSW);
        at_n.lane     = atomic_lane;
        at_n.has_slot = at_access.has_slot;
        at_n.out      = at_access.out;
        at_n.slot     = at_access.slot;
        at_n.sc_fail  = at_access.sc_fail;
        at_n.is_float = is_float(at_access.ekind);
        at_n.aop      = at_access.aop;
        at_n.esize    = at_access.esize;
        at_n.ekind    = at_access.ekind;
        at_n.take     = at_flight.some;
        at_n.age      = at_flight.age;
    end

    ///////////////////////////////////////////////////////////////////////////
    // Steps 1 to X

    step_t [B-1:0][X:1]          step;
    oper_t [N-1:0][ACC:1]        oper;
    reg [N-1:0][L2_OPERW-1:0]    place_r;

    always @(posedge clk) begin
        for (integer k = 1; k <= WB; ++k) begin
            at_r[k] <= at[k-1];
            if (reset) begin
                at_r[k].valid <= 1'b0;
            end
        end
        for (integer b = 0; b < B; ++b) begin
            for (integer k = 1; k <= X; ++k) begin
                step[b][k] <= (k == 1) ? step_n[b] : step[b][`MAX(k-1, 1)];
                if (reset) begin
                    step[b][k].read     <= 1'b0;
                    step[b][k].write    <= 1'b0;
                    step[b][k].evict    <= 1'b0;
                    step[b][k].refill   <= 1'b0;
                    step[b][k].has_slot <= 1'b0;
                end
            end
        end
        for (integer l = 0; l < N; ++l) begin
            for (integer k = 1; k <= ACC; ++k) begin
                oper[l][k] <= (k == 1) ? oper_n[l] : oper[l][`MAX(k-1, 1)];
                if (reset) begin
                    oper[l][k].valid <= 1'b0;
                end
            end
        end
        place_r <= place_n;
    end

    for (genvar l = 0; l < N; ++l) begin : g_operands
        assign oper_read[l]        = oper[l][1].valid;
        assign recv_write[l].valid = oper[l][ACC].valid && oper[l][ACC].recv;
        assign recv_write[l].out   = oper[l][ACC].out;
        assign recv_write[l].slot  = oper[l][ACC].slot;
        assign recv_data[l]        = oper_data[l][$bits(noc_push_t)-1:0];
    end
    assign oper_place = place_r;

    ///////////////////////////////////////////////////////////////////////////
    // The banks

    wire [NOC_SECTOR_BITS-1:0]            result;
    wire [B-1:0][L2_ROWW-1:0]             ram_waddr, ram_raddr;
    wire [B-1:0][NOC_SECTOR_BITS-1:0]     ram_wdata;
    wire [B-1:0][NOC_SECTOR_SIZE-1:0]     ram_wmask;
    wire [B-1:0]                          rd_ready, wr_ready;

    for (genvar b = 0; b < B; ++b) begin : g_banks
        step_t acc;
        assign acc = step[b][ACC];
        `UNUSED_VAR (acc)

        assign beat_read[b]  = step[b][OL].refill;
        assign beat_lane[b]  = step[b][OL].lane;
        assign beat_index[b] = step[b][OL].beat;
        reg [NOC_SECTOR_BITS-1:0] beat_r;
        always @(posedge clk) begin
            beat_r <= beat_data[b];
        end

        wire finish = at[WB].valid && (at[WB].bank == L2_BANKW'(b));
        assign ram_reads[b]  = acc.read;
        assign ram_raddr[b]  = acc.row;
        assign ram_writes[b] = acc.write || finish;
        assign ram_waddr[b]  = finish ? at[WB].row : acc.row;
        assign ram_wdata[b]  = finish ? result : acc.refill ? beat_r : oper_data[acc.lane];
        assign ram_wmask[b]  = (finish || acc.refill) ? '1 : oper_bytes[acc.lane];
        `RUNTIME_ASSERT(~(finish && (acc.read || acc.write)), ("bank %0d: two accesses in one cycle", b))
        `RUNTIME_ASSERT(~acc.read || rd_ready[b], ("bank %0d: read inside the interval", b))
        `RUNTIME_ASSERT(~ram_writes[b] || wr_ready[b], ("bank %0d: write inside the interval", b))

        assign line_write[b]       = step[b][X].evict;
        assign line_lane[b]        = step[b][X].lane;
        assign line_index[b]       = step[b][X].line;
        assign slot_done[b].valid  = step[b][X-1].has_slot;
        assign slot_done[b].out    = step[b][X-1].out;
        assign slot_done[b].slot   = step[b][X-1].slot;
        assign slot_write[b].valid = step[b][X].has_slot;
        assign slot_write[b].out   = step[b][X].out;
        assign slot_write[b].slot  = step[b][X].slot;
    end

    VX_ram #(
        .DATAW    (NOC_SECTOR_BITS),
        .SIZE     (L2_ROWS),
        .MASKW    (NOC_SECTOR_SIZE),
        .PORTS    ("1RW"),
        .BANKS    (B),
        .LATENCY  (L2_DATA_LATENCY),
        .INTERVAL (L2_DATA_INTERVAL),
        .STORE    ("SRAM")
    ) data (
        .clk      (clk),
        .reset    (reset),
        .read     (ram_reads),
        .raddr    (ram_raddr),
        .rd_ready (rd_ready),
        .rdata    (rdata),
        .write    (ram_writes),
        .wmask    (ram_wmask),
        .waddr    (ram_waddr),
        .wdata    (ram_wdata),
        .wr_ready (wr_ready)
    );

    ///////////////////////////////////////////////////////////////////////////
    // The atomic unit

    reg [DL:1][NOC_SECTOR_SIZE-1:0] bytes_r;
    reg [DL:1][NOC_SECTOR_BITS-1:0] rhs_r;
    always @(posedge clk) begin
        bytes_r[1] <= oper_bytes[at[ACC].lane];
        rhs_r[1]   <= oper_data[at[ACC].lane];
        for (integer k = 2; k <= DL; ++k) begin
            bytes_r[k] <= bytes_r[k-1];
            rhs_r[k]   <= rhs_r[k-1];
        end
    end

    // The old value comes from a bank or from an atomic that started before.
    // Old value, operation and result share a cycle, so every 8 bytes have
    // their own copy of the select; the attributes keep the copies apart in
    // synthesis (some tools look at the register, others at the process).
    localparam E = NOC_SECTOR_SIZE / 8;
    wire [E-1:0][B-1:0]    from_bank;
    wire [E-1:0][LAST-1:1] from_unit;
    for (genvar e = 0; e < E; ++e) begin : g_selects
        `PRESERVE_NET reg [B-1:0]    bank_r;
        `PRESERVE_NET reg [LAST-1:1] unit_r;
        (* keep *) always @(posedge clk) begin
            for (integer b = 0; b < B; ++b) begin
                bank_r[b] <= ~at[X-1].take && (at[X-1].bank == L2_BANKW'(b));
            end
            for (integer k = 1; k < LAST; ++k) begin
                unit_r[k] <= at[X-1].take && (at[X-1].age == AGEW'(k));
            end
        end
        assign from_bank[e] = bank_r;
        assign from_unit[e] = unit_r;
    end

    VX_l2_atomic #(
        .BANKS (B),
        .KEEP  (LAST - 1)
    ) atomic_unit (
        .clk       (clk),
        .reset     (reset),
        .valid     (at[X].valid),
        .aop       (at[X].aop),
        .esize     (at[X].esize),
        .ekind     (at[X].ekind),
        .sc_fail   (at[X].sc_fail),
        .from_bank (from_bank),
        .from_unit (from_unit),
        .old_in    (rdata),
        .bytes     (bytes_r[DL]),
        .rhs       (rhs_r[DL]),
        .ret_data  (ret_data),
        .result    (result)
    );

    l2_place_t           ret_r;
    reg [L2_SECTW-1:0]   ret_sector_r;
    always @(posedge clk) begin
        ret_r        <= ret_done;
        ret_sector_r <= ret_done_sector;
        if (reset) begin
            ret_r.valid <= 1'b0;
        end
    end
    assign ret_done.valid  = at[X].valid && at[X].has_slot;
    assign ret_done.out    = at[X].out;
    assign ret_done.slot   = at[X].slot;
    assign ret_done_sector = at[X].bank[L2_SECTW-1:0];
    assign ret_write       = ret_r;
    assign ret_sector      = ret_sector_r;

endmodule
