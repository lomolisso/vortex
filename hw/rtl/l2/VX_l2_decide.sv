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

// Decision stage of one lane: tags, sector states, replacement and miss
// entries. One operation enters per cycle and never stops:
//
//   T1..Tn  tag read (n = TAG_LATENCY)
//   D1      tag compares, entries and state of the set
//   D2      hit or wait, victim, next state. The order of the requests to a
//           line is fixed here.
//
// D2 hands the new state of its set to D1, so operations to one set follow
// each other without a gap. The tag of a new line reaches its memory later:
// until then the pipe corrects the compares of the operations behind it.
//
// Whoever admits an operation has set a place aside for all it may need: an
// entry, a way that no miss holds, and whatever the outputs of D2 fill.
module VX_l2_decide import VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter SETS         = 128,
    parameter WAYS         = 8,
    parameter ENTRIES      = 64,
    parameter WAITING      = 128,   // requests that may wait in this lane
    parameter TAG_LATENCY  = 2,
    parameter TAG_INTERVAL = 1,
    parameter CANDIDATES   = 4,
    parameter SETW         = `LOG2UP(SETS),
    parameter WAYW         = `LOG2UP(WAYS),
    parameter ENTW         = `LOG2UP(ENTRIES),
    parameter HOMEW        = $bits(noc_home_t)
) (
    input  wire                      clk,
    input  wire                      reset,

    output wire                      ready,      // out of reset, all sets are empty
    output wire                      look_ready, // a look or walk may enter

    input  wire                      in_valid,
    input  l2_kind_e                 in_kind,
    input  wire [SETW-1:0]           in_set,     // look, walk
    input  wire [WAYW-1:0]           in_way,     // walk
    input  wire [NOC_ADDR_WIDTH-1:0] in_addr,    // look
    input  wire [HOMEW-1:0]          in_home,    // look
    input  wire [ENTW-1:0]           in_ent,     // again, fill
    input  wire [NOC_SECTORS-1:0]    in_smask,
    input  wire [NOC_SECTORS-1:0]    in_need,    // look: sectors that have to be there
    input  wire                      in_store,   // leaves its sectors valid and dirty
    input  wire                      in_nokeep,

    // D2
    output wire                      out_valid,
    output l2_kind_e                 out_kind,
    output wire                      out_go,     // takes effect now
    output wire                      out_wait,   // joins the waiting requests of out_ent
    output wire [SETW-1:0]           out_set,
    output wire [WAYW-1:0]           out_way,
    output wire [NOC_SECTORS-1:0]    out_smask,
    output wire [ENTW-1:0]           out_ent,
    output wire [NOC_SECTORS-1:0]    out_fetch,  // sectors to ask memory for
    output wire [NOC_ADDR_WIDTH-1:0] out_addr,   // of a look
    output wire [HOMEW-1:0]          out_home,
    output wire                      out_new,    // takes an entry
    output wire                      out_miss,   // puts its line into a way
    output wire                      out_evict,
    output wire [NOC_SECTORS-1:0]    out_dirty,

    // a cycle after out_evict
    output wire [NOC_ADDR_WIDTH-1:0] evict_addr,
    output wire [HOMEW-1:0]          evict_home,

    output wire                      ent_freed,  // an entry was given back in the last cycle
    output wire [ENTRIES-1:0][NOC_SECTORS-1:0] ent_coming,

    // ways of these sets that a miss holds
    input  wire [CANDIDATES-1:0][SETW-1:0] cand_set,
    output wire [CANDIDATES-1:0][WAYW:0]   cand_busy,

    output wire                      tag_reads,  // of the memory, in this cycle
    output wire                      tag_writes
);
    localparam S     = NOC_SECTORS;
    localparam TL    = TAG_LATENCY;
    localparam D1    = TL;
    localparam D2    = TL + 1;
    localparam BACK  = TL + 2;      // operations behind a new line that read its old tag
    localparam TAGW  = HOMEW + NOC_ADDR_WIDTH;
    localparam CNTW  = `CLOG2(WAITING + 1);

    typedef struct packed {
        logic                      valid;
        l2_kind_e                  kind;
        logic [SETW-1:0]           set;
        logic [WAYS-1:0]           way;
        logic [NOC_ADDR_WIDTH-1:0] addr;
        logic [HOMEW-1:0]          home;
        logic [ENTW-1:0]           ent;
        logic [S-1:0]              smask;
        logic [S-1:0]              need;
        logic                      store;
        logic                      nokeep;
        logic [BACK:1]             same_set;   // as the operation so many places ahead
        logic [BACK:1]             same_line;
    } op_t;

    // of a set, in flip-flops
    typedef struct packed {
        logic [WAYS-1:0][S-1:0]    there;
        logic [WAYS-1:0][S-1:0]    dirty;
        logic [WAYS-2:0]           older;      // tree, 1: the older half is the upper one
    } set_t;

    // the same with what the entries know of the ways
    typedef struct packed {
        set_t                      set;
        logic [WAYS-1:0]           used;
        logic [WAYS-1:0]           busy;       // has an entry
        logic [WAYS-1:0][S-1:0]    held;       // a waiting request comes first
        logic [WAYS-1:0][ENTW-1:0] ent;
    } view_t;

    ///////////////////////////////////////////////////////////////////////////
    // Entries

    reg [ENTRIES-1:0]           ent_valid;
    reg [ENTRIES-1:0][SETW-1:0] ent_set;
    reg [ENTRIES-1:0][WAYS-1:0] ent_way;
    reg [ENTRIES-1:0][S-1:0]    ent_coming_r;
    reg [ENTRIES-1:0][S-1:0]    ent_held;     // includes those on the way
    reg [ENTRIES-1:0][CNTW-1:0] ent_waiting;  // requests, until they pass D2 again

    ///////////////////////////////////////////////////////////////////////////
    // Pipe

    op_t [D2:0] pipe;       // 0 is T1
    op_t        head;       // pipe[0] with what its entry knows

    typedef struct packed {
        logic            valid;             // put a line into a way
        logic [SETW-1:0] set;
        logic [WAYS-1:0] way;
        logic [TAGW-1:0] tag;
    } line_t;

    line_t              line_d2;
    line_t [BACK:1]     lines;              // decided so many cycles ago

    always @(*) begin
        head = pipe[0];
        if (pipe[0].kind == L2_AGAIN || pipe[0].kind == L2_FILL) begin
            head.set = ent_set[pipe[0].ent];
            head.way = ent_way[pipe[0].ent];
        end
        for (integer k = 1; k <= BACK; ++k) begin
            if (k <= D2) begin
                head.same_set[k]  = pipe[k].valid && (pipe[k].kind != L2_MARK) && (pipe[k].set == head.set);
                head.same_line[k] = (pipe[k].addr == head.addr);
            end else begin
                head.same_set[k]  = (lines[k - D2].set == head.set);
                head.same_line[k] = (lines[k - D2].tag[NOC_ADDR_WIDTH-1:0] == head.addr);
            end
        end
    end

    always @(posedge clk) begin
        pipe[0].kind      <= in_kind;
        pipe[0].set       <= in_set;
        pipe[0].way       <= WAYS'(1) << in_way;
        pipe[0].addr      <= in_addr;
        pipe[0].home      <= in_home;
        pipe[0].ent       <= in_ent;
        pipe[0].smask     <= in_smask;
        pipe[0].need      <= in_need;
        pipe[0].store     <= in_store;
        pipe[0].nokeep    <= in_nokeep;
        pipe[0].same_set  <= '0;
        pipe[0].same_line <= '0;
        pipe[1] <= head;
        for (integer k = 2; k <= D2; ++k) begin
            pipe[k] <= pipe[k-1];
        end
        for (integer k = 2; k <= BACK; ++k) begin
            lines[k] <= lines[k-1];
        end
        lines[1] <= line_d2;

        pipe[0].valid <= in_valid;
        if (reset) begin
            for (integer k = 0; k <= D2; ++k) begin
                pipe[k].valid <= 1'b0;
            end
            for (integer k = 1; k <= BACK; ++k) begin
                lines[k].valid <= 1'b0;
            end
        end
    end

    op_t d1, d2;
    assign d1 = pipe[D1];
    assign d2 = pipe[D2];
    `UNUSED_VAR (d1)
    `UNUSED_VAR (d2)

    ///////////////////////////////////////////////////////////////////////////
    // Tags. New ones wait for a cycle without a read; no look is admitted
    // while one waits.

    // The reads stop as soon as one waits, so another can only come while the
    // first is held up by the interval.
    localparam NEWS = TAG_INTERVAL;
    localparam NEWW = `CLOG2(NEWS + 1);

    wire            tag_read = pipe[0].valid && (pipe[0].kind == L2_LOOK || pipe[0].kind == L2_WALK);
    wire            tag_rd_ready, tag_wr_ready;
    line_t [NEWS:0] news;                   // oldest first
    reg [NEWW-1:0]  news_n;
    wire            tag_write = (news_n != 0) && ~tag_read && tag_wr_ready;
    wire [WAYS-1:0][TAGW-1:0] tag_rdata;

    wire [NEWW-1:0] news_at = news_n - NEWW'(tag_write);
    always @(posedge clk) begin
        for (integer i = 0; i < NEWS; ++i) begin
            if (lines[1].valid && (news_at == NEWW'(i))) begin
                news[i] <= lines[1];
            end else if (tag_write) begin
                news[i] <= news[i+1];
            end
        end
        news[NEWS] <= '0;
        if (reset) begin
            news_n <= '0;
        end else begin
            news_n <= news_at + NEWW'(lines[1].valid);
        end
        `ASSERT(reset || (32'(news_at) + 32'(lines[1].valid) <= NEWS), ("too many new tags"));
        `ASSERT(reset || ~tag_read || tag_rd_ready, ("tag read inside the interval"));
    end

    VX_ram #(
        .DATAW    (WAYS * TAGW),
        .SIZE     (SETS),
        .MASKW    (WAYS),
        .PORTS    ("1RW"),
        .LATENCY  (TAG_LATENCY),
        .INTERVAL (TAG_INTERVAL),
        .STORE    ("SRAM")
    ) tags (
        .clk      (clk),
        .reset    (reset),
        .read     (tag_read),
        .raddr    (pipe[0].set),
        .rd_ready (tag_rd_ready),
        .rdata    (tag_rdata),
        .write    (tag_write),
        .wmask    (news[0].way),
        .waddr    (news[0].set),
        .wdata    ({WAYS{news[0].tag}}),
        .wr_ready (tag_wr_ready)
    );

    assign tag_reads  = tag_read;
    assign tag_writes = tag_write;

    // What enters now reads after the write of this cycle. The looks already in
    // the pipe are the ones whose compares are corrected.
    wire look_gap = (TAG_INTERVAL == 1) || ~(tag_read || tag_write);
    assign look_ready = ready && ~lines[1].valid && (news_at == 0) && look_gap;

    ///////////////////////////////////////////////////////////////////////////
    // State of the sets

    set_t set_rd, set_wr;
    reg            init_r;
    reg [SETW-1:0] init_set;

    always @(posedge clk) begin
        if (reset) begin
            init_r   <= 1'b1;
            init_set <= '0;
        end else if (init_r) begin
            init_set <= init_set + SETW'(1);
            init_r   <= (init_set != SETW'(SETS-1));
        end
    end
    assign ready = ~init_r;

    wire set_write = d2.valid && (d2.kind != L2_MARK);

    VX_ram #(
        .DATAW   ($bits(set_t)),
        .SIZE    (SETS),
        .LATENCY (0),
        .STORE   ("FLOPS")
    ) states (
        .clk      (clk),
        .reset    (reset),
        .read     (d1.valid),
        .raddr    (d1.set),
        `UNUSED_PIN (rd_ready),
        .rdata    (set_rd),
        .write    (init_r || set_write),
        .wmask    (1'b1),
        .waddr    (init_r ? init_set : d2.set),
        .wdata    (init_r ? $bits(set_t)'(0) : set_wr),
        `UNUSED_PIN (wr_ready)
    );

    ///////////////////////////////////////////////////////////////////////////
    // D1

    view_t view_rd, view_d1, view_d2, view_wr;
    reg [WAYS-1:0] match_d1, match_d2;
    reg [WAYS-1:0][TAGW-1:0] tags_d2;

    wire follows = d1.same_set[1];      // the operation in D2 is of this set

    // What the entries know of the ways of this set. As reductions, because a
    // loop that ors entry by entry becomes a chain as long as the table.
    wire [ENTRIES-1:0]          ent_here;
    wire [WAYS-1:0]             way_busy;
    wire [WAYS-1:0][S-1:0]      way_held;
    wire [WAYS-1:0][ENTW-1:0]   way_ent;

    for (genvar e = 0; e < ENTRIES; ++e) begin : g_ent_here
        assign ent_here[e] = ent_valid[e] && (ent_set[e] == d1.set);
    end
    for (genvar w = 0; w < WAYS; ++w) begin : g_ways
        wire [ENTRIES-1:0] here;
        for (genvar e = 0; e < ENTRIES; ++e) begin : g_here
            assign here[e] = ent_here[e] && ent_way[e][w];
        end
        assign way_busy[w] = (| here);
        for (genvar s = 0; s < S; ++s) begin : g_held
            wire [ENTRIES-1:0] held_e;
            for (genvar e = 0; e < ENTRIES; ++e) begin : g_e
                assign held_e[e] = ent_held[e][s];
            end
            assign way_held[w][s] = (| (here & held_e));
        end
        for (genvar i = 0; i < ENTW; ++i) begin : g_index
            wire [ENTRIES-1:0] index_e;
            for (genvar e = 0; e < ENTRIES; ++e) begin : g_e
                assign index_e[e] = 1'(e >> i);
            end
            assign way_ent[w][i] = (| (here & index_e));
        end
    end

    always @(*) begin
        view_rd     = '0;
        view_rd.set = set_rd;
        view_rd.busy = way_busy;
        view_rd.held = way_held;
        view_rd.ent  = way_ent;
        for (integer w = 0; w < WAYS; ++w) begin
            view_rd.used[w] = (| set_rd.there[w]) || view_rd.busy[w];
        end
        view_d1 = follows ? view_wr : view_rd;
    end

    always @(*) begin
        for (integer w = 0; w < WAYS; ++w) begin
            match_d1[w] = (tag_rdata[w][NOC_ADDR_WIDTH-1:0] == d1.addr);
        end
        for (integer k = BACK; k >= 2; --k) begin
            if (lines[k-1].valid && d1.same_set[k]) begin
                for (integer w = 0; w < WAYS; ++w) begin
                    if (lines[k-1].way[w]) begin
                        match_d1[w] = d1.same_line[k];
                    end
                end
            end
        end
        if (line_d2.valid && follows) begin
            for (integer w = 0; w < WAYS; ++w) begin
                if (line_d2.way[w]) begin
                    match_d1[w] = d1.same_line[1];
                end
            end
        end
        match_d1 = (d1.kind == L2_LOOK) ? (match_d1 & view_d1.used) : d1.way;
    end

    always @(posedge clk) begin
        view_d2  <= view_d1;
        match_d2 <= match_d1;
        tags_d2  <= tag_rdata;
    end

    ///////////////////////////////////////////////////////////////////////////
    // D2

    // the way to give up: an empty one, else down the tree past the busy ones
    function automatic logic [WAYS-1:0] victim_of(
        input logic [WAYS-1:0] used, input logic [WAYS-1:0] in_use, input logic [WAYS-2:0] older
    );
        logic [2*WAYS-1:1] shut, on;
        logic up;
        logic [WAYS-1:0] empty;
        shut = '0;
        shut[2*WAYS-1:WAYS] = in_use;
        for (integer n = WAYS-1; n >= 1; --n) begin
            shut[n] = shut[2*n] && shut[2*n+1];
        end
        on = '0;
        on[1] = 1'b1;
        for (integer n = 1; n < WAYS; ++n) begin
            up = (older[n-1] || shut[2*n]) && ~shut[2*n+1];
            on[2*n]   = on[n] && ~up;
            on[2*n+1] = on[n] && up;
        end
        empty = ~used;
        return (| empty) ? (empty & -empty) : on[2*WAYS-1:WAYS];
    endfunction

    // `first` makes the way the next one to go, else the last
    function automatic logic [WAYS-2:0] order_of(
        input logic [WAYS-2:0] older, input logic [WAYS-1:0] way, input logic first
    );
        logic [2*WAYS-1:1] on;
        logic [WAYS-2:0] order;
        on = '0;
        on[2*WAYS-1:WAYS] = way;
        for (integer n = WAYS-1; n >= 1; --n) begin
            on[n] = on[2*n] || on[2*n+1];
        end
        for (integer n = 1; n < WAYS; ++n) begin
            order[n-1] = on[n] ? (on[2*n+1] == first) : older[n-1];
        end
        return order;
    endfunction

    wire look  = d2.valid && (d2.kind == L2_LOOK);
    wire again = d2.valid && (d2.kind == L2_AGAIN);
    wire fill  = d2.valid && (d2.kind == L2_FILL);
    wire walk  = d2.valid && (d2.kind == L2_WALK);

    logic [S-1:0]    there, dirty, held;
    logic            busy;
    logic [ENTW-1:0] busy_ent;

    always @(*) begin
        there  = '0;
        dirty  = '0;
        held   = '0;
        busy   = 1'b0;
        busy_ent = '0;
        for (integer w = 0; w < WAYS; ++w) begin
            there      |= view_d2.set.there[w] & {S{match_d2[w]}};
            dirty      |= view_d2.set.dirty[w] & {S{match_d2[w]}};
            held       |= view_d2.held[w] & {S{match_d2[w]}};
            busy       |= view_d2.busy[w] && match_d2[w];
            busy_ent |= view_d2.ent[w] & {ENTW{match_d2[w]}};
        end
    end

    wire [WAYS-1:0] victim = victim_of(view_d2.used, view_d2.busy, view_d2.set.older);
    logic [S-1:0] victim_dirty;
    always @(*) begin
        victim_dirty = '0;
        for (integer w = 0; w < WAYS; ++w) begin
            victim_dirty |= view_d2.set.dirty[w] & {S{victim[w]}};
        end
    end

    wire            miss   = look && ~(| match_d2);
    wire            stay   = look && ((| (held & d2.smask)) || (| (d2.need & ~there)));
    wire            go     = (look && ~stay) || again;
    // A held sector is on its way, or a waiting store fills all of it: a fetch of
    // its own would come after that store and undo it. What is fetched beside the
    // needed sectors is held as well.
    wire [S-1:0]    lacks  = ~there & ~held & {S{look}};
    wire [S-1:0]    fetch  = l2_fetch_blocks(d2.need & lacks) & lacks;
    wire [S-1:0]    holds  = (d2.smask | fetch) & {S{stay}};
    wire            enters = (| fetch) && ~busy;
    wire            stores = go && d2.store;
    wire [WAYS-1:0] way    = miss ? victim : match_d2;

    wire            free_valid;
    wire [ENTW-1:0] free_index;
    wire [ENTW-1:0] ent    = look ? (busy ? busy_ent : free_index) : d2.ent;

    // An entry ends with its last waiting request; no sector is on the way
    // without one that waits for it.
    wire last = again && (ent_waiting[d2.ent] == CNTW'(1));
    `RUNTIME_ASSERT(~last || (ent_coming_r[d2.ent] == '0), ("an entry ends before its sectors came"))

    always @(*) begin
        view_wr = view_d2;
        for (integer w = 0; w < WAYS; ++w) begin
            if (miss && victim[w]) begin
                view_wr.set.there[w] = d2.smask & {S{stores}};
                view_wr.set.dirty[w] = d2.smask & {S{stores}};
                view_wr.used[w]      = 1'b1;
            end else if (match_d2[w]) begin
                view_wr.set.there[w] = (view_d2.set.there[w] | (d2.smask & {S{stores || fill}})) & {S{~walk}};
                view_wr.set.dirty[w] = (view_d2.set.dirty[w] | (d2.smask & {S{stores}})) & {S{~walk}};
                view_wr.used[w]      = ~walk;
            end
            if (way[w]) begin
                view_wr.busy[w]   = (view_d2.busy[w] || enters) && ~last;
                view_wr.held[w]   = (view_d2.held[w] | holds) & {S{~last}};
                if (enters) begin
                    view_wr.ent[w] = free_index;
                end
            end
        end
        // A line that is not to be kept goes first, unless others had it before.
        if ((look || again) && (miss || ~d2.nokeep)) begin
            view_wr.set.older = order_of(view_d2.set.older, way, d2.nokeep);
        end
        set_wr = view_wr.set;
    end

    always @(*) begin
        line_d2.valid = miss;
        line_d2.set   = d2.set;
        line_d2.way   = victim;
        line_d2.tag   = {d2.home, d2.addr};
    end

    ///////////////////////////////////////////////////////////////////////////

    always @(posedge clk) begin
        for (integer e = 0; e < ENTRIES; ++e) begin
            if (enters && (free_index == ENTW'(e))) begin
                ent_valid[e]    <= 1'b1;
                ent_set[e]      <= d2.set;
                ent_way[e]      <= way;
                ent_coming_r[e] <= fetch;
                ent_held[e]     <= holds;
                ent_waiting[e]  <= CNTW'(stay);
            end else if (ent_valid[e] && d2.valid && (ent == ENTW'(e)) && (busy || again || fill)) begin
                ent_coming_r[e] <= (ent_coming_r[e] | fetch) & ~(d2.smask & {S{fill}});
                ent_held[e]     <= (ent_held[e] | holds) & {S{~last}};
                ent_waiting[e]  <= ent_waiting[e] + CNTW'(stay) - CNTW'(again);
                ent_valid[e]    <= ~last;
            end
        end
        if (reset) begin
            ent_valid <= '0;
        end
    end

    reg freed_r;
    always @(posedge clk) begin
        freed_r <= last && ~reset;
    end

    VX_l2_free #(
        .SIZE (ENTRIES)
    ) free_entries (
        .clk   (clk),
        .reset (reset),
        .take  (enters),
        .give  (ENTRIES'(last) << d2.ent),
        .valid (free_valid),
        .index (free_index)
    );
    `RUNTIME_ASSERT(~enters || free_valid, ("no entry is free"))
    `RUNTIME_ASSERT(~miss || $onehot(victim & ~view_d2.busy), ("no way is free"))

    ///////////////////////////////////////////////////////////////////////////

    wire [WAYW-1:0] way_index;
    VX_onehot_encoder #(
        .N (WAYS)
    ) way_encoder (
        .data_in  (way),
        .data_out (way_index),
        `UNUSED_PIN (valid_out)
    );

    assign out_valid = d2.valid;
    assign out_kind  = d2.kind;
    assign out_go    = go;
    assign out_wait  = stay;
    assign out_set   = d2.set;
    assign out_way   = way_index;
    assign out_smask = d2.smask;
    assign out_ent   = ent;
    assign out_fetch = fetch;
    assign out_addr  = d2.addr;
    assign out_home  = d2.home;
    assign out_new   = enters;
    assign out_miss  = miss;
    assign out_evict = (miss && (| victim_dirty)) || (walk && (| dirty));
    assign out_dirty = walk ? dirty : victim_dirty;

    // The victim's tag, unless the way got its line so lately that the read missed it.
    reg [TAGW-1:0]   evict_tag_r;
    reg [WAYS-1:0]   evict_way_r;
    reg [BACK:1]     evict_same_r;
    logic [TAGW-1:0] evict_tag, evict_read;

    always @(*) begin
        evict_read = '0;
        for (integer w = 0; w < WAYS; ++w) begin
            evict_read |= tags_d2[w] & {TAGW{way[w]}};
        end
    end
    always @(posedge clk) begin
        evict_tag_r  <= evict_read;
        evict_way_r  <= way;
        evict_same_r <= d2.same_set;
    end

    line_t [BACK+1:2] past;       // as `lines`, seen from a cycle after D2
    assign past[BACK:2] = lines[BACK:2];
    reg line_last_valid;
    line_t line_last;
    always @(posedge clk) begin
        line_last       <= lines[BACK];
        line_last_valid <= lines[BACK].valid && ~reset;
    end
    always @(*) begin
        past[BACK+1]       = line_last;
        past[BACK+1].valid = line_last_valid;
    end
    always @(*) begin
        evict_tag = evict_tag_r;
        for (integer k = BACK; k >= 1; --k) begin
            if (past[k+1].valid && evict_same_r[k] && (| (past[k+1].way & evict_way_r))) begin
                evict_tag = past[k+1].tag;
            end
        end
    end
    assign {evict_home, evict_addr} = evict_tag;

    assign ent_freed  = freed_r;
    assign ent_coming = ent_coming_r;

    for (genvar c = 0; c < CANDIDATES; ++c) begin : g_candidates
        wire [ENTRIES-1:0] here;
        wire [WAYS-1:0]    ways;
        for (genvar e = 0; e < ENTRIES; ++e) begin : g_here
            assign here[e] = ent_valid[e] && (ent_set[e] == cand_set[c]);
        end
        for (genvar w = 0; w < WAYS; ++w) begin : g_ways
            wire [ENTRIES-1:0] way_e;
            for (genvar e = 0; e < ENTRIES; ++e) begin : g_e
                assign way_e[e] = ent_way[e][w];
            end
            assign ways[w] = (| (here & way_e));
        end
        `POP_COUNT(cand_busy[c], ways);
    end

endmodule
