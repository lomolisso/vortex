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

// One lane of a slice: the requests of one part of the lines, from their queues
// through the decision stage to the queues of the data banks. Each cycle one
// operation is admitted, and only when there is room for all that it may need,
// so that nothing behind this point ever stops:
//
//   a fill, before a request that has waited, before a step of a flush, before
//   a new request of one of the inputs.
//
// The counters say what is taken or set aside. What an operation turns out not
// to need is counted back a cycle after its decision. Every condition is read
// from registers.
//
// Requests that have to wait are records in a memory; each miss entry keeps a
// list of its own. The record of a request that goes again is read beside the
// tag pipe, whose first stages it does not need.
module VX_l2_lane import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*; (
    input  wire                     clk,
    input  wire                     reset,
    output wire                     ready,          // out of reset

    // requests of each input
    input  wire [1:0]               req_push,
    input  l2_req_t [1:0]           req_data,
    output wire [1:0]               req_room,

    // fences leave a mark in each lane's order
    output wire                     mark_valid,
    output wire [L2_FENCEW-1:0]     mark_id,
    output wire                     fence_ready,

    // a flush: first no look enters, then all ways are emptied
    input  wire                     flush_start,
    input  wire                     flush_stop,
    input  wire                     flush_walk,
    output wire                     drained,        // no line has a miss
    output wire                     walked,         // and all victims are in memory's hands

    // sectors from memory
    input  wire                     fill_valid,
    input  wire [L2_ENTW-1:0]       fill_ent,
    input  wire [NOC_SECTORS-1:0]   fill_smask,
    input  wire [L2_BEATW-1:0]      fill_beat,
    output wire                     fill_take,

    // one place at hand among the replies of each side
    input  wire [1:0]               slot_valid,
    input  wire [1:0][L2_SLOTW-1:0] slot_index,
    output wire [1:0]               slot_take,
    output l2_arm_t                 arm,
    output l2_place_t               drop,           // not needed after all

    // accesses to the data banks
    output wire [NOC_SECTORS-1:0]   access_push,
    output l2_access_t [NOC_SECTORS-1:0] access_data,
    input  wire [NOC_SECTORS-1:0]   access_done,

    // to memory
    output wire                     fetch_push,
    output l2_fetch_t               fetch_data,
    input  wire                     fetch_sent,
    output wire                     victim_push,
    output wire [NOC_SECTORS-1:0]   victim_smask,
    output wire [NOC_ADDR_WIDTH-1:0] victim_addr,   // a cycle later
    input  wire                     victim_sent,

    output l2_commit_t              commit,

    output wire [L2_WAITS-1:0]      event_wait,
    output wire                     event_hit,
    output wire                     event_miss,
    output wire                     tag_read,
    output wire                     tag_write,
    output wire [1:0]               record_reads,
    output wire [1:0]               record_writes
);
    localparam S     = NOC_SECTORS;
    localparam TL    = L2_TAG_LATENCY;
    localparam D1    = TL;
    localparam D2    = TL + 1;
    localparam HALF  = L2_RECORDS / 2;
    localparam HALFW = `LOG2UP(HALF);

    `STATIC_ASSERT(L2_RECORDS >= 4, ("invalid parameter"))

    // What goes beside the tag pipe.
    typedef struct packed {
        l2_rest_t             rest;
        logic                 again;
        logic                 data;
        logic                 ack;
        logic                 store;
        logic                 nokeep;
        logic                 out;
        logic [L2_SLOTW-1:0]  slot;
        logic                 fence;
        logic [L2_FENCEW-1:0] fence_id;
        logic [L2_HARTW-1:0]  hart;
        logic [L2_BEATW-1:0]  beat;
    } pass_t;

    ///////////////////////////////////////////////////////////////////////////
    // Requests

    localparam QCNTW = `MAX(2, `CLOG2(L2_LANE_QUEUE + 1));

    l2_req_t [1:0][1:0]     heads;      // of each input, the oldest and the next
    wire [1:0][QCNTW-1:0]   queue_size;
    wire [1:0]              queue_pop;

    for (genvar i = 0; i < 2; ++i) begin : g_queues
        VX_l2_queue #(
            .DATAW ($bits(l2_req_t)),
            .DEPTH (L2_LANE_QUEUE),
            .CNTW  (QCNTW),
            .HEADS (2)
        ) requests (
            .clk     (clk),
            .reset   (reset),
            .push    (req_push[i]),
            .pop     (queue_pop[i]),
            .data_in (req_data[i]),
            .heads   (heads[i]),
            .size    (queue_size[i])
        );
        assign req_room[i] = (queue_size[i] != QCNTW'(L2_LANE_QUEUE));
    end

    ///////////////////////////////////////////////////////////////////////////
    // Places taken or set aside. What is full, for a look that comes in this
    // cycle and for none, is worked out a cycle ahead, because the look is late.

    localparam ENTSW    = `CLOG2(L2_ENTRIES + 1);
    localparam RECSW    = `CLOG2(HALF + 1);
    localparam LINESW   = `CLOG2(L2_LINES + 1);
    localparam FETCHESW = `CLOG2(L2_FETCHES + 1);
    localparam LOOKSW   = `CLOG2(TL + 4);
    localparam BANKSW   = `CLOG2(L2_BANK_QUEUE + 1);

    reg [ENTSW-1:0]         ents_r;
    reg [1:0][RECSW-1:0]    recs_r;
    reg [LINESW-1:0]        lines_r;
    reg [FETCHESW-1:0]      fetches_r;
    reg [LOOKSW-1:0]        looks_r;        // between admission and what the entries show
    reg [S-1:0][BANKSW-1:0] banks_r;

    // without what comes in this cycle
    wire [ENTSW-1:0]         ents_n;
    wire [1:0][RECSW-1:0]    recs_n;
    wire [LINESW-1:0]        lines_n;
    wire [FETCHESW-1:0]      fetches_n;
    wire [LOOKSW-1:0]        looks_n;

    reg           no_entry, no_record, no_line, no_fetch;
    reg [S-1:0]   bank_full;
    reg [1:0]     no_way;

    ///////////////////////////////////////////////////////////////////////////
    // Admission

    wire look_ready;

    wire fill_go = fill_valid && ~(| (fill_smask & bank_full));

    reg                again_valid;
    reg [L2_ENTW-1:0]  again_ent;
    reg [L2_RECW-1:0]  again_record;
    l2_info_t          again_info;
    wire again_go = again_valid && ~fill_go
                 && ~(| (again_info.smask & bank_full))
                 && (~again_info.data || slot_valid[again_info.out]);

    reg [L2_SETW+L2_WAYW:0] walk_r;
    wire walk_end = walk_r[L2_SETW+L2_WAYW];
    `STATIC_ASSERT(`IS_POW2(L2_SETS) && `IS_POW2(L2_WAYS), ("invalid parameter"))
    wire walk_go = flush_walk && ~walk_end && look_ready && ~no_line && ~(| bank_full)
                && ~fill_go && ~again_go;

    // How many ways a miss holds in the set of each head was seen a cycle ago;
    // looks that are still in the pipe may add to it. Until the set of a new
    // head was looked up, all entries may be in it.
    wire [3:0][L2_SETW-1:0] cand_set;
    wire [3:0][L2_WAYW:0]   cand_busy;

    localparam HELDW = `MAX(ENTSW, `MAX(LOOKSW, L2_WAYW + 1)) + 1;

    // with one look more, and without
    wire [3:0][1:0] cand_full;
    for (genvar c = 0; c < 4; ++c) begin : g_cand_full
        wire [HELDW-1:0] held = HELDW'(cand_busy[c]) + HELDW'(looks_n);
        assign cand_full[c] = {held >= HELDW'(L2_WAYS-1), held >= HELDW'(L2_WAYS)};
    end
    wire [1:0] ents_full = {HELDW'(ents_n) >= HELDW'(L2_WAYS-1), HELDW'(ents_n) >= HELDW'(L2_WAYS)};

    reg         side_r;
    wire [1:0]  present, mark, needs_slot, slot_ok, may_look, asks;
    for (genvar i = 0; i < 2; ++i) begin : g_sides
        assign cand_set[2*i]   = heads[i][0].set;
        assign cand_set[2*i+1] = heads[i][1].set;

        always @(posedge clk) begin
            if (reset) begin
                no_way[i] <= 1'b0;
            end else if (queue_pop[i]) begin
                no_way[i] <= (queue_size[i] > QCNTW'(1)) ? cand_full[2*i+1][look_go] : ents_full[look_go];
            end else begin
                no_way[i] <= present[i] ? cand_full[2*i][look_go] : ents_full[look_go];
            end
        end
        assign present[i]    = (queue_size[i] != '0);
        assign mark[i]       = heads[i][0].mark;
        assign needs_slot[i] = heads[i][0].ack || heads[i][0].info.data;
        assign slot_ok[i]    = ~needs_slot[i] || slot_valid[heads[i][0].info.out];
        assign asks[i]       = present[i] && ~mark[i] && ~flush_stop;
        assign may_look[i]   = present[i] && slot_ok[i]
                            && (mark[i] || (~flush_stop && look_ready && ~no_entry && ~no_record && ~no_line
                                                        && ~no_fetch && ~no_way[i] && ~(| bank_full)));
    end

    wire side       = may_look[side_r] ? side_r : ~side_r;
    wire request_ok = ~fill_go && ~again_go && ~walk_go;
    wire request_go = request_ok && (| may_look);
    l2_req_t request;
    assign request  = heads[side][0];
    wire look_go    = request_go && ~request.mark;

    assign queue_pop = 2'(request_go) << side;
    assign fill_take = fill_go;

    // An input that is behind the one that goes did not ask.
    wire second_asks = asks[~side_r] && ~may_look[side_r];
    assign event_wait[L2_NO_ENTRY]  = request_ok && (asks[side_r] || second_asks) && no_entry;
    assign event_wait[L2_NO_RECORD] = request_ok && (asks[side_r] || second_asks) && no_record;
    assign event_wait[L2_NO_LINE]   = request_ok && (asks[side_r] || second_asks) && no_line;
    assign event_wait[L2_NO_WAY]    = request_ok && ((asks[side_r] && no_way[side_r]) || (second_asks && no_way[~side_r]));

    assign slot_take[0] = (again_go && again_info.data && ~again_info.out)
                       || (request_go && needs_slot[side] && ~request.info.out);
    assign slot_take[1] = (again_go && again_info.data && again_info.out)
                       || (request_go && needs_slot[side] && request.info.out);

    always @(posedge clk) begin
        if (request_go) begin
            side_r <= ~side;
        end
        if (walk_go) begin
            walk_r <= walk_r + 1;
        end
        if (flush_start) begin
            walk_r <= '0;
        end
        if (reset) begin
            side_r <= 1'b0;
            walk_r <= '0;
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Decision

    l2_kind_e               in_kind;
    wire                    in_valid = fill_go || again_go || walk_go || request_go;
    wire [S-1:0]            in_smask = fill_go ? fill_smask : again_go ? again_info.smask : request.info.smask;

    always @(*) begin
        if (fill_go) begin
            in_kind = L2_FILL;
        end else if (again_go) begin
            in_kind = L2_AGAIN;
        end else if (walk_go) begin
            in_kind = L2_WALK;
        end else begin
            in_kind = request.mark ? L2_MARK : L2_LOOK;
        end
    end

    wire                      out_valid, out_go, out_wait, out_new, out_evict, ent_freed;
    l2_kind_e                 out_kind;
    wire [L2_SETW-1:0]        out_set;
    wire [L2_WAYW-1:0]        out_way;
    wire [S-1:0]              out_smask, out_fetch, out_dirty;
    wire [L2_ENTW-1:0]        out_ent;
    wire [NOC_ADDR_WIDTH-1:0] out_addr;
    wire [L2_ENTRIES-1:0][S-1:0] ent_coming;

    VX_l2_decide #(
        .SETS         (L2_SETS),
        .WAYS         (L2_WAYS),
        .ENTRIES      (L2_ENTRIES),
        .WAITING      (L2_RECORDS),
        .TAG_LATENCY  (L2_TAG_LATENCY),
        .TAG_INTERVAL (L2_TAG_INTERVAL),
        .CANDIDATES   (4)
    ) decide (
        .clk        (clk),
        .reset      (reset),
        .ready      (ready),
        .look_ready (look_ready),
        .in_valid   (in_valid),
        .in_kind    (in_kind),
        .in_set     (walk_go ? walk_r[L2_WAYW +: L2_SETW] : request.set),
        .in_way     (walk_r[L2_WAYW-1:0]),
        .in_addr    (request.addr),
        .in_home    (request.home),
        .in_ent     (fill_go ? fill_ent : again_ent),
        .in_smask   (in_smask),
        .in_need    (request.need),
        .in_store   (again_go ? again_info.store : request.info.store),
        .in_nokeep  (again_go ? again_info.nokeep : request.info.nokeep),
        .out_valid  (out_valid),
        .out_kind   (out_kind),
        .out_go     (out_go),
        .out_wait   (out_wait),
        .out_set    (out_set),
        .out_way    (out_way),
        .out_smask  (out_smask),
        .out_ent    (out_ent),
        .out_fetch  (out_fetch),
        .out_addr   (out_addr),
        `UNUSED_PIN (out_home),
        .out_new    (out_new),
        .out_evict  (out_evict),
        .out_dirty  (out_dirty),
        .evict_addr (victim_addr),
        `UNUSED_PIN (evict_home),
        .ent_freed  (ent_freed),
        .ent_coming (ent_coming),
        .cand_set   (cand_set),
        .cand_busy  (cand_busy),
        .tag_reads  (tag_read),
        .tag_writes (tag_write)
    );

    pass_t        pass_in, op;
    pass_t [D2:0] pass_r;
    l2_rest_t     record;       // read beside the tags, here in D1

    always @(*) begin
        pass_in.rest     = request.rest;
        pass_in.again    = again_go;
        pass_in.data     = again_go ? again_info.data : (request.info.data && ~fill_go && ~walk_go);
        pass_in.ack      = request.ack && request_go;
        pass_in.store    = again_go ? again_info.store : request.info.store;
        pass_in.nokeep   = again_go ? again_info.nokeep : request.info.nokeep;
        pass_in.out      = again_go ? again_info.out : request.info.out;
        pass_in.slot     = slot_index[pass_in.out];
        pass_in.fence    = request.fence;
        pass_in.fence_id = request.fence_id;
        pass_in.hart     = request.hart;
        pass_in.beat     = fill_beat;
    end

    always @(posedge clk) begin
        pass_r[0] <= pass_in;
        for (integer k = 1; k <= D2; ++k) begin
            pass_r[k] <= pass_r[k-1];
        end
        if (pass_r[D1].again) begin
            pass_r[D2].rest <= record;
        end
    end
    assign op = pass_r[D2];
    `UNUSED_VAR (op)

    wire look  = out_valid && (out_kind == L2_LOOK);
    wire fill  = out_valid && (out_kind == L2_FILL);
    wire walk  = out_valid && (out_kind == L2_WALK);
    wire marks = out_valid && (out_kind == L2_MARK);

    assign mark_valid = marks && op.fence;
    assign mark_id    = op.fence_id;

    ///////////////////////////////////////////////////////////////////////////
    // The order of the requests to a line is their order here, also for one
    // that has to wait: its store is acknowledged and its reservation settled
    // now.

    localparam STATW  = `LOG2UP(L2_STATIONS);
    localparam CREDIT = 6'd63;  // times a hart keeps its reservation against others

    typedef struct packed {
        logic                      valid;
        logic [NOC_ADDR_WIDTH-1:0] addr;
        logic [L2_HARTW-1:0]       hart;
        logic [5:0]                credit;
    } station_t;

    station_t [L2_STATIONS-1:0] stations;
    station_t station, station_n;
    logic sc_fail;

    wire [STATW-1:0] station_at = (L2_STATIONS == 1) ? '0 : STATW'(out_set);
    assign station = stations[station_at];

    wire is_lr = op.rest.atomic && (op.rest.aop == 5'(AMO_OP_LR));
    wire is_sc = op.rest.atomic && (op.rest.aop == 5'(AMO_OP_SC));
    wire same_line = station.valid && (station.addr == out_addr);
    wire same_hart = same_line && (station.hart == op.hart);

    always @(*) begin
        station_n = station;
        sc_fail   = 1'b0;
        if (is_lr) begin
            if (~station.valid || same_hart || (station.credit == '0)) begin
                station_n = {1'b1, out_addr, op.hart, CREDIT};
            end else begin
                station_n.credit = station.credit - 6'd1;
            end
        end else if (is_sc) begin
            sc_fail = ~same_hart;
            station_n.valid = station.valid && ~same_hart;
        end else begin
            station_n.valid = station.valid && ~same_line;
        end
    end

    always @(posedge clk) begin
        if (look && (op.store || op.rest.atomic)) begin
            stations[station_at] <= station_n;
        end
        if (reset) begin
            for (integer i = 0; i < L2_STATIONS; ++i) begin
                stations[i].valid <= 1'b0;
            end
        end
    end

    l2_rest_t rest;
    always @(*) begin
        rest = op.rest;
        if (look) begin
            rest.sc_fail = sc_fail;
        end
    end

    // Where a policy that keeps copies in other partitions learns of a write.
    wire coh_ready;
    noc_node_t write_rqst;
    assign write_rqst.part  = op.hart[NOC_THREAD_WIDTH + NOC_WARP_WIDTH + NOC_INDEX_WIDTH +: NOC_PART_WIDTH];
    assign write_rqst.kind  = NOC_SM;
    assign write_rqst.index = op.hart[NOC_THREAD_WIDTH + NOC_WARP_WIDTH +: NOC_INDEX_WIDTH];
    VX_l2_coh coherence (
        .clk         (clk),
        .reset       (reset),
        .write_valid (look && op.store),
        .write_addr  (out_addr),
        .write_rqst  (write_rqst),
        .write_ready (coh_ready),
        `UNUSED_PIN  (inv_valid),
        `UNUSED_PIN  (inv_addr),
        `UNUSED_PIN  (inv_dst),
        .inv_ready   (1'b1),
        .ack_valid   (1'b0),
        .ack_tag     ('0),
        .fence_ready (fence_ready)
    );
    `RUNTIME_ASSERT(~(look && op.store) || coh_ready, ("the coherence policy holds up a write"))

    l2_commit_t commit_r;
    always @(posedge clk) begin
        commit_r.valid   <= look && ~reset;
        commit_r.smask   <= out_smask;
        commit_r.sc_fail <= sc_fail;
    `ifdef SIMULATION
        commit_r.trace   <= op.rest.trace;
    `endif
    end
    assign commit     = commit_r;
    assign event_hit  = look && out_go;
    assign event_miss = look && ~out_go;

    ///////////////////////////////////////////////////////////////////////////
    // What an operation sets off

    always @(*) begin
        arm             = '0;
        arm.place.valid = (marks && (op.ack || op.data)) || (look && op.ack) || (out_go && op.data);
        arm.place.out   = op.out;
        arm.place.slot  = op.slot;
        arm.op          = op.ack ? NOC_ACK : op.rest.push ? NOC_PUSH : NOC_DATA;
        arm.dst         = op.rest.ret;
        arm.tag         = op.rest.tag;
        arm.smask       = (op.ack || marks) ? '0 : out_smask;
        arm.left        = arm.smask;
    `ifdef SIMULATION
        arm.trace       = op.rest.trace;
    `endif
        drop.valid      = out_wait && op.data;
        drop.out        = op.out;
        drop.slot       = op.slot;
    end
    `RUNTIME_ASSERT(~(marks && op.rest.push && op.data), ("a pushed read of no sector"))

    reg [L2_LINEW-1:0] line_r;      // the next victim's place
    wire atomic = op.rest.atomic && op.store;
    wire acts   = fill || (out_go && (op.store || op.data));

    for (genvar s = 0; s < S; ++s) begin : g_access
        assign access_push[s] = access_data[s].evict || access_data[s].op;
        assign access_data[s].row         = L2_ROWW'({out_set, out_way});  // the banks add the lane
        assign access_data[s].evict       = out_evict && out_dirty[s];
        assign access_data[s].op          = acts && out_smask[s];
        assign access_data[s].line        = line_r;
        assign access_data[s].kind        = fill ? L2_REFILL : atomic ? L2_ATOMIC : op.store ? L2_WRITE : L2_READ;
        assign access_data[s].has_operand = rest.held[s] && ~fill;
        assign access_data[s].operand     = rest.operand[s];
        assign access_data[s].has_slot    = op.data;
        assign access_data[s].out         = op.out;
        assign access_data[s].slot        = op.slot;
        assign access_data[s].beat        = op.beat;
        assign access_data[s].sc_fail     = rest.sc_fail;
        assign access_data[s].aop         = rest.aop;
        assign access_data[s].esize       = rest.esize;
        assign access_data[s].ekind       = rest.ekind;
    end

    assign fetch_push       = (| out_fetch);
    assign fetch_data.addr  = out_addr;
    assign fetch_data.smask = out_fetch;
    assign fetch_data.ent   = out_ent;
    assign victim_push      = out_evict;
    assign victim_smask     = out_dirty;

    always @(posedge clk) begin
        if (reset) begin
            line_r <= '0;
        end else if (out_evict) begin
            line_r <= (line_r == L2_LINEW'(L2_LINES-1)) ? '0 : (line_r + L2_LINEW'(1));
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // Records. One that waits is written a cycle after its decision, into the
    // bank that is not read.

    reg                 parked_look, parked_waits;
    reg [L2_ENTW-1:0]   parked_ent;
    l2_info_t           parked_info;
    l2_rest_t           parked_rest;

    reg                 read_r;     // of a record, in T1
    reg [L2_RECW-1:0]   read_place;

    always @(posedge clk) begin
        parked_look  <= look && ~reset;
        parked_waits <= out_wait && ~reset;
        parked_ent   <= out_ent;
        parked_rest  <= rest;
        parked_info  <= {out_smask, op.data, op.out, op.store, op.nokeep};
        read_r       <= again_go && ~reset;
        read_place   <= again_record;
    end

    reg                    record_turn;
    wire                   write_bank  = read_r ? ~read_place[0] : record_turn;
    wire [1:0]             rec_reads   = 2'(read_r) << read_place[0];
    wire [1:0]             rec_writes  = 2'(parked_waits) << write_bank;
    wire [1:0]             rec_free;
    wire [1:0][HALFW-1:0]  rec_index, rec_raddr;
    l2_rest_t [1:0]        rec_rdata;
    wire [L2_RECW-1:0]     write_place = {rec_index[write_bank], write_bank};
    `RUNTIME_ASSERT(~parked_waits || rec_free[write_bank], ("no record is free"))

    for (genvar b = 0; b < 2; ++b) begin : g_records
        assign rec_raddr[b] = read_place[1 +: HALFW];
        VX_l2_free #(
            .SIZE (HALF)
        ) free_records (
            .clk   (clk),
            .reset (reset),
            .take  (rec_writes[b]),
            .give  (HALF'(rec_reads[b]) << read_place[1 +: HALFW]),
            .valid (rec_free[b]),
            .index (rec_index[b])
        );
    end

    VX_ram #(
        .DATAW   ($bits(l2_rest_t)),
        .SIZE    (HALF),
        .PORTS   ("1RW"),
        .BANKS   (2),
        .LATENCY (TL)
    ) records (
        .clk      (clk),
        .reset    (reset),
        .read     (rec_reads),
        .raddr    (rec_raddr),
        `UNUSED_PIN (rd_ready),
        .rdata    (rec_rdata),
        .write    (rec_writes),
        .wmask    (2'b11),
        .waddr    (rec_index),
        .wdata    ({2{parked_rest}}),
        `UNUSED_PIN (wr_ready)
    );

    reg [TL:1] read_bank;
    always @(posedge clk) begin
        read_bank[1] <= read_place[0];
        for (integer k = 2; k <= TL; ++k) begin
            read_bank[k] <= read_bank[k-1];
        end
        if (reset) begin
            record_turn <= 1'b0;
        end else if (parked_waits) begin
            record_turn <= ~write_bank;
        end
    end
    assign record        = rec_rdata[read_bank[TL]];
    assign record_reads  = rec_reads;
    assign record_writes = rec_writes;

    ///////////////////////////////////////////////////////////////////////////
    // A list of records for each entry

    typedef struct packed {
        logic [L2_RECW-1:0] record;
        l2_info_t           info;
    } link_t;

    reg    [L2_ENTRIES-1:0]              list_some;
    reg    [L2_ENTRIES-1:0][L2_RECW-1:0] list_tail;
    link_t [L2_ENTRIES-1:0]              list_head;
    link_t [L2_RECORDS-1:0]              links;     // what comes after a record

    link_t parked_link, next_link;
    assign parked_link = {write_place, parked_info};

    // The last record of a list is found first, its link is written a cycle later.
    reg               late;
    reg [L2_RECW-1:0] late_place;
    link_t            late_link;
    assign next_link = (late && (late_place == again_record)) ? late_link : links[again_record];
    wire again_last = (list_tail[again_ent] == again_record);

    wire [L2_ENTRIES-1:0] list_ready;
    for (genvar e = 0; e < L2_ENTRIES; ++e) begin : g_lists
        wire joins  = parked_waits && (parked_ent == L2_ENTW'(e));
        wire leaves = again_go && (again_ent == L2_ENTW'(e));
        always @(posedge clk) begin
            if (joins) begin
                list_tail[e] <= write_place;
            end
            if (joins && (~list_some[e] || (leaves && again_last))) begin
                list_head[e] <= parked_link;
            end else if (leaves) begin
                list_head[e] <= next_link;
            end
            if (reset) begin
                list_some[e] <= 1'b0;
            end else begin
                list_some[e] <= joins || (list_some[e] && ~(leaves && again_last));
            end
        end
        // One that has just sent a request shows its next one a cycle later.
        assign list_ready[e] = list_some[e] && ~(| (list_head[e].info.smask & ent_coming[e])) && ~leaves;
    end

    always @(posedge clk) begin
        late       <= parked_waits && list_some[parked_ent] && ~reset;
        late_place <= list_tail[parked_ent];
        late_link  <= parked_link;
        if (late) begin
            links[late_place] <= late_link;
        end
    end

    // the entry whose first waiting request goes next

    reg  [L2_ENTW-1:0]    again_turn;
    wire                  pick_valid;
    wire [L2_ENTRIES-1:0] pick_onehot;
    wire [L2_ENTW-1:0]    pick_index;
    link_t                pick_link;

    VX_l2_pick #(
        .N (L2_ENTRIES)
    ) again_pick (
        .requests (list_ready),
        .first    (again_turn),
        .valid    (pick_valid),
        .onehot   (pick_onehot),
        .index    (pick_index)
    );

    VX_onehot_mux #(
        .DATAW ($bits(link_t)),
        .N     (L2_ENTRIES)
    ) again_mux (
        .data_in  (list_head),
        .sel_in   (pick_onehot),
        .data_out (pick_link)
    );

    always @(posedge clk) begin
        if (~again_valid || again_go) begin
            again_valid  <= pick_valid;
            again_ent    <= pick_index;
            again_record <= pick_link.record;
            again_info   <= pick_link.info;
            if (pick_valid) begin
                again_turn <= pick_index + L2_ENTW'(1);
            end
        end
        if (reset) begin
            again_valid <= 1'b0;
            again_turn  <= '0;
        end
    end
    `STATIC_ASSERT(`IS_POW2(L2_ENTRIES), ("invalid parameter"))

    ///////////////////////////////////////////////////////////////////////////
    // Counters

    reg         back_ent, back_line, back_fetch;    // set aside in vain
    reg [S-1:0] back_bank;

    assign ents_n    = ents_r - ENTSW'(back_ent) - ENTSW'(ent_freed);
    assign lines_n   = lines_r - LINESW'(back_line) - LINESW'(victim_sent);
    assign fetches_n = fetches_r - FETCHESW'(back_fetch) - FETCHESW'(fetch_sent);
    assign looks_n   = looks_r - LOOKSW'(parked_look);
    for (genvar b = 0; b < 2; ++b) begin : g_recs_n
        assign recs_n[b] = recs_r[b] - RECSW'(parked_look) + RECSW'(rec_writes[b]) - RECSW'(rec_reads[b]);
    end

    wire [S-1:0] bank_take = ({S{fill_go || again_go}} & in_smask) | {S{walk_go || look_go}};
    for (genvar s = 0; s < S; ++s) begin : g_bank_count
        wire [BANKSW-1:0] left = banks_r[s] - BANKSW'(back_bank[s]);
        always @(posedge clk) begin
            if (reset) begin
                banks_r[s]   <= '0;
                bank_full[s] <= 1'b0;
            end else if (bank_take[s] == access_done[s]) begin
                banks_r[s]   <= left;
                bank_full[s] <= (left == BANKSW'(L2_BANK_QUEUE));
            end else if (bank_take[s]) begin
                banks_r[s]   <= left + BANKSW'(1);
                bank_full[s] <= (left == BANKSW'(L2_BANK_QUEUE-1));
            end else begin
                banks_r[s]   <= left - BANKSW'(1);
                bank_full[s] <= 1'b0;
            end
        end
    end

    always @(posedge clk) begin
        back_ent   <= look && ~out_new;
        back_line  <= (look || walk) && ~out_evict;
        back_fetch <= look && ~fetch_push;
        back_bank  <= {S{out_valid}} & ({S{look || walk}} | out_smask) & {S{~marks}} & ~access_push;

        ents_r    <= look_go ? (ents_n + ENTSW'(1)) : ents_n;
        lines_r   <= (look_go || walk_go) ? (lines_n + LINESW'(1)) : lines_n;
        fetches_r <= look_go ? (fetches_n + FETCHESW'(1)) : fetches_n;
        looks_r   <= look_go ? (looks_n + LOOKSW'(1)) : looks_n;
        recs_r[0] <= look_go ? (recs_n[0] + RECSW'(1)) : recs_n[0];
        recs_r[1] <= look_go ? (recs_n[1] + RECSW'(1)) : recs_n[1];

        no_entry  <= look_go ? (ents_n == ENTSW'(L2_ENTRIES-1)) : (ents_n == ENTSW'(L2_ENTRIES));
        no_line   <= (look_go || walk_go) ? (lines_n == LINESW'(L2_LINES-1)) : (lines_n == LINESW'(L2_LINES));
        no_fetch  <= look_go ? (fetches_n == FETCHESW'(L2_FETCHES-1)) : (fetches_n == FETCHESW'(L2_FETCHES));
        no_record <= look_go ? ((recs_n[0] == RECSW'(HALF-1)) || (recs_n[1] == RECSW'(HALF-1)))
                             : ((recs_n[0] == RECSW'(HALF)) || (recs_n[1] == RECSW'(HALF)));

        if (reset) begin
            back_ent   <= 1'b0;
            back_line  <= 1'b0;
            back_fetch <= 1'b0;
            back_bank  <= '0;
            ents_r     <= '0;
            recs_r     <= '0;
            lines_r    <= '0;
            fetches_r  <= '0;
            looks_r    <= '0;
            no_entry   <= 1'b0;
            no_line    <= 1'b0;
            no_fetch   <= 1'b0;
            no_record  <= 1'b0;
        end
    end

    assign drained = (ents_r == '0);
    assign walked  = walk_end && (lines_r == '0);

endmodule
