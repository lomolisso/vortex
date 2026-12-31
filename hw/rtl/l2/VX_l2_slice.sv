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

// One slice of the L2, the home of a share of the lines of its partition.
// Requests come as packets from this partition's crossbars and from the
// partition link, and their replies leave the same two ways; `lrsp` are replies
// of other partitions that only change over to the crossbars here. Memory is
// asked in the same packet format.
//
// Lines are spread over lanes, each a tag bank with its own queues and misses;
// lanes share the data banks of their group. sim/simx/mem/l2_slice.cpp is this
// design in C++, cycle for cycle.
module VX_l2_slice import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*; (
    input  wire                 clk,
    input  wire                 reset,
    input  noc_node_t           self,

    input  wire [1:0]           req_valid,
    input  wire [1:0]           req_head,
    input  wire [1:0]           req_tail,
    input  noc_req_flit_t [1:0] req,
    output wire [1:0]           req_ready,

    output wire [1:0]           rsp_valid,
    output wire [1:0]           rsp_head,
    output wire [1:0]           rsp_tail,
    output noc_rsp_flit_t [1:0] rsp,
    input  wire [1:0]           rsp_ready,

    output wire                 fwd_valid,
    output wire                 fwd_head,
    output wire                 fwd_tail,
    output noc_req_flit_t       fwd,
    input  wire                 fwd_ready,

    input  wire                 lrsp_valid,
    input  wire                 lrsp_head,
    input  wire                 lrsp_tail,
    input  noc_rsp_flit_t       lrsp,
    output wire                 lrsp_ready,

    output wire                 mem_req_valid,
    output wire                 mem_req_head,
    output wire                 mem_req_tail,
    output l2_mem_req_t         mem_req,
    input  wire                 mem_req_ready,

    input  wire                 mem_rsp_valid,
    input  l2_mem_rsp_t         mem_rsp,
    output wire                 mem_rsp_ready

`ifdef PERF_ENABLE
    ,
    output l2_perf_t            perf
`endif
`ifdef SIMULATION
    ,
    output l2_commit_t [L2_LANES-1:0] commit
`endif
);
    localparam N = L2_LANES;
    localparam B = L2_BANKS;
    localparam S = NOC_SECTORS;

    // Modules that do not exist: such a slice fails in the widths of its tables
    // too, but nobody would find the setting from there.
    if (L2_GROUPS > N) begin : g_bad_groups
        VX_l2_slice_needs_a_lane_per_data_group refused ();
    end
    if (L2_RECORDS < L2_ENTRIES) begin : g_bad_records
        VX_l2_slice_needs_a_record_per_miss_entry refused ();
    end
    if (N > 16 || L2_GROUPS > 8) begin : g_bad_size
        VX_l2_slice_has_at_most_16_lanes_and_8_groups refused ();
    end
    if (L2_RECORDS < 4) begin : g_bad_record_banks
        VX_l2_slice_needs_two_records_per_bank refused ();
    end
    `STATIC_ASSERT(!`VX_CFG_L2_SLICE_RATED || (L2_SLOTS >= `VX_CFG_L2_SLICE_HOLD), ("too few reply places for a reply per cycle"))

    // every reply here is one flit
    `UNUSED_VAR (req_head)
    `RUNTIME_ASSERT(~lrsp_valid || (lrsp_head && lrsp_tail), ("a reply of more than one flit"))
    assign rsp_head = 2'b11;
    assign rsp_tail = 2'b11;

    ///////////////////////////////////////////////////////////////////////////
    // Inputs, I/O, pushes without data, and fences

    wire                          first_side;
    noc_req_flit_t [1:0]          flit;
    wire [1:0]                    flit_tail;
    wire [1:0][NOC_LEN_WIDTH-1:0] flit_count;
    wire [1:0]                    io_valid, io_take, blank_valid, blank_take;
    wire [1:0]                    fence_valid, fence_all_room, fence_lane_room, fence_take, fence_mark, fence_look;
    wire [L2_FENCEW-1:0]          fence_mark_id;
    wire [N-1:0][1:0]             lane_push, lane_room;
    l2_req_t [1:0]                lane_data;
    wire [N-1:0][1:0]             oper_want, oper_grant;
    wire [1:0][NOC_SECTOR_SIZE+NOC_SECTOR_BITS-1:0] oper_wdata;
    wire [N-1:0][1:0][L2_OPERW-1:0] oper_wplace;
    l2_count_t [1:0]              event_count;

    VX_l2_inputs inputs (
        .clk             (clk),
        .reset           (reset),
        .self            (self),
        .req_valid       (req_valid),
        .req_tail        (req_tail),
        .req             (req),
        .req_ready       (req_ready),
        .fwd_valid       (fwd_valid),
        .fwd_head        (fwd_head),
        .fwd_tail        (fwd_tail),
        .fwd             (fwd),
        .fwd_ready       (fwd_ready),
        .first_side      (first_side),
        .flit            (flit),
        .tail            (flit_tail),
        .count           (flit_count),
        .io_valid        (io_valid),
        .io_take         (io_take),
        .blank_valid     (blank_valid),
        .blank_take      (blank_take),
        .fence_valid     (fence_valid),
        .fence_all_room  (fence_all_room),
        .fence_lane_room (fence_lane_room),
        .fence_take      (fence_take),
        .fence_mark      (fence_mark),
        .fence_mark_id   (fence_mark_id),
        .fence_look      (fence_look),
        .lane_push       (lane_push),
        .lane_data       (lane_data),
        .lane_room       (lane_room),
        .oper_want       (oper_want),
        .oper_data       (oper_wdata),
        .oper_grant      (oper_grant),
        .oper_place      (oper_wplace),
        .event_count     (event_count)
    );

    wire [L2_IOS-1:0]             io_busy;
    wire                          io_out_valid, io_out_take, io_rsp_valid;
    wire [L2_IOW-1:0]             io_out_index, io_read_index, io_rsp_index;
    wire [S-1:0]                  io_out_smask;
    l2_io_t                       io_read_req;
    wire [NOC_LINE_SIZE-1:0]      io_read_mask;
    wire [NOC_LINE_BITS-1:0]      io_read_data;
    l2_mem_rsp_t                  io_rsp;
    wire [1:0][L2_IOS-1:0]        io_answer_valid, io_answer_taken;
    l2_answer_t [L2_IOS-1:0]      io_answer;
    wire [L2_IOS-1:0][NOC_LINE_BITS-1:0] io_answer_data;

    VX_l2_io io (
        .clk          (clk),
        .reset        (reset),
        .self         (self),
        .first_side   (first_side),
        .valid        (io_valid),
        .flit         (flit),
        .tail         (flit_tail),
        .count        (flit_count),
        .take         (io_take),
        .busy         (io_busy),
        .out_valid    (io_out_valid),
        .out_index    (io_out_index),
        .out_smask    (io_out_smask),
        .out_take     (io_out_take),
        .read_index   (io_read_index),
        .read_req     (io_read_req),
        .read_mask    (io_read_mask),
        .read_data    (io_read_data),
        .rsp_valid    (io_rsp_valid),
        .rsp_index    (io_rsp_index),
        .rsp          (io_rsp),
        .answer_valid (io_answer_valid),
        .answer       (io_answer),
        .data         (io_answer_data),
        .answer_taken (io_answer_taken)
    );

    wire [1:0][L2_BLANKS-1:0]     blank_answer_valid, blank_answer_taken;
    l2_blank_t [L2_BLANKS-1:0]    blank_answer;

    VX_l2_blank blank (
        .clk          (clk),
        .reset        (reset),
        .self         (self),
        .first_side   (first_side),
        .valid        (blank_valid),
        .flit         (flit),
        .tail         (flit_tail),
        .take         (blank_take),
        .answer_valid (blank_answer_valid),
        .answer       (blank_answer),
        .answer_taken (blank_answer_taken)
    );

    wire [N-1:0]                  mark_valid, coherent, drained, walked;
    wire [N-1:0][L2_FENCEW-1:0]   mark_id;
    wire                          flush_start, flush_stop, flush_walk, all_acked;
    wire [1:0][L2_FENCES-1:0]     fence_answer_valid, fence_answer_taken;
    l2_answer_t [L2_FENCES-1:0]   fence_answer;

    VX_l2_fence fence (
        .clk          (clk),
        .reset        (reset),
        .self         (self),
        .first_side   (first_side),
        .valid        (fence_valid),
        .flit         (flit),
        .all_room     (fence_all_room),
        .lane_room    (fence_lane_room),
        .take         (fence_take),
        .mark         (fence_mark),
        .mark_id      (fence_mark_id),
        .look         (fence_look),
        .passes       (mark_valid),
        .pass_id      (mark_id),
        .coherent     (coherent),
        .io_busy      (io_busy),
        .flush_start  (flush_start),
        .flush_stop   (flush_stop),
        .flush_walk   (flush_walk),
        .drained      (drained),
        .walked       (walked),
        .all_acked    (all_acked),
        .answer_valid (fence_answer_valid),
        .answer       (fence_answer),
        .answer_taken (fence_answer_taken)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Lanes with their operands

    wire [1:0][N-1:0]               place_valid, place_take;
    wire [1:0][N-1:0][L2_SLOTW-1:0] place_index;
    l2_arm_t [N-1:0]                arm;
    l2_place_t [N-1:0]              drop;
    wire [N-1:0][S-1:0]             access_push, access_done;
    l2_access_t [N-1:0][S-1:0]      access_data;
    wire [N-1:0]                    fill_valid, fill_take, fetch_push, fetch_sent, victim_push, victim_sent;
    wire [N-1:0][L2_ENTW-1:0]       fill_ent;
    wire [N-1:0][S-1:0]             fill_smask, victim_smask;
    wire [N-1:0][L2_BEATW-1:0]      fill_beat;
    l2_fetch_t [N-1:0]              fetch_data;
    wire [N-1:0][NOC_ADDR_WIDTH-1:0] victim_addr;
    wire [N-1:0]                    oper_read;
    wire [N-1:0][L2_OPERW-1:0]      oper_place;
    wire [N-1:0][NOC_SECTOR_SIZE-1:0] oper_bytes;
    wire [N-1:0][NOC_SECTOR_BITS-1:0] oper_data;

    l2_commit_t [N-1:0]             commits;
    wire [N-1:0][L2_WAITS-1:0]      event_wait;
    wire [N-1:0]                    event_hit, event_miss, tag_reads, tag_writes;
    wire [N-1:0][1:0]               oper_reads, oper_writes, record_reads, record_writes;

    for (genvar l = 0; l < N; ++l) begin : g_lanes
        VX_l2_lane lane (
            .clk           (clk),
            .reset         (reset),
            `UNUSED_PIN    (ready),
            .req_push      (lane_push[l]),
            .req_data      (lane_data),
            .req_room      (lane_room[l]),
            .mark_valid    (mark_valid[l]),
            .mark_id       (mark_id[l]),
            .fence_ready   (coherent[l]),
            .flush_start   (flush_start),
            .flush_stop    (flush_stop),
            .flush_walk    (flush_walk),
            .drained       (drained[l]),
            .walked        (walked[l]),
            .fill_valid    (fill_valid[l]),
            .fill_ent      (fill_ent[l]),
            .fill_smask    (fill_smask[l]),
            .fill_beat     (fill_beat[l]),
            .fill_take     (fill_take[l]),
            .slot_valid    ({place_valid[1][l], place_valid[0][l]}),
            .slot_index    ({place_index[1][l], place_index[0][l]}),
            .slot_take     ({place_take[1][l], place_take[0][l]}),
            .arm           (arm[l]),
            .drop          (drop[l]),
            .access_push   (access_push[l]),
            .access_data   (access_data[l]),
            .access_done   (access_done[l]),
            .fetch_push    (fetch_push[l]),
            .fetch_data    (fetch_data[l]),
            .fetch_sent    (fetch_sent[l]),
            .victim_push   (victim_push[l]),
            .victim_smask  (victim_smask[l]),
            .victim_addr   (victim_addr[l]),
            .victim_sent   (victim_sent[l]),
            .commit        (commits[l]),
            .event_wait    (event_wait[l]),
            .event_hit     (event_hit[l]),
            .event_miss    (event_miss[l]),
            .tag_read      (tag_reads[l]),
            .tag_write     (tag_writes[l]),
            .record_reads  (record_reads[l]),
            .record_writes (record_writes[l])
        );

        VX_l2_operands operands (
            .clk        (clk),
            .reset      (reset),
            .want       (oper_want[l]),
            .wdata      (oper_wdata),
            .grant      (oper_grant[l]),
            .place      (oper_wplace[l]),
            .read       (oper_read[l]),
            .read_place (oper_place[l]),
            .rdata      ({oper_bytes[l], oper_data[l]}),
            .ram_reads  (oper_reads[l]),
            .ram_writes (oper_writes[l])
        );
    end

    ///////////////////////////////////////////////////////////////////////////
    // Data

    wire [B-1:0]                  beat_read, line_write;
    wire [B-1:0][L2_LANEW-1:0]    beat_lane, line_lane;
    wire [B-1:0][L2_BEATW-1:0]    beat_index;
    wire [B-1:0][L2_LINEW-1:0]    line_index;
    wire [B-1:0][NOC_SECTOR_BITS-1:0] beat_data, bank_rdata;
    l2_place_t [B-1:0]            slot_done, slot_write;
    l2_place_t                    ret_done, ret_write;
    wire [L2_SECTW-1:0]           ret_done_sector, ret_sector;
    wire [NOC_SECTOR_BITS-1:0]    ret_data;
    l2_place_t [N-1:0]            recv_write;
    noc_push_t [N-1:0]            recv_data;
    wire [B-1:0]                  data_reads, data_writes;

    VX_l2_banks banks (
        .clk             (clk),
        .reset           (reset),
        .push            (access_push),
        .data_in         (access_data),
        .done            (access_done),
        .oper_read       (oper_read),
        .oper_place      (oper_place),
        .oper_bytes      (oper_bytes),
        .oper_data       (oper_data),
        .beat_read       (beat_read),
        .beat_lane       (beat_lane),
        .beat_index      (beat_index),
        .beat_data       (beat_data),
        .rdata           (bank_rdata),
        .line_write      (line_write),
        .line_lane       (line_lane),
        .line_index      (line_index),
        .slot_done       (slot_done),
        .slot_write      (slot_write),
        .ret_done        (ret_done),
        .ret_done_sector (ret_done_sector),
        .ret_write       (ret_write),
        .ret_sector      (ret_sector),
        .ret_data        (ret_data),
        .recv_write      (recv_write),
        .recv_data       (recv_data),
        .ram_reads       (data_reads),
        .ram_writes      (data_writes)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Replies

    wire [1:0] lrsp_readies;
    assign lrsp_ready = lrsp_readies[L2_XBAR];
    `UNUSED_VAR (lrsp_readies[L2_LINK])

    for (genvar o = 0; o < 2; ++o) begin : g_replies
        VX_l2_reply #(
            .OUT (o)
        ) reply (
            .clk             (clk),
            .reset           (reset),
            .place_valid     (place_valid[o]),
            .place_index     (place_index[o]),
            .place_take      (place_take[o]),
            .drop            (drop),
            .arm             (arm),
            .recv_write      (recv_write),
            .recv_data       (recv_data),
            .done            (slot_done),
            .write           (slot_write),
            .wdata           (bank_rdata),
            .ret_done        (ret_done),
            .ret_done_sector (ret_done_sector),
            .ret_write       (ret_write),
            .ret_sector      (ret_sector),
            .ret_data        (ret_data),
            .io_valid        (io_answer_valid[o]),
            .io_answer       (io_answer),
            .io_data         (io_answer_data),
            .io_taken        (io_answer_taken[o]),
            .fence_valid     (fence_answer_valid[o]),
            .fence_answer    (fence_answer),
            .fence_taken     (fence_answer_taken[o]),
            .blank_valid     (blank_answer_valid[o]),
            .blank           (blank_answer),
            .blank_taken     (blank_answer_taken[o]),
            .lrsp_valid      (lrsp_valid && (o == L2_XBAR)),
            .lrsp            (lrsp),
            .lrsp_ready      (lrsp_readies[o]),
            .rsp_valid       (rsp_valid[o]),
            .rsp             (rsp[o]),
            .rsp_ready       (rsp_ready[o])
        );
    end

    ///////////////////////////////////////////////////////////////////////////
    // Memory

    wire                     mem_read, mem_write;
    wire [NOC_LEN_WIDTH-1:0] mem_read_sectors, mem_write_sectors;

    VX_l2_mem mem (
        .clk                 (clk),
        .reset               (reset),
        .self                (self),
        .fetch_push          (fetch_push),
        .fetch_data          (fetch_data),
        .fetch_sent          (fetch_sent),
        .victim_push         (victim_push),
        .victim_smask        (victim_smask),
        .victim_addr         (victim_addr),
        .victim_sent         (victim_sent),
        .line_write          (line_write),
        .line_lane           (line_lane),
        .line_index          (line_index),
        .line_data           (bank_rdata),
        .all_acked           (all_acked),
        .fill_valid          (fill_valid),
        .fill_ent            (fill_ent),
        .fill_smask          (fill_smask),
        .fill_beat           (fill_beat),
        .fill_take           (fill_take),
        .beat_read           (beat_read),
        .beat_lane           (beat_lane),
        .beat_index          (beat_index),
        .beat_data           (beat_data),
        .io_valid            (io_out_valid),
        .io_take             (io_out_take),
        .io_index            (io_out_index),
        .io_read             (io_read_index),
        .io_req              (io_read_req),
        .io_mask             (io_read_mask),
        .io_data             (io_read_data),
        .io_smask            (io_out_smask),
        .io_rsp_valid        (io_rsp_valid),
        .io_rsp_index        (io_rsp_index),
        .io_rsp              (io_rsp),
        .mem_req_valid       (mem_req_valid),
        .mem_req_head        (mem_req_head),
        .mem_req_tail        (mem_req_tail),
        .mem_req             (mem_req),
        .mem_req_ready       (mem_req_ready),
        .mem_rsp_valid       (mem_rsp_valid),
        .mem_rsp             (mem_rsp),
        .mem_rsp_ready       (mem_rsp_ready),
        .event_read          (mem_read),
        .event_write         (mem_write),
        .event_read_sectors  (mem_read_sectors),
        .event_write_sectors (mem_write_sectors)
    );

    ///////////////////////////////////////////////////////////////////////////

`ifdef PERF_ENABLE
    VX_l2_perf counters (
        .clk               (clk),
        .reset             (reset),
        .waits             (event_wait),
        .hits              (event_hit),
        .misses            (event_miss),
        .tag_reads         (tag_reads),
        .tag_writes        (tag_writes),
        .data_reads        (data_reads),
        .data_writes       (data_writes),
        .oper_reads        (oper_reads),
        .oper_writes       (oper_writes),
        .record_reads      (record_reads),
        .record_writes     (record_writes),
        .requests          (event_count),
        .fwd_flit          (fwd_valid && fwd_ready),
        .mem_read          (mem_read),
        .mem_write         (mem_write),
        .mem_read_sectors  (mem_read_sectors),
        .mem_write_sectors (mem_write_sectors),
        .perf              (perf)
    );
`else
    `UNUSED_VAR ({event_wait, event_hit, event_miss, tag_reads, tag_writes, data_reads, data_writes})
    `UNUSED_VAR ({oper_reads, oper_writes, record_reads, record_writes, event_count})
    `UNUSED_VAR ({mem_read, mem_write, mem_read_sectors, mem_write_sectors})
`endif

`ifdef SIMULATION
    assign commit = commits;
`else
    `UNUSED_VAR (commits)
`endif

endmodule
