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

// The memory side of a slice: what the lanes ask for, the victims they give
// back, and I/O, through one port; and the sectors that come from memory. A
// fetch waits while its line is still among the victims of its lane, so that
// memory sees the write first. Requests and replies of the port are packets
// with this slice as their requester, which name their kind and their place in
// the tag.
module VX_l2_mem import VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter N = L2_LANES,
    parameter B = L2_BANKS,
    parameter S = NOC_SECTORS
) (
    input  wire                             clk,
    input  wire                             reset,
    input  noc_node_t                       self,

    input  wire [N-1:0]                     fetch_push,
    input  l2_fetch_t [N-1:0]               fetch_data,
    output wire [N-1:0]                     fetch_sent,

    // victims: sectors first, a cycle later the address, then the data
    input  wire [N-1:0]                     victim_push,
    input  wire [N-1:0][S-1:0]              victim_smask,
    input  wire [N-1:0][NOC_ADDR_WIDTH-1:0] victim_addr,
    output wire [N-1:0]                     victim_sent,
    input  wire [B-1:0]                     line_write,
    input  wire [B-1:0][L2_LANEW-1:0]       line_lane,
    input  wire [B-1:0][L2_LINEW-1:0]       line_index,
    input  wire [B-1:0][NOC_SECTOR_BITS-1:0] line_data,
    output wire                             all_acked,      // memory has all victims

    output wire [N-1:0]                     fill_valid,
    output wire [N-1:0][L2_ENTW-1:0]        fill_ent,
    output wire [N-1:0][S-1:0]              fill_smask,
    output wire [N-1:0][L2_BEATW-1:0]       fill_beat,
    input  wire [N-1:0]                     fill_take,
    input  wire [B-1:0]                     beat_read,
    input  wire [B-1:0][L2_LANEW-1:0]       beat_lane,
    input  wire [B-1:0][L2_BEATW-1:0]       beat_index,
    output wire [B-1:0][NOC_SECTOR_BITS-1:0] beat_data,

    // I/O, in order
    input  wire                             io_valid,
    output wire                             io_take,
    input  wire [L2_IOW-1:0]                io_index,       // the next one
    output wire [L2_IOW-1:0]                io_read,        // the one that is being sent
    input  l2_io_t                          io_req,         // that one
    input  wire [NOC_LINE_SIZE-1:0]         io_mask,
    input  wire [NOC_LINE_BITS-1:0]         io_data,
    input  wire [S-1:0]                     io_smask,       // of the next one
    output wire                             io_rsp_valid,
    output wire [L2_IOW-1:0]                io_rsp_index,
    output l2_mem_rsp_t                     io_rsp,

    output wire                             mem_req_valid,
    output wire                             mem_req_head,
    output wire                             mem_req_tail,
    output l2_mem_req_t                     mem_req,
    input  wire                             mem_req_ready,

    input  wire                             mem_rsp_valid,
    input  l2_mem_rsp_t                     mem_rsp,
    output wire                             mem_rsp_ready,

    // of the requests that enter the port register
    output wire                             event_read,
    output wire                             event_write,
    output wire [NOC_LEN_WIDTH-1:0]         event_read_sectors,
    output wire [NOC_LEN_WIDTH-1:0]         event_write_sectors
);
    localparam MS     = L2_MEM_SECTORS;
    localparam BLOCKS = S / MS;
    localparam LB     = L2_LANE_BITS;
    localparam UNACKW = `CLOG2(L2_UNACKED + 1);

    `STATIC_ASSERT(2 + LB + L2_ENTW <= NOC_TAG_WIDTH, ("the tag is too narrow"))
    `STATIC_ASSERT(MS >= 1 && MS * BLOCKS == S, ("invalid parameter"))

    // the sectors of the lowest block that is touched
    function automatic logic [S-1:0] lowest_block(input logic [S-1:0] smask);
        logic [S-1:0] out;
        out = '0;
        for (integer b = BLOCKS-1; b >= 0; --b) begin
            if (| smask[b*MS +: MS]) begin
                out = '0;
                out[b*MS +: MS] = smask[b*MS +: MS];
            end
        end
        return out;
    endfunction

    ///////////////////////////////////////////////////////////////////////////
    // Fetches and victims of the lanes

    localparam LCNTW = `CLOG2(L2_LINES + 1);
    localparam FCNTW = `CLOG2(L2_FETCHES + 1);

    typedef struct packed {
        logic                       valid;
        logic                       head;
        l2_mem_e                    what;
        logic [L2_LANEW-1:0]        lane;
        logic [S-1:0]               rest;   // sectors not sent yet
        l2_fetch_t                  fetch;
        logic [L2_IOW-1:0]          io;
    } pick_t;

    pick_t pick;
    wire   load;                            // the pick goes, or a block of it
    wire   ends;

    wire [N-1:0]                fetch_ok, victim_ok;
    l2_fetch_t [N-1:0]          fetch_heads;
    wire [N-1:0][S-1:0]         victim_smasks;
    wire [N-1:0][NOC_ADDR_WIDTH-1:0] line_addrs;    // of the lines that go now
    wire [N-1:0][S-1:0]         line_smasks;
    wire [N-1:0][NOC_LINE_BITS-1:0]  line_datas;

    for (genvar l = 0; l < N; ++l) begin : g_lanes
        wire [FCNTW-1:0] fetches;
        VX_l2_queue #(
            .DATAW ($bits(l2_fetch_t)),
            .DEPTH (L2_FETCHES)
        ) fetch_queue (
            .clk     (clk),
            .reset   (reset),
            .push    (fetch_push[l]),
            .pop     (fetch_sent[l]),
            .data_in (fetch_data[l]),
            .heads   (fetch_heads[l]),
            .size    (fetches)
        );

        reg [L2_LINES-1:0]                     valid;
        reg [L2_LINES-1:0][NOC_ADDR_WIDTH-1:0] addr;
        reg [L2_LINES-1:0][S-1:0]              smask, left;
        reg [L2_LINES-1:0][S-1:0][NOC_SECTOR_BITS-1:0] data;
        reg [L2_LINEW-1:0] line_in, line_out;
        reg [LCNTW-1:0]    lines;
        reg                line_new;        // its address comes now
        reg [L2_LINEW-1:0] line_last;

        wire sent = victim_sent[l];
        wire [L2_LINEW-1:0] out_n = (line_out == L2_LINEW'(L2_LINES-1)) ? '0 : (line_out + L2_LINEW'(1));
        wire [L2_LINEW-1:0] next  = sent ? out_n : line_out;

        always @(posedge clk) begin
            if (victim_push[l]) begin
                line_in <= (line_in == L2_LINEW'(L2_LINES-1)) ? '0 : (line_in + L2_LINEW'(1));
            end
            line_out  <= next;
            line_last <= line_in;
            line_new  <= victim_push[l] && ~reset;
            lines     <= lines + LCNTW'(victim_push[l]) - LCNTW'(sent);
            if (reset) begin
                line_in  <= '0;
                line_out <= '0;
                lines    <= '0;
            end
        end
        `RUNTIME_ASSERT(~victim_push[l] || (32'(lines) < L2_LINES), ("no place for a victim"))

        wire [L2_LINES-1:0] leaving;
        for (genvar v = 0; v < L2_LINES; ++v) begin : g_lines
            wire goes = sent && (line_out == L2_LINEW'(v));
            wire [S-1:0] writes;
            wire [S-1:0][NOC_SECTOR_BITS-1:0] wdata;
            for (genvar s = 0; s < S; ++s) begin : g_sectors
                localparam BANK = (l % L2_GROUPS) * S + s;
                assign writes[s] = line_write[BANK] && (line_lane[BANK] == L2_LANEW'(l)) && (line_index[BANK] == L2_LINEW'(v));
                assign wdata[s]  = line_data[BANK];
            end
            always @(posedge clk) begin
                if (victim_push[l] && (line_in == L2_LINEW'(v))) begin
                    valid[v] <= 1'b1;
                    smask[v] <= victim_smask[l];
                    left[v]  <= victim_smask[l];
                end else begin
                    left[v]  <= left[v] & ~writes;
                    if (goes) begin
                        valid[v] <= 1'b0;
                    end
                end
                if (line_new && (line_last == L2_LINEW'(v))) begin
                    addr[v] <= victim_addr[l];
                end
                for (integer s = 0; s < S; ++s) begin
                    if (writes[s]) begin
                        data[v][s] <= wdata[s];
                    end
                end
                if (reset) begin
                    valid[v] <= 1'b0;
                end
            end
            assign leaving[v] = valid[v] && ~goes && (addr[v] == fetch_heads[l].addr);
        end

        assign victim_ok[l]     = valid[next] && ~(sent && (L2_LINES == 1)) && (left[next] == '0);
        assign victim_smasks[l] = smask[next];
        assign fetch_ok[l]      = (fetches != '0) && ~line_new && ~(| leaving);
        assign line_addrs[l]    = addr[line_out];
        assign line_smasks[l]   = smask[line_out];
        assign line_datas[l]    = data[line_out];
    end

    ///////////////////////////////////////////////////////////////////////////
    // The next request: I/O first, else a fetch and a victim take turns.

    reg                 victim_turn;
    reg  [L2_LANEW-1:0] mem_turn;
    wire                fetch_any, victim_any, victim_room;
    wire [N-1:0]        fetch_one, victim_one;
    wire [L2_LANEW-1:0] fetch_lane, victim_lane;

    VX_l2_pick #(
        .N (N)
    ) fetch_pick (
        .requests (fetch_ok),
        .first    (mem_turn),
        .valid    (fetch_any),
        .onehot   (fetch_one),
        .index    (fetch_lane)
    );
    VX_l2_pick #(
        .N (N)
    ) victim_pick (
        .requests (victim_ok & {N{victim_room}}),
        .first    (mem_turn),
        .valid    (victim_any),
        .onehot   (victim_one),
        .index    (victim_lane)
    );
    `UNUSED_VAR (victim_one)

    wire empties   = ~pick.valid || (load && ends);
    wire takes_io  = empties && io_valid;
    wire goes_out  = victim_any && (~fetch_any || victim_turn);
    wire takes     = empties && ~io_valid && (fetch_any || victim_any);
    assign io_take    = takes_io;
    assign fetch_sent = fetch_one & {N{takes && ~goes_out}};

    wire [S-1:0] block = lowest_block(pick.rest);
    wire is_read;
    wire [S-1:0] rest_n = is_read ? '0 : (pick.rest & ~block);
    assign ends = (rest_n == '0);

    always @(posedge clk) begin
        if (load) begin
            pick.rest  <= rest_n;
            pick.head  <= 1'b0;
            pick.valid <= ~ends;
        end
        if (takes_io || takes) begin
            pick.valid <= 1'b1;
            pick.head  <= 1'b1;
            pick.what  <= takes_io ? L2_MEM_IO : goes_out ? L2_MEM_VICTIM : L2_MEM_FETCH;
            pick.lane  <= goes_out ? victim_lane : fetch_lane;
            pick.rest  <= takes_io ? io_smask : victim_smasks[victim_lane];
            pick.fetch <= fetch_heads[fetch_lane];
            pick.io    <= io_index;
        end
        if (takes) begin
            victim_turn <= ~goes_out;
            mem_turn    <= (goes_out ? victim_lane : fetch_lane) + L2_LANEW'(1);
        end
        if (reset) begin
            pick.valid  <= 1'b0;
            victim_turn <= 1'b0;
            mem_turn    <= '0;
        end
    end

    ///////////////////////////////////////////////////////////////////////////
    // The request register

    reg          valid_r, head_r, tail_r;
    l2_mem_req_t req_r, req_n;

    assign load        = pick.valid && (~valid_r || mem_req_ready);
    assign is_read     = (pick.what == L2_MEM_FETCH) || ((pick.what == L2_MEM_IO) && io_req.read);
    assign victim_sent = N'(load && ends && (pick.what == L2_MEM_VICTIM)) << pick.lane;
    assign io_read     = pick.io;

    wire [NOC_LINE_SIZE-1:0] line_mask;
    for (genvar s = 0; s < S; ++s) begin : g_line_mask
        assign line_mask[s*NOC_SECTOR_SIZE +: NOC_SECTOR_SIZE] = {NOC_SECTOR_SIZE{line_smasks[pick.lane][s]}};
    end

    wire [NOC_LINE_SIZE-1:0] mask = (pick.what == L2_MEM_IO) ? io_mask : line_mask;
    wire [NOC_LINE_BITS-1:0] data = (pick.what == L2_MEM_IO) ? io_data : line_datas[pick.lane];

    always @(*) begin
        req_n = '0;
        req_n.hdr.op         = is_read ? NOC_RD : NOC_WR;
        req_n.hdr.dst.part   = self.part;
        req_n.hdr.dst.kind   = NOC_MEM;
        req_n.hdr.dst.index  = self.index;
        req_n.hdr.rqst       = self;
        req_n.hdr.ret        = self;
        req_n.hdr.home.part  = self.part;
        req_n.hdr.home.slice = self.index;
        req_n.hdr.ackw       = ~is_read;
        case (pick.what)
        L2_MEM_FETCH: begin
            req_n.hdr.tag    = NOC_TAG_WIDTH'({pick.fetch.ent, {LB{1'b0}}, L2_MEM_FETCH}) | (NOC_TAG_WIDTH'(pick.lane) << 2);
            req_n.hdr.addr   = pick.fetch.addr;
            req_n.hdr.smask  = pick.fetch.smask;
        end
        L2_MEM_VICTIM: begin
            req_n.hdr.tag    = NOC_TAG_WIDTH'({pick.lane, L2_MEM_VICTIM});
            req_n.hdr.addr   = line_addrs[pick.lane];
            req_n.hdr.smask  = line_smasks[pick.lane];
        end
        default: begin
            req_n.hdr.tag    = NOC_TAG_WIDTH'({pick.io, L2_MEM_IO});
            req_n.hdr.addr   = io_req.addr;
            req_n.hdr.smask  = io_req.smask;
        `ifdef SIMULATION
            req_n.trace      = io_req.trace;
        `endif
        end
        endcase
        for (integer b = 0; b < BLOCKS; ++b) begin
            if (| block[b*MS +: MS]) begin
                req_n.data |= data[b*L2_MEM_BYTES*8 +: L2_MEM_BYTES*8];
                for (integer s = 0; s < MS; ++s) begin
                    if (block[b*MS + s] && ~is_read) begin
                        req_n.byteen[s*NOC_SECTOR_SIZE +: NOC_SECTOR_SIZE] = mask[(b*MS + s)*NOC_SECTOR_SIZE +: NOC_SECTOR_SIZE];
                    end
                end
            end
        end
    end

    always @(posedge clk) begin
        if (load) begin
            req_r  <= req_n;
            head_r <= pick.head;
            tail_r <= ends;
        end
        if (reset) begin
            valid_r <= 1'b0;
        end else if (~valid_r || mem_req_ready) begin
            valid_r <= pick.valid;
        end
    end

    assign mem_req_valid = valid_r;
    assign mem_req_head  = head_r;
    assign mem_req_tail  = tail_r;
    assign mem_req       = req_r;

    assign event_read          = load && is_read;
    assign event_write         = load && ~is_read && ends;
    assign event_read_sectors  = event_read ? noc_sectors_of(req_n.hdr.smask) : '0;
    assign event_write_sectors = (load && ~is_read) ? noc_sectors_of(block) : '0;

    ///////////////////////////////////////////////////////////////////////////
    // From memory

    wire         rsp_valid, rsp_ready;
    l2_mem_rsp_t rsp;

    VX_elastic_buffer #(
        .DATAW   ($bits(l2_mem_rsp_t)),
        .SIZE    (2),
        .OUT_REG (1)
    ) rsp_buffer (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (mem_rsp_valid),
        .ready_in  (mem_rsp_ready),
        .data_in   (mem_rsp),
        .data_out  (rsp),
        .ready_out (rsp_ready),
        .valid_out (rsp_valid)
    );

    wire [1:0]          rsp_what = rsp.hdr.tag[1:0];
    wire [L2_LANEW-1:0] rsp_lane = (N == 1) ? '0 : rsp.hdr.tag[2 +: L2_LANEW];
    wire [L2_ENTW-1:0]  rsp_ent  = rsp.hdr.tag[2 + LB +: L2_ENTW];
    wire is_fetch  = (rsp_what == L2_MEM_FETCH);
    wire is_victim = (rsp_what == L2_MEM_VICTIM);

    wire [N-1:0] beat_room;
    assign rsp_ready    = ~is_fetch || beat_room[rsp_lane];
    assign io_rsp_valid = rsp_valid && (rsp_what == L2_MEM_IO);
    assign io_rsp_index = rsp.hdr.tag[2 +: L2_IOW];
    assign io_rsp       = rsp;

    // A sector of a beat sits where the port had it.
    wire [N-1:0][L2_BEATS-1:0][L2_MEM_BYTES*8-1:0] beats;

    for (genvar l = 0; l < N; ++l) begin : g_beats
        reg [L2_BEATS-1:0]                     valid, waits;
        reg [L2_BEATS-1:0][L2_ENTW-1:0]        ent;
        reg [L2_BEATS-1:0][S-1:0]              smask, left;
        reg [L2_BEATS-1:0][L2_MEM_BYTES*8-1:0] data_r;
        reg [L2_BEATW-1:0]                     beat_in, beat_out;

        assign beat_room[l] = ~valid[beat_in];
        wire takes_rsp = rsp_valid && is_fetch && beat_room[l] && ((N == 1) || (rsp_lane == L2_LANEW'(l)));

        for (genvar i = 0; i < L2_BEATS; ++i) begin : g_places
            wire [S-1:0] reads;
            for (genvar s = 0; s < S; ++s) begin : g_sectors
                localparam BANK = (l % L2_GROUPS) * S + s;
                assign reads[s] = beat_read[BANK] && (beat_lane[BANK] == L2_LANEW'(l)) && (beat_index[BANK] == L2_BEATW'(i));
            end
            wire enters = takes_rsp && (beat_in == L2_BEATW'(i));
            always @(posedge clk) begin
                if (enters) begin
                    ent[i]    <= rsp_ent;
                    smask[i]  <= rsp.hdr.smask;
                    left[i]   <= rsp.hdr.smask;
                    data_r[i] <= rsp.data;
                end else begin
                    left[i]   <= left[i] & ~reads;
                end
                if (reset) begin
                    valid[i] <= 1'b0;
                    waits[i] <= 1'b0;
                end else begin
                    valid[i] <= enters || (valid[i] && ~((| reads) && ((left[i] & ~reads) == '0)));
                    waits[i] <= enters || (waits[i] && ~(fill_take[l] && (beat_out == L2_BEATW'(i))));
                end
            end
        end

        always @(posedge clk) begin
            if (reset) begin
                beat_in  <= '0;
                beat_out <= '0;
            end else begin
                beat_in  <= L2_BEATW'((32'(beat_in) + 32'(takes_rsp)) % L2_BEATS);
                beat_out <= L2_BEATW'((32'(beat_out) + 32'(fill_take[l])) % L2_BEATS);
            end
        end

        assign fill_valid[l] = waits[beat_out];
        assign fill_ent[l]   = ent[beat_out];
        assign fill_smask[l] = smask[beat_out];
        assign fill_beat[l]  = beat_out;
        assign beats[l]      = data_r;
    end

    for (genvar b = 0; b < B; ++b) begin : g_beat_data
        localparam AT = (b % S) % MS;
        assign beat_data[b] = beats[beat_lane[b]][beat_index[b]][AT*NOC_SECTOR_BITS +: NOC_SECTOR_BITS];
    end

    // Victims from their pick to memory's acknowledgement

    reg [UNACKW-1:0] unacked;
    wire             acks = rsp_valid && is_victim;
    always @(posedge clk) begin
        if (reset) begin
            unacked <= '0;
        end else begin
            unacked <= unacked + UNACKW'(takes && goes_out) - UNACKW'(acks);
        end
        `ASSERT(reset || ~acks || (unacked != '0), ("memory acknowledges what was not sent"));
    end
    assign all_acked   = (unacked == '0);
    assign victim_room = (32'(unacked) < L2_UNACKED);
    `UNUSED_VAR (rsp.hdr)

endmodule
