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

// The inputs of a slice. A flit goes to the partition link if its line has its
// home elsewhere, which its header alone tells; else to the fences, to the I/O
// entries, to those of pushes without data (VX_l2_blank) or to the lane of its
// line. There the data wait as operands, and the
// packet enters the lane's queue with its last flit. The two inputs take turns
// in being served first.
module VX_l2_inputs import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter N = L2_LANES
) (
    input  wire                         clk,
    input  wire                         reset,
    input  noc_node_t                   self,

    input  wire [1:0]                   req_valid,
    input  wire [1:0]                   req_tail,
    input  noc_req_flit_t [1:0]         req,
    output wire [1:0]                   req_ready,

    output wire                         fwd_valid,
    output wire                         fwd_head,
    output wire                         fwd_tail,
    output noc_req_flit_t               fwd,
    input  wire                         fwd_ready,

    // what is at the inputs, and which one is served first
    output wire                         first_side,
    output noc_req_flit_t [1:0]         flit,
    output wire [1:0]                   tail,
    output wire [1:0][NOC_LEN_WIDTH-1:0] count,         // flits of the packet before this one

    output wire [1:0]                   io_valid,
    input  wire [1:0]                   io_take,

    output wire [1:0]                   blank_valid,
    input  wire [1:0]                   blank_take,

    output wire [1:0]                   fence_valid,
    output wire [1:0]                   fence_all_room,
    output wire [1:0]                   fence_lane_room,
    input  wire [1:0]                   fence_take,
    input  wire [1:0]                   fence_mark,
    input  wire [L2_FENCEW-1:0]         fence_mark_id,
    input  wire [1:0]                   fence_look,

    // requests, by lane and input
    output wire [N-1:0][1:0]            lane_push,
    output l2_req_t [1:0]               lane_data,
    input  wire [N-1:0][1:0]            lane_room,

    // operands, by lane and in the order of service
    output wire [N-1:0][1:0]            oper_want,
    output wire [1:0][NOC_SECTOR_SIZE+NOC_SECTOR_BITS-1:0] oper_data,
    input  wire [N-1:0][1:0]            oper_grant,
    input  wire [N-1:0][1:0][L2_OPERW-1:0] oper_place,

    output l2_count_t [1:0]             event_count
);
    localparam S = NOC_SECTORS;

    // What a header says about the way through the slice. It is worked out in
    // front of the input register: behind it the lane decides on room, operand
    // places and queue in one cycle.
    typedef struct packed {
        logic                leaves;    // to the partition link; else one of
        logic                fence;
        logic                io;
        logic                blank;
        logic                look;      // to its lane
        logic                payload;
        logic                masked;    // the first flit is the byte mask
        logic                operand;   // the others are operands
        logic [L2_LANEW-1:0] lane;
        logic [L2_SETW-1:0]  set;
    } way_t;

    function automatic logic is_at(input noc_req_op_e op);
        return (op == NOC_AT) || (op == NOC_AT_RET);
    endfunction

    wire [1:0] valid, take, leaves, forwards, sends;

    reg turn;
    always @(posedge clk) begin
        if (reset) begin
            turn <= 1'b0;
        end else begin
            turn <= ~turn;
        end
    end
    assign first_side = turn;

    wire [1:0][NOC_SECTOR_SIZE+NOC_SECTOR_BITS-1:0] operands;
    assign oper_data[0] = operands[turn];
    assign oper_data[1] = operands[~turn];

    wire [1:0]               wants;
    wire [1:0][L2_LANEW-1:0] lane;
    for (genvar l = 0; l < N; ++l) begin : g_wants
        assign oper_want[l][0] = wants[turn]  && (lane[turn] == L2_LANEW'(l));
        assign oper_want[l][1] = wants[~turn] && (lane[~turn] == L2_LANEW'(l));
        for (genvar i = 0; i < 2; ++i) begin : g_push
            assign lane_push[l][i] = fence_mark[i] || (sends[i] && (lane[i] == L2_LANEW'(l)));
        end
    end

    for (genvar i = 0; i < 2; ++i) begin : g_sides
        way_t way_n, way;

        VX_hash_l2_set #(
            .LANES      (N),
            .SETS       (L2_SETS),
            .LINE_WIDTH (NOC_ADDR_WIDTH)
        ) hash_l2_set (
            .line (req[i].hdr.addr),
            .lane (way_n.lane),
            .set  (way_n.set)
        );

        noc_node_t next_stop;
        VX_noc_route route (
            .self  (self),
            .home  (req[i].hdr.home),
            .dst   (next_stop),
            .leave (way_n.leaves)
        );

        noc_req_op_e op_n;
        assign op_n = req[i].hdr.op;
        wire [S-1:0] smask_n = req[i].hdr.smask;
        assign way_n.fence   = ~way_n.leaves && ((op_n == NOC_FENCE) || (op_n == NOC_INV) || (op_n == NOC_FLUSH));
        noc_push_t push_n;
        assign push_n = req[i].data[$bits(noc_push_t)-1:0];
        `UNUSED_VAR (push_n)
        assign way_n.blank   = ~way_n.leaves && (op_n == NOC_RD_PUSH) && push_n.ux.xform.fill;
        assign way_n.io      = ~way_n.leaves && ~way_n.fence && ~way_n.blank && (smask_n != '0) && noc_is_io({req[i].hdr.addr, noc_kth_sector(smask_n, '0), {NOC_BYTE_WIDTH{1'b0}}});
        assign way_n.look    = ~way_n.leaves && ~way_n.fence && ~way_n.blank && ~way_n.io;
        assign way_n.payload = noc_has_payload(op_n) && (smask_n != '0);
        assign way_n.masked  = way_n.payload && noc_has_mask_flit(op_n, req[i].hdr.bytes);
        // The receivers of a push wait as its operand.
        assign way_n.operand = (op_n == NOC_RD_PUSH)
                            || (way_n.payload && ~(is_at(op_n) && (req[i].hdr.aux.aop == 5'(AMO_OP_LR))));

        // A flit that stays has this slice as its next stop.
        noc_req_flit_t flit_n;
        always @(*) begin
            flit_n         = req[i];
            flit_n.hdr.dst = next_stop;
        end

        VX_elastic_buffer #(
            .DATAW   (1 + $bits(way_t) + $bits(noc_req_flit_t)),
            .SIZE    (2),
            .OUT_REG (1)
        ) in_buffer (
            .clk       (clk),
            .reset     (reset),
            .valid_in  (req_valid[i]),
            .ready_in  (req_ready[i]),
            .data_in   ({req_tail[i], way_n, flit_n}),
            .data_out  ({tail[i], way, flit[i]}),
            .ready_out (take[i]),
            .valid_out (valid[i])
        );

        noc_req_hdr_t hdr;
        assign hdr = flit[i].hdr;

        assign lane[i]        = way.lane;
        assign leaves[i]      = way.leaves;
        assign fence_valid[i] = valid[i] && way.fence;
        assign io_valid[i]    = valid[i] && way.io;
        assign blank_valid[i] = valid[i] && way.blank;

        wire keep;
        VX_l2_alloc alloc (
            .self (self),
            .home (hdr.home),
            .hint (hdr.hint),
            .keep (keep)
        );

        ///////////////////////////////////////////////////////////////////////
        // The packet, flit by flit

        reg [NOC_LEN_WIDTH-1:0]     count_r;
        reg [NOC_LINE_SIZE-1:0]     mask_r;
        reg [S-1:0]                 need_r, held_r;
        reg [S-1:0][L2_OPERW-1:0]   operand_r;

        wire is_atomic  = is_at(hdr.op);
        wire is_lr      = is_atomic && (hdr.aux.aop == 5'(AMO_OP_LR));
        wire is_push    = (hdr.op == NOC_RD_PUSH);
        wire is_mask    = way.masked && (count_r == '0);
        wire [L2_SECTW-1:0] sector = noc_kth_sector(hdr.smask, is_push ? '0 : count_r - NOC_LEN_WIDTH'(way.masked));
        wire [NOC_LINE_SIZE-1:0] line_mask = way.masked ? mask_r
                                   : noc_byte_mask(hdr.smask, hdr.bytes, hdr.aux.first, hdr.aux.last);
        wire [NOC_SECTOR_SIZE-1:0] bytes = is_push ? '0 : line_mask[sector * NOC_SECTOR_SIZE +: NOC_SECTOR_SIZE];

        wire has_operand = way.operand && ~is_mask;
        wire room        = ~tail[i] || lane_room[lane[i]][i];
        wire granted     = oper_grant[lane[i]][turn ^ 1'(i)];
        assign wants[i]    = valid[i] && way.look && has_operand && room;
        assign operands[i] = {bytes, flit[i].data};
        wire lane_take   = valid[i] && way.look && (is_mask || (room && (~has_operand || granted)));

        wire [S-1:0] here   = S'(1) << sector;
        wire [S-1:0] need_n = need_r | (here & {S{way.payload && ~is_mask && (is_atomic || (bytes != '1))}});
        wire [S-1:0] held_n = held_r | (here & {S{has_operand}});

        assign take[i]     = forwards[i] || (io_valid[i] && io_take[i]) || (fence_valid[i] && fence_take[i])
                          || (blank_valid[i] && blank_take[i]) || lane_take;
        assign sends[i]    = (lane_take && tail[i]) || fence_look[i];

        always @(posedge clk) begin
            if (lane_take && is_mask) begin
                mask_r <= flit[i].data[NOC_LINE_SIZE-1:0];
            end
            if (lane_take) begin
                need_r <= need_n;
                held_r <= held_n;
                if (has_operand) begin
                    operand_r[sector] <= oper_place[lane[i]][turn ^ 1'(i)];
                end
            end
            if (take[i]) begin
                count_r <= count_r + NOC_LEN_WIDTH'(1);
            end
            if (reset || (take[i] && tail[i])) begin
                count_r <= '0;
                need_r  <= '0;
                held_r  <= '0;
            end
        end
        assign count[i] = count_r;

        ///////////////////////////////////////////////////////////////////////
        // The request a lane gets

        noc_push_t push;
        assign push = flit[i].data[$bits(noc_push_t)-1:0];
        l2_req_t request;

        always @(*) begin
            request = '0;
            request.info.smask   = hdr.smask;
            request.info.data    = ~noc_has_payload(hdr.op) || (hdr.op == NOC_AT_RET);
            request.info.out     = ((is_push ? push.group.part : hdr.ret.part) != self.part);
            request.info.store   = (hdr.op == NOC_WR) || (is_atomic && ~is_lr);
            request.info.nokeep  = ~keep;
            request.ack          = ~request.info.data && hdr.ackw;
            request.mark         = (hdr.smask == '0);
            request.addr         = hdr.addr;
            request.home         = hdr.home;
            request.set          = way.set;
            request.need         = way.payload ? need_n : hdr.smask;
            request.hart         = {hdr.rqst.part, hdr.rqst.index, hdr.aux.warp, hdr.aux.thread};
            request.rest.push    = is_push;
            request.rest.ret     = hdr.ret;
            request.rest.tag     = hdr.tag;
            request.rest.atomic  = is_atomic;
            request.rest.aop     = hdr.aux.aop;
            request.rest.esize   = hdr.aux.esize;
            request.rest.ekind   = hdr.aux.ekind;
            request.rest.held    = held_n;
            request.rest.operand = operand_r;
            if (has_operand) begin
                request.rest.operand[sector] = oper_place[lane[i]][turn ^ 1'(i)];
            end
        `ifdef SIMULATION
            request.rest.trace   = flit[i].trace;
        `endif
            if (fence_mark[i]) begin
                request.info     = '0;
                request.ack      = 1'b0;
                request.mark     = 1'b1;
                request.fence    = 1'b1;
                request.fence_id = fence_mark_id;
            end
        end
        assign lane_data[i] = request;

        wire [N-1:0] rooms;
        for (genvar l = 0; l < N; ++l) begin : g_rooms
            assign rooms[l] = lane_room[l][i];
        end
        assign fence_all_room[i]  = (& rooms);
        assign fence_lane_room[i] = rooms[lane[i]];

        // once per request that this slice serves, but for those that read nothing
        assign event_count[i].valid   = (lane_take && tail[i]) || fence_look[i] || (io_valid[i] && io_take[i] && (count_r == '0));
        assign event_count[i].part    = hdr.rqst.part;
        assign event_count[i].kind    = is_atomic ? L2_ATOMICS : (hdr.op == NOC_WR) ? L2_WRITES : L2_READS;
        assign event_count[i].sectors = noc_sectors_of(hdr.smask);
        `UNUSED_VAR (push)
        `UNUSED_VAR (hdr)
        `RUNTIME_ASSERT(~valid[i] || (32'(hdr.op) <= 32'(NOC_FLUSH)), ("a slice does not know this request"))
        // A place taken twice for a sector, or without a grant, is lost for ever: the lane would stop much later.
        `RUNTIME_ASSERT(~(lane_take && has_operand) || (granted && ~held_r[sector]), ("a flit needs one operand place"))
    end

    ///////////////////////////////////////////////////////////////////////////
    // To other partitions: one flit per cycle, packets in one piece

    localparam CNTW = `CLOG2(L2_FORWARDS + 1);

    reg             locked, lock_side;
    reg [CNTW-1:0]  size;
    wire            open = (size != CNTW'(L2_FORWARDS));
    wire [1:0]      may;
    assign may[0]      = valid[0] && leaves[0] && open && (~locked || ~lock_side);
    assign may[1]      = valid[1] && leaves[1] && open && (~locked || lock_side);
    assign forwards[0] = may[0] && (~turn || ~may[1]);
    assign forwards[1] = may[1] && (turn || ~may[0]);

    wire push_fwd = (| forwards);
    wire pop_fwd  = fwd_valid && fwd_ready;
    wire from     = forwards[1];

    VX_fifo_ram #(
        .DATAW (2 + $bits(noc_req_flit_t)),
        .DEPTH (L2_FORWARDS)
    ) forward_queue (
        .clk      (clk),
        .reset    (reset),
        .push     (push_fwd),
        .pop      (pop_fwd),
        .data_in  ({~locked, tail[from], flit[from]}),
        .data_out ({fwd_head, fwd_tail, fwd})
    );
    assign fwd_valid = (size != '0);

    always @(posedge clk) begin
        if (reset) begin
            locked <= 1'b0;
            size   <= '0;
        end else begin
            size <= size + CNTW'(push_fwd) - CNTW'(pop_fwd);
            if (push_fwd) begin
                locked <= ~tail[from];
            end
        end
        if (push_fwd) begin
            lock_side <= from;
        end
    end

endmodule
