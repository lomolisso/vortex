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

// The edge of an SM's packets. A fence covers one slice, so the SM's one fence
// leaves as a copy to every home that holds a write older than it, a flush or an
// invalidation as a copy to every home; their acknowledgements join into the one
// answer. Later packets wait only until the copies have left: behind them, the
// path to each home keeps the order.
module VX_noc_fence_join import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter HOMES   = NOC_PARTITIONS * NOC_PART_SLICES,
    parameter ENTRIES = `VX_CFG_NOC_FENCES      // fences that may be open
) (
    input  wire             clk,
    input  wire             reset,

    // from and to the SM
    input  wire             in_valid,
    input  wire             in_head,
    input  wire             in_tail,
    input  noc_req_flit_t   in_flit,
    output wire             in_ready,
    output wire             in_rsp_valid,
    output noc_rsp_flit_t   in_rsp_flit,
    input  wire             in_rsp_ready,

    // to and from the network
    output wire             out_valid,
    output wire             out_head,
    output wire             out_tail,
    output noc_req_flit_t   out_flit,
    input  wire             out_ready,
    input  wire             out_rsp_valid,
    input  noc_rsp_flit_t   out_rsp_flit,
    output wire             out_rsp_ready,

    output wire             busy        // a fence is open
);
    localparam ENTRYW = `CLOG2(ENTRIES);
    localparam HOMEW  = `UP(`CLOG2(HOMES));
    localparam OPENW  = `CLOG2(HOMES + 1);
    localparam SLICE_BITS = `CLOG2(NOC_PART_SLICES);

    `STATIC_ASSERT(`IS_POW2(ENTRIES) && ENTRIES >= 2, ("the open fences must be a power of two >= 2"))
    `STATIC_ASSERT(ENTRYW <= NOC_TAG_WIDTH, ("the entry's number does not fit a tag"))

    // What the answer of an open fence needs.
    typedef struct packed {
    `ifdef SIMULATION
        logic [NOC_TRACE_WIDTH-1:0] trace;
    `endif
        noc_node_t                ret;
        logic [NOC_TAG_WIDTH-1:0] tag;
        logic [NOC_SECTORS-1:0]   smask;
    } asked_t;

    asked_t [ENTRIES-1:0]            asked_r;
    reg [ENTRIES-1:0][OPENW-1:0]     open_r;        // copies without an acknowledgement
    reg [ENTRYW-1:0]                 head_r, last_r;
    reg [ENTRYW:0]                   count_r;
    reg [HOMES-1:0]                  written_r;     // homes written since the last fence
    reg [HOMES-1:0]                  todo_r;        // copies left to send
    noc_req_flit_t                   fence_r;       // the fence being copied, at last_r

    wire copying = (| todo_r);

    wire is_fence = in_flit.hdr.op inside {NOC_FENCE, NOC_FLUSH, NOC_INV};
    wire can_take = ~copying && ~count_r[ENTRYW];
    wire take     = in_valid && is_fence && can_take;
    wire pass     = in_valid && ~is_fence && ~copying;
    assign in_ready = ~copying && (is_fence ? ~count_r[ENTRYW] : out_ready);

    wire [HOMEW-1:0] in_home = HOMEW'((32'(in_flit.hdr.home.part) << SLICE_BITS) | 32'(in_flit.hdr.home.slice));

    // One copy a cycle, lowest home first.

    wire [HOMES-1:0] next_1hot = todo_r & (~todo_r + HOMES'(1));
    reg  [HOMEW-1:0] next_home;
    always @(*) begin
        next_home = '0;
        for (integer h = 0; h < HOMES; ++h) begin
            next_home |= HOMEW'(h) & {HOMEW{next_1hot[h]}};
        end
    end

    noc_req_flit_t copy;
    noc_home_t     copy_home;
    noc_node_t     copy_dst;

    assign copy_home.part  = NOC_PART_WIDTH'(32'(next_home) >> SLICE_BITS);
    assign copy_home.slice = NOC_INDEX_WIDTH'(next_home & HOMEW'(NOC_PART_SLICES - 1));

    VX_noc_route route (
        .self  (fence_r.hdr.rqst),
        .home  (copy_home),
        .dst   (copy_dst),
        `UNUSED_PIN (leave)
    );

    always @(*) begin
        copy = fence_r;
        copy.hdr.home  = copy_home;
        copy.hdr.dst   = copy_dst;
        copy.hdr.smask = '0;                    // an acknowledgement will do
        copy.hdr.tag   = NOC_TAG_WIDTH'(last_r);
    end

    assign out_valid = copying || pass;
    assign out_head  = copying || in_head;
    assign out_tail  = copying || in_tail;
    assign out_flit  = copying ? copy : in_flit;

    wire copied = copying && out_ready;

    // The answers, in the order of the fences and ahead of the data.

    wire is_ack = (out_rsp_flit.hdr.op == NOC_ACK);
    wire acked  = out_rsp_valid && is_ack;
    wire [ENTRYW-1:0] ack_entry = ENTRYW'(out_rsp_flit.hdr.tag);

    wire answer   = (count_r != '0) && (open_r[head_r] == '0) && ~(copying && head_r == last_r);
    wire answered = answer && in_rsp_ready;

    noc_rsp_flit_t answer_flit;
    always @(*) begin
        answer_flit = '0;
        answer_flit.hdr.op    = NOC_DATA;
        answer_flit.hdr.dst   = asked_r[head_r].ret;
        answer_flit.hdr.tag   = asked_r[head_r].tag;
        answer_flit.hdr.smask = asked_r[head_r].smask;
    `ifdef SIMULATION
        answer_flit.trace     = asked_r[head_r].trace;
    `endif
    end

    assign in_rsp_valid  = answer || (out_rsp_valid && ~is_ack);
    assign in_rsp_flit   = answer ? answer_flit : out_rsp_flit;
    assign out_rsp_ready = is_ack || (~answer && in_rsp_ready);

    wire [ENTRYW-1:0] free = head_r + ENTRYW'(count_r);

`ifdef NOC_TEST_FENCE_ONE_HOME // a broken join, which a test must notice
    wire [HOMES-1:0] fence_homes = HOMES'(1);
`else
    wire [HOMES-1:0] fence_homes = written_r;
`endif

    always @(posedge clk) begin
        if (reset) begin
            head_r    <= '0;
            last_r    <= '0;
            count_r   <= '0;
            written_r <= '0;
            todo_r    <= '0;
            open_r    <= '0;
        end else begin
            if (take) begin
                last_r    <= free;
                todo_r    <= (in_flit.hdr.op == NOC_FENCE) ? fence_homes : '1;
                written_r <= '0;
            end else if (pass && out_ready && noc_has_payload(in_flit.hdr.op)) begin
                written_r[in_home] <= 1'b1;
            end
            if (copied) begin
                todo_r <= todo_r & ~next_1hot;
            end
            if (answered) begin
                head_r <= head_r + ENTRYW'(1);
            end
            count_r <= count_r + (ENTRYW+1)'(take) - (ENTRYW+1)'(answered);
            for (integer e = 0; e < ENTRIES; ++e) begin
                open_r[e] <= open_r[e] + OPENW'(copied && last_r == ENTRYW'(e))
                                       - OPENW'(acked && ack_entry == ENTRYW'(e));
            end
        end
        if (take) begin
            fence_r             <= in_flit;
            asked_r[free].ret   <= in_flit.hdr.ret;
            asked_r[free].tag   <= in_flit.hdr.tag;
            asked_r[free].smask <= in_flit.hdr.smask;
        `ifdef SIMULATION
            asked_r[free].trace <= in_flit.trace;
        `endif
        end
    end

    assign busy = (count_r != '0);

    `RUNTIME_ASSERT(~in_valid || ~is_fence || (in_head && in_tail), ("%t: *** %s: a fence of several flits", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~acked || (open_r[ack_entry] != '0), ("%t: *** %s: an acknowledgement nobody waits for", $time, INSTANCE_ID))

endmodule
