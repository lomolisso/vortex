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

// The way of the L2 slices to system memory and I/O, one per chip: the lanes of
// all slices, in turns, onto one memory bus, and its answers back. A request
// waits until the hub has room for its answers, so they never wait on the bus,
// which DRAM traffic shares.
//
// sim/simx/hub.cpp is this design in C++.
module VX_hub import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*, VX_hub_pkg::*; #(
    parameter `STRING INSTANCE_ID = "hub",
    parameter NUM_LANES = `VX_CFG_NUM_SLICES,
    parameter ROOM      = `VX_CFG_NOC_HUB_ROOM,     // answers
    parameter TAG_WIDTH = L2_MEM_TAG_WIDTH          // of the bus
) (
    input  wire                      clk,
    input  wire                      reset,

    input  req_lane_t [NUM_LANES-1:0] lane_req,
    output wire [NUM_LANES-1:0]      lane_req_credit,
    output rsp_lane_t [NUM_LANES-1:0] lane_rsp,
    input  wire [NUM_LANES-1:0]      lane_rsp_credit,

    VX_mem_bus_if.master             mem_bus_if
);
    localparam LANEW    = `LOG2UP(NUM_LANES);
    localparam PKT_TAGW = LANEW + TAGW;
    localparam SECTORS  = NOC_SECTORS / BLOCKS;
    localparam FREEW    = `CLOG2(ROOM + BLOCKS + 1);

    `STATIC_ASSERT(PKT_TAGW <= 12, ("the lane does not fit into a tag"))
    `STATIC_ASSERT(ROOM >= BLOCKS, ("VX_CFG_NOC_HUB_ROOM must hold the answers of one line"))

    `HIER_ROW (("HIER VX_hub 0 in Vortex 0: %0d lanes", NUM_LANES))

    ///////////////////////////////////////////////////////////////////////////
    // Requests: a packet's flits stay together, its tag gets the lane.

    typedef struct packed {
        logic [LANEW-1:0] lane;
        logic             head;
        l2_mem_req_t      req;
    } entry_t;

    wire    [NUM_LANES-1:0] rx_valid, rx_tail, rx_ready;
    entry_t [NUM_LANES-1:0] rx_data;

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_req_lanes
        assign rx_data[i].lane = LANEW'(i);
        VX_link_rx #(
            .INSTANCE_ID (`SFORMATF(("%s-req%0d", INSTANCE_ID, i))),
            .DATAW       (REQ_DATAW),
            .SER         (`VX_CFG_NOC_HUB_SER),
            .CREDITS     (16'(REQ_CREDITS))
        ) rx (
            .clk         (clk),
            .reset       (reset),
            .link_valid  (lane_req[i].valid),
            .link_class  ('0),
            .link_head   (lane_req[i].head),
            .link_tail   (lane_req[i].tail),
            .link_data   (lane_req[i].data),
            .link_credit (lane_req_credit[i]),
            .out_valid   (rx_valid[i]),
            .out_head    (rx_data[i].head),
            .out_tail    (rx_tail[i]),
            .out_data    (rx_data[i].req),
            .out_ready   (rx_ready[i])
        );
    end

    wire    in_valid, in_tail, in_ready;
    entry_t in_data;

    VX_part_merge #(
        .DATAW  ($bits(entry_t)),
        .INPUTS (NUM_LANES)
    ) merge (
        .clk       (clk),
        .reset     (reset),
        .in_valid  (rx_valid),
        .in_tail   (rx_tail),
        .in_data   (rx_data),
        .in_ready  (rx_ready),
        .out_valid (in_valid),
        .out_tail  (in_tail),
        .out_data  (in_data),
        .out_ready (in_ready)
    );

    wire    req_valid, req_tail, req_ready;
    entry_t req_data;

    VX_elastic_buffer #(
        .DATAW ($bits(entry_t) + 1),
        .SIZE  (2)
    ) req_buffer (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (in_valid),
        .ready_in  (in_ready),
        .data_in   ({in_tail, in_data}),
        .data_out  ({req_tail, req_data}),
        .ready_out (req_ready),
        .valid_out (req_valid)
    );

    noc_req_hdr_t req_hdr;
    always @(*) begin
        req_hdr = req_data.req.hdr;
        req_hdr.tag = NOC_TAG_WIDTH'({req_data.lane, req_data.req.hdr.tag[TAGW-1:0]});
    end

    ///////////////////////////////////////////////////////////////////////////
    // Room: a write takes one place, a read one per block. Nobody else takes
    // any before a packet's last flit is gone, so its room is still there then.

    reg  [FREEW-1:0] free_r;
    wire [BLOCKS-1:0] blocks;
    wire [`CLOG2(BLOCKS+1)-1:0] num_blocks;
    for (genvar b = 0; b < BLOCKS; ++b) begin : g_blocks
        assign blocks[b] = (| req_hdr.smask[b * SECTORS +: SECTORS]);
    end
    `POP_COUNT(num_blocks, blocks);

    wire has_room = (free_r >= FREEW'(BLOCKS));
    wire bus_ready;
    assign req_ready = bus_ready && has_room;
    wire reserve = req_valid && req_ready && req_tail;

    wire ans_valid, ans_pop;

    always @(posedge clk) begin
        if (reset) begin
            free_r <= FREEW'(ROOM);
        end else begin
            free_r <= free_r + FREEW'(ans_pop)
                    - (reserve ? ((req_hdr.op == NOC_WR) ? FREEW'(1) : FREEW'(num_blocks)) : FREEW'(0));
        end
    end

    l2_mem_rsp_t bus_rsp;
    wire         bus_rsp_valid, ans_empty, ans_full;

    VX_noc_mem_bus #(
        .INSTANCE_ID (INSTANCE_ID),
        .MEM_BYTES   (L2_MEM_BYTES),
        .TAG_WIDTH   (TAG_WIDTH)
    ) bus (
        .clk        (clk),
        .reset      (reset),
        .req_valid  (req_valid && has_room),
        .req_head   (req_data.head),
        .req_tail   (req_tail),
        .req_hdr    (req_hdr),
        .req_byteen (req_data.req.byteen),
        .req_data   (req_data.req.data),
    `ifdef SIMULATION
        .req_uuid   (`UP(UUID_WIDTH)'(req_data.req.trace)),
    `else
        .req_uuid   ('0),
    `endif
        .req_ready  (bus_ready),
        .rsp_valid  (bus_rsp_valid),
        .rsp_hdr    (bus_rsp.hdr),
        .rsp_data   (bus_rsp.data),
        .rsp_ready  (~ans_full),
        .mem_bus_if (mem_bus_if)
    );

    ///////////////////////////////////////////////////////////////////////////
    // Answers

    l2_mem_rsp_t ans, ans_out;

    VX_fifo_queue #(
        .DATAW ($bits(l2_mem_rsp_t)),
        .DEPTH (ROOM)
    ) answers (
        .clk      (clk),
        .reset    (reset),
        .push     (bus_rsp_valid && ~ans_full),
        .pop      (ans_pop),
        .data_in  (bus_rsp),
        .data_out (ans),
        .empty    (ans_empty),
        .full     (ans_full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    assign ans_valid = ~ans_empty;
    wire [LANEW-1:0] ans_lane = ans.hdr.tag[TAGW +: LANEW];

    always @(*) begin
        ans_out = ans;
        ans_out.hdr.tag = NOC_TAG_WIDTH'(ans.hdr.tag[TAGW-1:0]);
    end

    wire [NUM_LANES-1:0] tx_ready;
    assign ans_pop = ans_valid && tx_ready[ans_lane];

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_rsp_lanes
        VX_link_tx #(
            .INSTANCE_ID (`SFORMATF(("%s-rsp%0d", INSTANCE_ID, i))),
            .DATAW       (RSP_DATAW),
            .SER         (`VX_CFG_NOC_HUB_SER),
            .CREDITS     (16'(RSP_CREDITS))
        ) tx (
            .clk         (clk),
            .reset       (reset),
            .in_valid    (ans_valid && (ans_lane == LANEW'(i))),
            .in_head     (1'b1),
            .in_tail     (1'b1),
            .in_data     (ans_out),
            .in_ready    (tx_ready[i]),
            `UNUSED_PIN  (empty),
            .link_valid  (lane_rsp[i].valid),
            `UNUSED_PIN  (link_class),
            `UNUSED_PIN  (link_head),
            `UNUSED_PIN  (link_tail),
            .link_data   (lane_rsp[i].data),
            .link_credit (lane_rsp_credit[i])
        );
    end

    `RUNTIME_ASSERT(~(bus_rsp_valid && ans_full), ("%t: *** %s: an answer without room", $time, INSTANCE_ID))
    `RUNTIME_ASSERT(~req_valid || (req_data.req.hdr.tag[$bits(l2_mem_e)-1:0] == L2_MEM_IO && (req_data.req.hdr.tag >> TAGW) == '0),
        ("%t: *** %s: not an I/O request of a slice", $time, INSTANCE_ID))

endmodule
