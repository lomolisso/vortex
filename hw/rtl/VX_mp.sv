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

`ifdef VX_CFG_NOC_XBAR_ENABLE

// One memory partition (MP): the switches between the lanes of the CPCs and its
// slices, and its LTCs (VX_ltc). The slices' lanes to the hub pass through.
module VX_mp import VX_gpu_pkg::*, VX_noc_pkg::*, VX_noc_lane_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter PARTITION_ID  = 0,
    parameter MP_ID         = 0,     // in the partition
    parameter HUB_REQ_DATAW = 1,
    parameter HUB_RSP_DATAW = 1,
    parameter NUM_SLICES    = SLICES_PER_MP
) (
    input  wire                 clk,
    input  wire                 reset,

    // The lanes of every CPC of the partition.
    input  req_lane_t [MP_LANES-1:0] lane_req,
    output wire [MP_LANES-1:0][VX_noc_lane_pkg::REQ_CREDITW-1:0]  lane_req_credit,
    output rsp_lane_t [MP_LANES-1:0] lane_rsp,
    input  wire [MP_LANES-1:0]  lane_rsp_credit,

    // The link between partitions: requests that arrive over it and their replies,
    // requests that leave through the slice they entered and what comes back.
    input  wire [NUM_SLICES-1:0] link_req_valid,
    input  wire [NUM_SLICES-1:0] link_req_head,
    input  wire [NUM_SLICES-1:0] link_req_tail,
    input  noc_req_flit_t [NUM_SLICES-1:0] link_req_flit,
    output wire [NUM_SLICES-1:0] link_req_ready,
    output wire [NUM_SLICES-1:0] link_rsp_valid,
    output wire [NUM_SLICES-1:0] link_rsp_head,
    output wire [NUM_SLICES-1:0] link_rsp_tail,
    output noc_rsp_flit_t [NUM_SLICES-1:0] link_rsp_flit,
    input  wire [NUM_SLICES-1:0] link_rsp_ready,
    output wire [NUM_SLICES-1:0] link_fwd_valid,
    output wire [NUM_SLICES-1:0] link_fwd_head,
    output wire [NUM_SLICES-1:0] link_fwd_tail,
    output noc_req_flit_t [NUM_SLICES-1:0] link_fwd_flit,
    input  wire [NUM_SLICES-1:0] link_fwd_ready,
    input  wire [NUM_SLICES-1:0] link_lrsp_valid,
    input  wire [NUM_SLICES-1:0] link_lrsp_head,
    input  wire [NUM_SLICES-1:0] link_lrsp_tail,
    input  noc_rsp_flit_t [NUM_SLICES-1:0] link_lrsp_flit,
    output wire [NUM_SLICES-1:0] link_lrsp_ready,

    // System memory and I/O, one lane per slice in each direction.
    output wire [NUM_SLICES-1:0] hub_req_valid,
    output wire [NUM_SLICES-1:0] hub_req_head,
    output wire [NUM_SLICES-1:0] hub_req_tail,
    output wire [NUM_SLICES-1:0][HUB_REQ_DATAW-1:0] hub_req_data,
    input  wire [NUM_SLICES-1:0] hub_req_ready,
    input  wire [NUM_SLICES-1:0] hub_rsp_valid,
    input  wire [NUM_SLICES-1:0][HUB_RSP_DATAW-1:0] hub_rsp_data,
    output wire [NUM_SLICES-1:0] hub_rsp_ready,

`ifdef PERF_ENABLE
    output cache_perf_t [NUM_SLICES-1:0] slice_perf,
`endif

    VX_mem_bus_if.master        mem_bus_if [NUM_SLICES * L2_MEM_PORTS],

    output wire                 busy        // a packet is on its way
);

    `HIER_ROW (("HIER VX_mp %0d in VX_l2_block %0d: %0d VX_ltc, %0d slices",
        PARTITION_ID * MPS_PER_PARTITION + MP_ID, (PARTITION_ID * MPS_PER_PARTITION + MP_ID) / MPS_PER_L2_BLOCK, LTCS_PER_MP, NUM_SLICES))

    wire [NUM_SLICES-1:0] req_valid, req_head, req_tail, req_ready;
    noc_req_flit_t [NUM_SLICES-1:0] req_flit;
    wire [NUM_SLICES-1:0] rsp_valid, rsp_head, rsp_tail, rsp_ready;
    noc_rsp_flit_t [NUM_SLICES-1:0] rsp_flit;

    wire [MP_LANES-1:0] lane_req_valid, lane_req_head, lane_req_tail;
    wire [MP_LANES-1:0][REQ_BEATW-1:0] lane_req_data;
    wire [MP_LANES-1:0] lane_rsp_valid, lane_rsp_head, lane_rsp_tail;
    wire [MP_LANES-1:0][RSP_BEATW-1:0] lane_rsp_data;
    for (genvar l = 0; l < MP_LANES; ++l) begin : g_lanes
        assign {lane_req_valid[l], lane_req_head[l], lane_req_tail[l], lane_req_data[l]} = lane_req[l];
        assign lane_rsp[l] = {lane_rsp_valid[l], lane_rsp_head[l], lane_rsp_tail[l], lane_rsp_data[l]};
    end

    noc_req_flit_t [MP_LANES-1:0]        arr_req;
    wire [MP_LANES-1:0]                  arr_req_valid;
    wire [MP_LANES-1:0][1:0]             arr_req_need;
    noc_rsp_flit_t [NUM_SLICES-1:0]      left_rsp;
    wire [NUM_SLICES-1:0]                left_rsp_valid, left_rsp_push;
    wire [NUM_SLICES-1:0][`LOG2UP(NOC_PART_SMS)-1:0] left_rsp_sm;

    for (genvar l = 0; l < MP_LANES; ++l) begin : g_need
        assign arr_req_need[l] = noc_need(arr_req[l].hdr.op, arr_req[l].hdr.ackw);
        `UNUSED_VAR (arr_req[l])
        `UNUSED_VAR (arr_req_valid[l])
    `ifndef NDEBUG
        // Its place comes back with the SM that the reply names.
        noc_push_t who;
        assign who = noc_push_t'(arr_req[l].data[$bits(noc_push_t)-1:0]);
        wire pays = arr_req_valid[l] && lane_req_head[l] && (`VX_CFG_NOC_REPLY_PLACES != 0);
        `RUNTIME_ASSERT(~(pays && arr_req_need[l][1]) || (32'(arr_req[l].hdr.tag) == 32'(arr_req[l].hdr.rqst.index)),
            ("%t: *** %s: a push of SM %0d names SM %0d as its issuer", $time, INSTANCE_ID, arr_req[l].hdr.rqst.index, arr_req[l].hdr.tag))
        `RUNTIME_ASSERT(~(pays && arr_req_need[l][1]) || (who.group.part == arr_req[l].hdr.rqst.part),
            ("%t: *** %s: SM %0d pushes to partition %0d", $time, INSTANCE_ID, arr_req[l].hdr.rqst.index, who.group.part))
        `RUNTIME_ASSERT(~(pays && arr_req_need[l][0]) || (arr_req[l].hdr.ret == arr_req[l].hdr.rqst),
            ("%t: *** %s: SM %0d asks for a reply to somebody else", $time, INSTANCE_ID, arr_req[l].hdr.rqst.index))
        `UNUSED_VAR (who)
    `endif
    end
    for (genvar i = 0; i < NUM_SLICES; ++i) begin : g_left
        assign left_rsp_push[i] = (left_rsp[i].hdr.op == NOC_PUSH);
        wire [31:0] sm = 32'(noc_issuer(left_rsp[i].hdr));
        assign left_rsp_sm[i] = `LOG2UP(NOC_PART_SMS)'(sm);
        `UNUSED_VAR ({left_rsp[i], left_rsp_valid[i], sm})
        `RUNTIME_ASSERT((`VX_CFG_NOC_REPLY_PLACES == 0) || ~left_rsp_valid[i] || (sm < NOC_PART_SMS),
            ("%t: *** %s: a reply of slice %0d names SM %0d", $time, INSTANCE_ID, i, sm))
    end

    noc_rsp_flit_t [NUM_SLICES-1:0]            arr_rsp;
    wire [NUM_SLICES-1:0]                      arr_rsp_valid;
    wire [NUM_SLICES-1:0][NOC_GROUP_SIZE-1:0]  arr_rsp_set;
    for (genvar i = 0; i < NUM_SLICES; ++i) begin : g_set
        assign arr_rsp_set[i] = noc_push_set(arr_rsp[i].hdr);
        wire push = arr_rsp_valid[i] && (arr_rsp[i].hdr.op == NOC_PUSH);
        `UNUSED_VAR ({arr_rsp[i], push})
        `RUNTIME_ASSERT(~push || (`VX_CFG_NOC_MULTICAST != 0),
            ("%t: *** %s: slice %0d pushes, and VX_CFG_NOC_MULTICAST is 0", $time, INSTANCE_ID, i))
        `RUNTIME_ASSERT(~push || ((arr_rsp_set[i] != '0) && (32'(arr_rsp[i].hdr.dst.index) % NOC_GROUP_SIZE == 0)),
            ("%t: *** %s: slice %0d pushes to set %b from SM %0d", $time, INSTANCE_ID, i, arr_rsp_set[i], arr_rsp[i].hdr.dst.index))
    end

    VX_mp_noc #(
        .INSTANCE_ID  (`SFORMATF(("%s-mp%0d", INSTANCE_ID, MP_ID))),
        .REQ_DATAW    (REQ_DATAW),
        .REQ_DST_LSB  (REQ_DST_LSB),
        .REQ_MAX_LEN  (NOC_REQ_MAX_LEN),
        .RSP_DATAW    (RSP_DATAW),
        .RSP_DST_LSB  (RSP_DST_LSB),
        .RSP_MAX_LEN  (RSP_MAX_LEN),
        .NUM_CPCS     (NUM_CPCS),
        .CPCS_PER_GPC (CPCS_PER_GPC),
        .TPCS_PER_CPC (TPCS_PER_CPC),
        .SMS_PER_TPC  (SMS_PER_TPC),
        .NUM_MPS      (NUM_MPS),
        .MP_SLICES    (NUM_SLICES),
        .LANES        (LANES),
        .CPC_SRAM     (`VX_CFG_NOC_CPC_QUEUE_SRAM),
        .MP_DEPTH     (`VX_CFG_NOC_MP_QUEUE),
        .MP_SRAM      (`VX_CFG_NOC_MP_QUEUE_SRAM),
        .RPL_DEPTH    (`VX_CFG_NOC_REPLY_QUEUE),
        .RPL_SRAM     (`VX_CFG_NOC_REPLY_QUEUE_SRAM),
        .RPL_PLACES   (`VX_CFG_NOC_REPLY_PLACES),
        .MULTICAST    (`VX_CFG_NOC_MULTICAST),
        .EGR_DEPTH    (`VX_CFG_NOC_EGRESS_QUEUE),
        .STAGES_END   (`VX_CFG_NOC_STAGES_SLICE),
        .STAGES_LANE  (`VX_CFG_NOC_STAGES_LANE),
        .SER          (`VX_CFG_NOC_LINK_SER),
        .CLK_DIV      (`VX_CFG_NOC_LINK_CLK_DIV),
        .CLK_MUL      (`VX_CFG_NOC_LINK_CLK_MUL)
    ) switches (
        .clk             (clk),
        .reset           (reset),
        .lane_req_valid  (lane_req_valid),
        .lane_req_head   (lane_req_head),
        .lane_req_tail   (lane_req_tail),
        .lane_req_data   (lane_req_data),
        .lane_req_credit (lane_req_credit),
        .lane_rsp_valid  (lane_rsp_valid),
        .lane_rsp_head   (lane_rsp_head),
        .lane_rsp_tail   (lane_rsp_tail),
        .lane_rsp_data   (lane_rsp_data),
        .lane_rsp_credit (lane_rsp_credit),
        .slice_req_valid (req_valid),
        .slice_req_head  (req_head),
        .slice_req_tail  (req_tail),
        .slice_req_data  (req_flit),
        .slice_req_ready (req_ready),
        .slice_rsp_valid (rsp_valid),
        .slice_rsp_head  (rsp_head),
        .slice_rsp_tail  (rsp_tail),
        .slice_rsp_data  (rsp_flit),
        .slice_rsp_ready (rsp_ready),
        .arr_req_valid   (arr_req_valid),
        .arr_req_data    (arr_req),
        .arr_req_need    (arr_req_need),
        .left_rsp_valid  (left_rsp_valid),
        .left_rsp_data   (left_rsp),
        .left_rsp_sm     (left_rsp_sm),
        .left_rsp_push   (left_rsp_push),
        .arr_rsp_valid   (arr_rsp_valid),
        .arr_rsp_data    (arr_rsp),
        .arr_rsp_set     (arr_rsp_set),
        `UNUSED_PIN      (req_beat),
        `UNUSED_PIN      (rsp_beat),
        .busy            (busy)
    );

    for (genvar i = 0; i < LTCS_PER_MP; ++i) begin : g_ltcs
        // sv2v cannot resolve a slice of a port array as a modport binding.
        VX_mem_bus_if #(
            .DATA_SIZE (L2_SECTOR_SIZE),
            .TAG_WIDTH (L2_MEM_TAG_WIDTH)
        ) ltc_mem_bus_if[SLICES_PER_LTC * L2_MEM_PORTS]();

        for (genvar m = 0; m < SLICES_PER_LTC * L2_MEM_PORTS; ++m) begin : g_mem
            `ASSIGN_VX_MEM_BUS_IF (mem_bus_if[i * SLICES_PER_LTC * L2_MEM_PORTS + m], ltc_mem_bus_if[m]);
        end

        VX_ltc #(
            .INSTANCE_ID   (INSTANCE_ID),
            .PARTITION_ID  (PARTITION_ID),
            .LTC_ID        (MP_ID * LTCS_PER_MP + i),
            .HUB_REQ_DATAW (HUB_REQ_DATAW),
            .HUB_RSP_DATAW (HUB_RSP_DATAW)
        ) ltc (
            .clk              (clk),
            .reset            (reset),
            .req_valid        (req_valid[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .req_head         (req_head[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .req_tail         (req_tail[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .req_flit         (req_flit[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .req_ready        (req_ready[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .rsp_valid        (rsp_valid[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .rsp_head         (rsp_head[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .rsp_tail         (rsp_tail[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .rsp_flit         (rsp_flit[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .rsp_ready        (rsp_ready[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_req_valid   (link_req_valid[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_req_head    (link_req_head[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_req_tail    (link_req_tail[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_req_flit    (link_req_flit[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_req_ready   (link_req_ready[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_rsp_valid   (link_rsp_valid[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_rsp_head    (link_rsp_head[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_rsp_tail    (link_rsp_tail[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_rsp_flit    (link_rsp_flit[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_rsp_ready   (link_rsp_ready[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_fwd_valid   (link_fwd_valid[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_fwd_head    (link_fwd_head[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_fwd_tail    (link_fwd_tail[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_fwd_flit    (link_fwd_flit[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_fwd_ready   (link_fwd_ready[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_lrsp_valid  (link_lrsp_valid[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_lrsp_head   (link_lrsp_head[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_lrsp_tail   (link_lrsp_tail[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_lrsp_flit   (link_lrsp_flit[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .link_lrsp_ready  (link_lrsp_ready[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .hub_req_valid    (hub_req_valid[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .hub_req_head     (hub_req_head[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .hub_req_tail     (hub_req_tail[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .hub_req_data     (hub_req_data[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .hub_req_ready    (hub_req_ready[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .hub_rsp_valid    (hub_rsp_valid[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .hub_rsp_data     (hub_rsp_data[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
            .hub_rsp_ready    (hub_rsp_ready[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
        `ifdef PERF_ENABLE
            .slice_perf       (slice_perf[i * SLICES_PER_LTC +: SLICES_PER_LTC]),
        `endif
            .mem_bus_if       (ltc_mem_bus_if)
        );
    end

endmodule

`endif
