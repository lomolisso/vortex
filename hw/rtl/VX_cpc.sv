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

// One CPC row of a GPC: its TPCs (VX_socket) and, with the crossbars, the switches
// between its SMs and the lanes of the memory partitions; everything else is wired
// through without a register. TPC slot t of CPC c is the GPC's socket
// t * CPCS_PER_GPC + c, the order the global SM index counts in.
module VX_cpc import VX_gpu_pkg::*, VX_tlb_pkg::*; #(
    parameter CLUSTER_ID = 0,
    parameter CPC_ID     = 0,
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL

    input  wire                 clk,
    input  wire                 reset,

`ifdef PERF_ENABLE
    input sysmem_perf_t         sysmem_perf,
`endif

    VX_dcr_bus_if.slave         dcr_bus_if [TPCS_PER_CPC],

`ifdef VX_CFG_NOC_XBAR_ENABLE
    // To and from the memory partitions, in the order of VX_noc_lane_pkg.
    output VX_noc_lane_pkg::req_lane_t [VX_noc_lane_pkg::CPC_LANES-1:0] lane_req,
    input  wire [VX_noc_lane_pkg::CPC_LANES-1:0][VX_noc_lane_pkg::REQ_CREDITW-1:0] lane_req_credit,
    input  VX_noc_lane_pkg::rsp_lane_t [VX_noc_lane_pkg::CPC_LANES-1:0] lane_rsp,
    output wire [VX_noc_lane_pkg::CPC_LANES-1:0] lane_rsp_credit,
    output wire                 noc_busy,       // a packet of an SM is on its way
`else
    VX_mem_bus_if.master        mem_bus_if [TPCS_PER_CPC * L1_MEM_PORTS],
`endif

`ifdef VX_CFG_VM_ENABLE
    VX_tlb_bus_if.master        cluster_tlb_bus_if [TPCS_PER_CPC],
`endif

`ifdef EXT_GFX_ANY_ENABLE
    VX_dcr_flush_if.master      cluster_flush_if [TPCS_PER_CPC],
`endif

    VX_kmu_bus_if.slave         kmu_bus_if [TPCS_PER_CPC],

    VX_gbar_bus_if.master       gbar_bus_if [TPCS_PER_CPC],

    // The network between SMs.
    output VX_sm2sm_pkg::sm2sm_cpc_flit_t [VX_sm2sm_pkg::SM2SM_LINKS_PER_CPC-1:0] sm2sm_up_flit,
    input  VX_sm2sm_pkg::sm2sm_credit_t [VX_sm2sm_pkg::SM2SM_LINKS_PER_CPC-1:0] sm2sm_up_credit,
    input  VX_sm2sm_pkg::sm2sm_cpc_flit_t [VX_sm2sm_pkg::SM2SM_LINKS_PER_CPC-1:0] sm2sm_dn_flit,
    output VX_sm2sm_pkg::sm2sm_credit_t [VX_sm2sm_pkg::SM2SM_LINKS_PER_CPC-1:0] sm2sm_dn_credit,
`ifdef VX_CFG_EXT_DXA_ENABLE
    VX_tmap_l2_bus_if.master    tmap_l2_bus_if [TPCS_PER_CPC],
`endif

    output wire [TPCS_PER_CPC-1:0] busy
);
    `UNUSED_SPARAM (INSTANCE_ID)

    `HIER_ROW (("HIER VX_cpc %0d in VX_cluster %0d: %0d VX_socket",
        CLUSTER_ID * CPCS_PER_GPC + CPC_ID, CLUSTER_ID, TPCS_PER_CPC))

`ifdef SCOPE
    localparam scope_socket = 0;
    `SCOPE_IO_SWITCH (TPCS_PER_CPC);
`endif

    VX_sm2sm_pkg::sm2sm_tpc_flit_t [TPCS_PER_CPC-1:0][VX_sm2sm_pkg::SM2SM_LINKS_PER_TPC-1:0]   tpc_up_flit, tpc_dn_flit;
    VX_sm2sm_pkg::sm2sm_credit_t [TPCS_PER_CPC-1:0][VX_sm2sm_pkg::SM2SM_LINKS_PER_TPC-1:0] tpc_up_credit, tpc_dn_credit;

    VX_sm2sm_cpc #(
        .INSTANCE_ID (`SFORMATF(("%s-cpc%0d-sm2sm", INSTANCE_ID, CPC_ID)))
    ) sm2sm_cpc (
        .clk          (clk),
        .reset        (reset),
        .dn_up_flit   (tpc_up_flit),
        .dn_up_credit (tpc_up_credit),
        .dn_dn_flit   (tpc_dn_flit),
        .dn_dn_credit (tpc_dn_credit),
        .up_up_flit   (sm2sm_up_flit),
        .up_up_credit (sm2sm_up_credit),
        .up_dn_flit   (sm2sm_dn_flit),
        .up_dn_credit (sm2sm_dn_credit)
    );

`ifdef VX_CFG_NOC_XBAR_ENABLE
    localparam NUM_SMS = TPCS_PER_CPC * SMS_PER_TPC;

    wire [NUM_SMS-1:0] sm_req_valid, sm_req_head, sm_req_tail, sm_req_ready;
    VX_noc_pkg::noc_req_flit_t [NUM_SMS-1:0] sm_req_flit;
    wire [NUM_SMS-1:0] sm_rsp_valid, sm_rsp_ready;
    VX_noc_pkg::noc_rsp_flit_t [NUM_SMS-1:0] sm_rsp_flit;
    wire [NUM_SMS-1:0] fence_busy;
    wire               switch_busy;
    assign noc_busy = (| fence_busy) || switch_busy;

    wire [VX_noc_lane_pkg::CPC_LANES-1:0] lane_req_valid, lane_req_head, lane_req_tail;
    wire [VX_noc_lane_pkg::CPC_LANES-1:0][VX_noc_lane_pkg::REQ_BEATW-1:0] lane_req_data;
    wire [VX_noc_lane_pkg::CPC_LANES-1:0] lane_rsp_valid, lane_rsp_head, lane_rsp_tail;
    wire [VX_noc_lane_pkg::CPC_LANES-1:0][VX_noc_lane_pkg::RSP_BEATW-1:0] lane_rsp_data;
    for (genvar l = 0; l < VX_noc_lane_pkg::CPC_LANES; ++l) begin : g_lanes
        assign lane_req[l] = {lane_req_valid[l], lane_req_head[l], lane_req_tail[l], lane_req_data[l]};
        assign {lane_rsp_valid[l], lane_rsp_head[l], lane_rsp_tail[l], lane_rsp_data[l]} = lane_rsp[l];
    end

    VX_noc_pkg::noc_rsp_flit_t [VX_noc_lane_pkg::CPC_LANES-1:0] arr_rsp;
    wire [VX_noc_lane_pkg::CPC_LANES-1:0][VX_noc_pkg::NOC_GROUP_SIZE-1:0] arr_rsp_set;
    for (genvar l = 0; l < VX_noc_lane_pkg::CPC_LANES; ++l) begin : g_set
        assign arr_rsp_set[l] = VX_noc_pkg::noc_push_set(arr_rsp[l].hdr);
        `UNUSED_VAR (arr_rsp[l])
    end

    VX_cpc_noc #(
        .INSTANCE_ID  (`SFORMATF(("%s-cpc%0d", INSTANCE_ID, CPC_ID))),
        .REQ_DATAW    (VX_noc_lane_pkg::REQ_DATAW),
        .REQ_DST_LSB  (VX_noc_lane_pkg::REQ_DST_LSB),
        .REQ_MAX_LEN  (VX_noc_pkg::NOC_REQ_MAX_LEN),
        .RSP_DATAW    (VX_noc_lane_pkg::RSP_DATAW),
        .RSP_DST_LSB  (VX_noc_lane_pkg::RSP_DST_LSB),
        .RSP_MAX_LEN  (VX_noc_lane_pkg::RSP_MAX_LEN),
        .NUM_CPCS     (VX_noc_lane_pkg::NUM_CPCS),
        .CPCS_PER_GPC (CPCS_PER_GPC),
        .TPCS_PER_CPC (TPCS_PER_CPC),
        .SMS_PER_TPC  (SMS_PER_TPC),
        .NUM_MPS      (VX_noc_lane_pkg::NUM_MPS),
        .MP_SLICES    (SLICES_PER_MP),
        .LANES        (VX_noc_lane_pkg::LANES),
        .CPC_DEPTH    (`VX_CFG_NOC_CPC_QUEUE),
        .CPC_SRAM     (`VX_CFG_NOC_CPC_QUEUE_SRAM),
        .MP_DEPTH     (`VX_CFG_NOC_MP_QUEUE),
        .RPL_SRAM     (`VX_CFG_NOC_REPLY_QUEUE_SRAM),
        .SLICE_QUEUES (`VX_CFG_NOC_SLICE_QUEUES),
        .EGR_DEPTH    (`VX_CFG_NOC_EGRESS_QUEUE),
        .EGR_BLOCKS   (`VX_CFG_NOC_EGRESS_BLOCKS),
        .MULTICAST    (`VX_CFG_NOC_MULTICAST),
        .CPC_ID       (CPC_ID),
        .STAGES_END   (`VX_CFG_NOC_STAGES_SM),
        .STAGES_LANE  (`VX_CFG_NOC_STAGES_LANE),
        .SER          (`VX_CFG_NOC_LINK_SER),
        .CLK_DIV      (`VX_CFG_NOC_LINK_CLK_DIV),
        .CLK_MUL      (`VX_CFG_NOC_LINK_CLK_MUL)
    ) switches (
        .clk             (clk),
        .reset           (reset),
        .sm_req_valid    (sm_req_valid),
        .sm_req_head     (sm_req_head),
        .sm_req_tail     (sm_req_tail),
        .sm_req_data     (sm_req_flit),
        .sm_req_ready    (sm_req_ready),
        .sm_rsp_valid    (sm_rsp_valid),
        `UNUSED_PIN      (sm_rsp_head),
        `UNUSED_PIN      (sm_rsp_tail),
        .sm_rsp_data     (sm_rsp_flit),
        .sm_rsp_ready    (sm_rsp_ready),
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
        `UNUSED_PIN      (arr_rsp_valid),
        .arr_rsp_data    (arr_rsp),
        .arr_rsp_set     (arr_rsp_set),
        `UNUSED_PIN      (req_beat),
        `UNUSED_PIN      (rsp_beat),
        .busy            (switch_busy)
    );
`endif

    for (genvar t = 0; t < TPCS_PER_CPC; ++t) begin : g_sockets

        localparam SOCKET_IN_GPC = t * CPCS_PER_GPC + CPC_ID;

    `ifdef VX_CFG_NOC_XBAR_ENABLE
        wire [SMS_PER_TPC-1:0] socket_req_valid, socket_req_head, socket_req_tail, socket_req_ready;
        wire [SMS_PER_TPC-1:0] socket_rsp_valid, socket_rsp_ready;
        VX_noc_pkg::noc_req_flit_t [SMS_PER_TPC-1:0] socket_req_flit;
        VX_noc_pkg::noc_rsp_flit_t [SMS_PER_TPC-1:0] socket_rsp_flit;
    `else
        // sv2v cannot resolve a slice of a port array as a modport binding, so
        // the socket's array ports go through local arrays.
        VX_mem_bus_if #(
            .DATA_SIZE (`VX_CFG_L1_LINE_SIZE),
            .TAG_WIDTH (SOCKET_MEM_ARB_TAG_WIDTH)
        ) socket_mem_bus_if[L1_MEM_PORTS]();
    `endif

    `ifdef VX_CFG_NOC_XBAR_ENABLE
        for (genvar m = 0; m < SMS_PER_TPC; ++m) begin : g_l2
            localparam I = t * SMS_PER_TPC + m;
            localparam SM_IN_GPC = SOCKET_IN_GPC * SMS_PER_TPC + m;
            VX_noc_pkg::noc_req_flit_t req_flit;

            // Which slice holds a line is decided here, not in the SM.
            VX_noc_pkg::noc_home_t home;
            VX_noc_pkg::noc_node_t dst;
            VX_addr_map addr_map (
                .line (socket_req_flit[m].hdr.addr),
                .home (home)
            );
            VX_noc_route route (
                .self (socket_req_flit[m].hdr.rqst),
                .home (home),
                .dst  (dst),
                `UNUSED_PIN (leave)
            );
            always @(*) begin
                req_flit = socket_req_flit[m];
                req_flit.hdr.home = home;
                req_flit.hdr.dst  = dst;
            end

            VX_noc_fence_join #(
                .INSTANCE_ID (`SFORMATF(("%s-fence%0d", INSTANCE_ID, SM_IN_GPC)))
            ) fence_join (
                .clk           (clk),
                .reset         (reset),
                .in_valid      (socket_req_valid[m]),
                .in_head       (socket_req_head[m]),
                .in_tail       (socket_req_tail[m]),
                .in_flit       (req_flit),
                .in_ready      (socket_req_ready[m]),
                .in_rsp_valid  (socket_rsp_valid[m]),
                .in_rsp_flit   (socket_rsp_flit[m]),
                .in_rsp_ready  (socket_rsp_ready[m]),
                .out_valid     (sm_req_valid[I]),
                .out_head      (sm_req_head[I]),
                .out_tail      (sm_req_tail[I]),
                .out_flit      (sm_req_flit[I]),
                .out_ready     (sm_req_ready[I]),
                .out_rsp_valid (sm_rsp_valid[I]),
                .out_rsp_flit  (sm_rsp_flit[I]),
                .out_rsp_ready (sm_rsp_ready[I]),
                .busy          (fence_busy[I])
            );
        end
    `else
        for (genvar m = 0; m < L1_MEM_PORTS; ++m) begin : g_mem
            `ASSIGN_VX_MEM_BUS_IF (mem_bus_if[t * L1_MEM_PORTS + m], socket_mem_bus_if[m]);
        end
    `endif

        VX_kmu_bus_if socket_kmu_bus_if[1]();
        assign socket_kmu_bus_if[0].valid = kmu_bus_if[t].valid;
        assign socket_kmu_bus_if[0].kind  = kmu_bus_if[t].kind;
        assign socket_kmu_bus_if[0].eop   = kmu_bus_if[t].eop;
        assign socket_kmu_bus_if[0].dest  = kmu_bus_if[t].dest;
        assign socket_kmu_bus_if[0].data  = kmu_bus_if[t].data;
        assign socket_kmu_bus_if[0].pin   = kmu_bus_if[t].pin;
        assign kmu_bus_if[t].ready = socket_kmu_bus_if[0].ready;

        VX_socket #(
            .SOCKET_ID   ((CLUSTER_ID * NUM_SOCKETS) + SOCKET_IN_GPC),
            .INSTANCE_ID (`SFORMATF(("%s-socket%0d", INSTANCE_ID, SOCKET_IN_GPC)))
        ) socket (
            `SCOPE_IO_BIND  (scope_socket + t)

            .clk            (clk),
            .reset          (reset),

        `ifdef PERF_ENABLE
            .sysmem_perf    (sysmem_perf),
        `endif

            .dcr_bus_if     (dcr_bus_if[t]),

        `ifdef VX_CFG_NOC_XBAR_ENABLE
            .l2_req_valid   (socket_req_valid),
            .l2_req_head    (socket_req_head),
            .l2_req_tail    (socket_req_tail),
            .l2_req_flit    (socket_req_flit),
            .l2_req_ready   (socket_req_ready),
            .l2_rsp_valid   (socket_rsp_valid),
            .l2_rsp_flit    (socket_rsp_flit),
            .l2_rsp_ready   (socket_rsp_ready),
        `else
            .mem_bus_if     (socket_mem_bus_if),
        `endif

        `ifdef VX_CFG_VM_ENABLE
            .cluster_tlb_bus_if (cluster_tlb_bus_if[t]),
        `endif

        `ifdef EXT_GFX_ANY_ENABLE
            .cluster_flush_if (cluster_flush_if[t]),
        `endif

            .kmu_bus_if     (socket_kmu_bus_if),

            .gbar_bus_if    (gbar_bus_if[t]),

            .sm2sm_up_flit     (tpc_up_flit[t]),
            .sm2sm_up_credit   (tpc_up_credit[t]),
            .sm2sm_dn_flit     (tpc_dn_flit[t]),
            .sm2sm_dn_credit   (tpc_dn_credit[t]),
        `ifdef VX_CFG_EXT_DXA_ENABLE
            .tmap_l2_bus_if    (tmap_l2_bus_if[t]),
        `endif

            .busy           (busy[t])
        );
    end

endmodule
