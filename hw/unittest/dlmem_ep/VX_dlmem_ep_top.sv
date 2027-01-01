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

// The SM-to-SM path of one GPC: per core an egress, an ingress, an access
// tracker, the release of its stores and the port that makes packets of it all,
// joined by the network between the SMs. Cores have their global index.
// Ports are flat; an LSU port index is p = core * NB + block. Field containers
// are fixed (64-bit word addresses, 32-bit hart ids, 8-bit tags/wids/counts) so
// the testbench needs only NCC, NB, NL and NW from VX_config.h; the top checks
// that every real width fits its container.
module VX_dlmem_ep_top import VX_gpu_pkg::*, VX_noc_pkg::*, VX_sm2sm_pkg::*, VX_dlmem_pkg::*; #(
    parameter LRSC_ASSERT = 0,
    parameter OUT_BUF     = 3,

    localparam NCC = DLMEM_NCC,
    localparam NB  = `VX_CFG_NUM_LSU_BLOCKS,
    localparam NL  = `VX_CFG_NUM_LSU_LANES,
    localparam NW  = `VX_CFG_NUM_WARPS,
    localparam NP  = NCC * NB,
    localparam WS  = LSU_WORD_SIZE,
    localparam XW  = `VX_CFG_XLEN,
    localparam DMA_DW = LMEM_DMA_DATA_SIZE * 8,
    localparam DMA_BW = LMEM_DMA_DATA_SIZE,
    localparam AOW = $bits(amo_op_e)
) (
    input wire clk,
    input wire reset,

    // LSU requests: remote lanes only, word addresses in the DLMEM aperture
    input  wire [NP-1:0]                    lsu_req_valid,
    input  wire [NP-1:0]                    lsu_req_rw,
    input  wire [NP-1:0][NL-1:0]            lsu_req_mask,
    input  wire [NP-1:0][NL-1:0][63:0]      lsu_req_addr,
    input  wire [NP-1:0][NL-1:0][XW-1:0]    lsu_req_data,
    input  wire [NP-1:0][NL-1:0][WS-1:0]    lsu_req_byteen,
    input  wire [NP-1:0][NL-1:0]            lsu_req_amo,
    input  wire [NP-1:0][NL-1:0][AOW-1:0]   lsu_req_amo_op,
    input  wire [NP-1:0][NL-1:0]            lsu_req_amo_unsigned,
    input  wire [NP-1:0][NL-1:0][XW-1:0]    lsu_req_amo_cmp,
    input  wire [NP-1:0][NL-1:0][31:0]      lsu_req_hart_id,
    input  wire [NP-1:0][15:0]              lsu_req_tag,
    output wire [NP-1:0]                    lsu_req_ready,

    // LSU responses: one lane per beat
    output wire [NP-1:0]                    lsu_rsp_valid,
    output wire [NP-1:0][NL-1:0]            lsu_rsp_mask,
    output wire [NP-1:0][NL-1:0][XW-1:0]    lsu_rsp_data,
    output wire [NP-1:0][15:0]              lsu_rsp_tag,
    input  wire [NP-1:0]                    lsu_rsp_ready,

    // Local-memory port of each core's ingress (word address within the core)
    output wire [NCC-1:0]                   lmem_req_valid,
    output wire [NCC-1:0]                   lmem_req_rw,
    output wire [NCC-1:0][31:0]             lmem_req_addr,
    output wire [NCC-1:0][XW-1:0]           lmem_req_data,
    output wire [NCC-1:0][WS-1:0]           lmem_req_byteen,
    output wire [NCC-1:0]                   lmem_req_local,
    output wire [NCC-1:0]                   lmem_req_amo,
    output wire [NCC-1:0][AOW-1:0]          lmem_req_amo_op,
    output wire [NCC-1:0]                   lmem_req_amo_unsigned,
    output wire [NCC-1:0][XW-1:0]           lmem_req_amo_cmp,
    output wire [NCC-1:0][31:0]             lmem_req_hart_id,
    output wire [NCC-1:0][15:0]             lmem_req_tag,
    input  wire [NCC-1:0]                   lmem_req_ready,

    // Every read, AMO and store gets one response, the store's after it committed
    input  wire [NCC-1:0]                   lmem_rsp_valid,
    input  wire [NCC-1:0][XW-1:0]           lmem_rsp_data,
    input  wire [NCC-1:0][15:0]             lmem_rsp_tag,
    output wire [NCC-1:0]                   lmem_rsp_ready,

    // Store tracker: increments as the translation stage would issue them
    input  wire [NP-1:0]                    wt_inc_valid,
    input  wire [NP-1:0][7:0]               wt_inc_wid,
    input  wire [NP-1:0][7:0]               wt_inc_cnt,
    output wire [NCC-1:0][NW-1:0]           drained,

    // A release per LSU block, held until granted and gone in that cycle.
    input  wire [NP-1:0]                    rel_request,
    output wire [NP-1:0]                    rel_granted,
    // Per warp, no store it sent waits for its acknowledgement.
    output wire [NCC-1:0][NW-1:0]           warp_clean,
    output wire [NCC-1:0]                   release_empty,

    output wire [NCC-1:0]                   egress_empty,
    output wire [NCC-1:0]                   ingress_empty,
    output wire [NCC-1:0]                   wtrack_empty,
    output wire [NCC-1:0]                   port_empty,

    // Observation of the endpoint/network handshakes. An ingress slot frees
    // when its response enters the ingress output buffer, so req_ej - rsp_inj
    // can exceed the slot count by that buffer's two entries.
    output wire [NCC-1:0]                   sent_valid,     // a counted store leaves the egress
    output wire [NCC-1:0][7:0]              sent_wid,
    output wire [NCC-1:0]                   req_inj_fire,   // egress -> port
    output wire [NCC-1:0][1:0]              req_inj_op,
    output wire [NCC-1:0][7:0]              req_inj_dst,
    output wire [NCC-1:0]                   req_ej_fire,    // port -> ingress
    output wire [NCC-1:0]                   rsp_inj_fire,   // ingress -> port
    output wire [NCC-1:0]                   rsp_inj_ack,
    output wire [NCC-1:0]                   rsp_ej_fire,    // port -> egress
    output wire [NCC-1:0]                   rsp_ej_ack,
    output wire [NCC-1:0]                   rsp_ej_ready

`ifdef VX_CFG_EXT_DXA_ENABLE
    ,
    // Lines of remote copies from the TMA engine.
    input  wire [NCC-1:0]                   line_valid,
    input  wire [NCC-1:0][7:0]              line_dst,
    input  wire [NCC-1:0][7:0]              line_slot,
    input  wire [NCC-1:0][31:0]             line_addr,      // in lines
    input  wire [NCC-1:0][DMA_BW-1:0]       line_byteen,
    input  wire [NCC-1:0][DMA_DW-1:0]       line_data,
    input  wire [NCC-1:0][31:0]             line_mbar,      // word address
    output wire [NCC-1:0]                   line_ready,

    // Each core's occupied CTA slots, and its local memory's DMA port.
    input  wire [NCC-1:0][NW-1:0]           slot_valid,
    output wire [NCC-1:0]                   dma_valid,
    output wire [NCC-1:0][31:0]             dma_addr,       // in lines
    output wire [NCC-1:0][DMA_DW-1:0]       dma_data,
    output wire [NCC-1:0][DMA_BW-1:0]       dma_byteen,
    output wire [NCC-1:0][7:0]              dma_slot,
    output wire [NCC-1:0]                   dma_remote,
    input  wire [NCC-1:0]                   dma_ready
`endif
    ,
    // The translated encoding of an st.async/red.async lane, and its atomics.
    output wire [7:0]                       cfg_async_bit,
    output wire [7:0]                       cfg_async_mb_lsb,
    output wire [7:0]                       cfg_amo_add,
    output wire [7:0]                       cfg_amo_xor,
    output wire [7:0]                       cfg_amo_or,
    output wire [7:0]                       cfg_amo_and,
    output wire [7:0]                       cfg_amo_min,
    output wire [7:0]                       cfg_amo_max,
`ifdef VX_CFG_EXT_FPAMO_ENABLE
    output wire [7:0]                       cfg_amo_inc,
    output wire [7:0]                       cfg_amo_dec,
`endif
    output wire [31:0]                      cfg_amo_complete_tx
);
`ifndef VX_CFG_EXT_DXA_ENABLE
    `UNUSED_PARAM (DMA_DW)
    `UNUSED_PARAM (DMA_BW)
`endif
    assign cfg_async_bit    = 8'(DLMEM_ASYNC_BIT);
    assign cfg_async_mb_lsb = 8'(DLMEM_ASYNC_MB_LSB);
    assign cfg_amo_add      = 8'(AMO_OP_ADD);
    assign cfg_amo_xor      = 8'(AMO_OP_XOR);
    assign cfg_amo_or       = 8'(AMO_OP_OR);
    assign cfg_amo_and      = 8'(AMO_OP_AND);
    assign cfg_amo_min      = 8'(AMO_OP_MIN);
    assign cfg_amo_max      = 8'(AMO_OP_MAX);
`ifdef VX_CFG_EXT_FPAMO_ENABLE
    assign cfg_amo_inc      = 8'(AMO_OP_INC);
    assign cfg_amo_dec      = 8'(AMO_OP_DEC);
`endif
    assign cfg_amo_complete_tx = 32'(AMO_OP_MBAR_COMPLETE_TX);
    localparam TAGV_W = LSU_TAG_WIDTH - UUID_WIDTH;
    localparam CNT_W  = `CLOG2(NL + 1);
    localparam ING_WORDS = LMEM_INGRESS_DATA_SIZE / LSU_WORD_SIZE;
    localparam ING_OFF_W = `CLOG2(ING_WORDS);

    `STATIC_ASSERT (ING_WORDS > 1, ("dlmem_ep_top: the ingress slot must hold several words"))
    `STATIC_ASSERT (XW == 64, ("dlmem_ep_top: DLMEM is RV64 only"))
    `STATIC_ASSERT (LSU_ADDR_WIDTH <= 64, ("dlmem_ep_top: address container too small"))
    `STATIC_ASSERT (HART_ID_WIDTH <= 32, ("dlmem_ep_top: hart id container too small"))
    `STATIC_ASSERT (TAGV_W <= 16, ("dlmem_ep_top: tag container too small"))
    `STATIC_ASSERT (NW_WIDTH <= 8 && CNT_W <= 8, ("dlmem_ep_top: wid/count container too small"))
    `STATIC_ASSERT (DLMEM_LMEM_AW <= 32, ("dlmem_ep_top: local address container too small"))
    `STATIC_ASSERT (DLMEM_CORE_W <= 8, ("dlmem_ep_top: dst container too small"))

`ifdef VX_CFG_EXT_DXA_ENABLE
    `STATIC_ASSERT (DMA_BW == DLMEM_LINE_SIZE, ("dlmem_ep_top: the DMA port takes a line"))
`endif

    // The network; its ports are numbered {CPC, TPC, SM in TPC}.

    sm2sm_flit_t [NCC-1:0]   sm_up_flit, sm_dn_flit;
    sm2sm_credit_t [NCC-1:0] sm_up_credit, sm_dn_credit;
    sm2sm_tpc_flit_t [CPCS_PER_GPC-1:0][SM2SM_CPC_LINKS-1:0]       tpc_up_flit, tpc_dn_flit;
    sm2sm_credit_t [CPCS_PER_GPC-1:0][SM2SM_CPC_LINKS-1:0]     tpc_up_credit, tpc_dn_credit;
    sm2sm_cpc_flit_t [CPCS_PER_GPC-1:0][SM2SM_LINKS_PER_CPC-1:0]   cpc_up_flit, cpc_dn_flit;
    sm2sm_credit_t [CPCS_PER_GPC-1:0][SM2SM_LINKS_PER_CPC-1:0] cpc_up_credit, cpc_dn_credit;

    for (genvar i = 0; i < CPCS_PER_GPC; ++i) begin : g_cpc
        for (genvar t = 0; t < TPCS_PER_CPC; ++t) begin : g_tpc
            localparam FIRST_SM   = (i * TPCS_PER_CPC + t) * SMS_PER_TPC;
            localparam FIRST_LINK = t * SM2SM_LINKS_PER_TPC;
            VX_sm2sm_tpc #(
                .INSTANCE_ID ($sformatf("cpc%0d-tpc%0d", i, t))
            ) tpc (
                .clk          (clk),
                .reset        (reset),
                .dn_up_flit   (sm_up_flit[FIRST_SM +: SMS_PER_TPC]),
                .dn_up_credit (sm_up_credit[FIRST_SM +: SMS_PER_TPC]),
                .dn_dn_flit   (sm_dn_flit[FIRST_SM +: SMS_PER_TPC]),
                .dn_dn_credit (sm_dn_credit[FIRST_SM +: SMS_PER_TPC]),
                .up_up_flit   (tpc_up_flit[i][FIRST_LINK +: SM2SM_LINKS_PER_TPC]),
                .up_up_credit (tpc_up_credit[i][FIRST_LINK +: SM2SM_LINKS_PER_TPC]),
                .up_dn_flit   (tpc_dn_flit[i][FIRST_LINK +: SM2SM_LINKS_PER_TPC]),
                .up_dn_credit (tpc_dn_credit[i][FIRST_LINK +: SM2SM_LINKS_PER_TPC])
            );
        end

        VX_sm2sm_cpc #(
            .INSTANCE_ID ($sformatf("cpc%0d", i))
        ) cpc (
            .clk          (clk),
            .reset        (reset),
            .dn_up_flit   (tpc_up_flit[i]),
            .dn_up_credit (tpc_up_credit[i]),
            .dn_dn_flit   (tpc_dn_flit[i]),
            .dn_dn_credit (tpc_dn_credit[i]),
            .up_up_flit   (cpc_up_flit[i]),
            .up_up_credit (cpc_up_credit[i]),
            .up_dn_flit   (cpc_dn_flit[i]),
            .up_dn_credit (cpc_dn_credit[i])
        );
    end

    VX_sm2sm_gpc #(
        .INSTANCE_ID ("gpc")
    ) gpc (
        .clk          (clk),
        .reset        (reset),
        .dn_up_flit   (cpc_up_flit),
        .dn_up_credit (cpc_up_credit),
        .dn_dn_flit   (cpc_dn_flit),
        .dn_dn_credit (cpc_dn_credit)
    );

    for (genvar c = 0; c < NCC; ++c) begin : g_cores

        // LSU ports

        VX_lsu_mem_if #(
            .NUM_LANES (NL),
            .DATA_SIZE (WS),
            .TAG_WIDTH (LSU_TAG_WIDTH)
        ) lsu_if[NB]();

        for (genvar b = 0; b < NB; ++b) begin : g_blocks
            localparam p = c * NB + b;

            for (genvar l = 0; l < NL; ++l) begin : g_lanes
                mem_bus_attr_t attr;
                always @(*) begin
                    attr = '0;
                    attr.amo.amo_valid    = lsu_req_amo[p][l];
                    attr.amo.amo_op       = amo_op_e'(lsu_req_amo_op[p][l]);
                    attr.amo.amo_unsigned = lsu_req_amo_unsigned[p][l];
                    attr.amo.hart_id      = HART_ID_WIDTH'(lsu_req_hart_id[p][l]);
                `ifdef VX_CFG_EXT_ZACAS_ENABLE
                    attr.amo.amo_cmp      = lsu_req_amo_cmp[p][l];
                `endif
                end
                assign lsu_if[b].req_data.user[l] = attr;
                assign lsu_if[b].req_data.addr[l] = LSU_ADDR_WIDTH'(lsu_req_addr[p][l]);
                `UNUSED_VAR (lsu_req_addr[p][l])
                `UNUSED_VAR (lsu_req_hart_id[p][l])
            `ifndef VX_CFG_EXT_ZACAS_ENABLE
                `UNUSED_VAR (lsu_req_amo_cmp[p][l])
            `endif
            end

            assign lsu_if[b].req_valid       = lsu_req_valid[p];
            assign lsu_if[b].req_data.rw     = lsu_req_rw[p];
            assign lsu_if[b].req_data.mask   = lsu_req_mask[p];
            assign lsu_if[b].req_data.data   = lsu_req_data[p];
            assign lsu_if[b].req_data.byteen = lsu_req_byteen[p];
            assign lsu_if[b].req_data.tag    = {UUID_WIDTH'(0), TAGV_W'(lsu_req_tag[p])};
            assign lsu_req_ready[p] = lsu_if[b].req_ready;
            `UNUSED_VAR (lsu_req_tag[p])

            assign lsu_rsp_valid[p] = lsu_if[b].rsp_valid;
            assign lsu_rsp_mask[p]  = lsu_if[b].rsp_data.mask;
            assign lsu_rsp_data[p]  = lsu_if[b].rsp_data.data;
            assign lsu_rsp_tag[p]   = 16'(lsu_if[b].rsp_data.tag.value);
            assign lsu_if[b].rsp_ready = lsu_rsp_ready[p];
            `UNUSED_VAR (lsu_if[b].rsp_data.tag.uuid)
        end

        // Network attachments

        VX_dlmem_bus_if #(
            .DATAW (DLMEM_REQ_DATAW),
            .DST_W (DLMEM_CORE_W)
        ) req_out_if();

        VX_dlmem_bus_if #(
            .DATAW (DLMEM_ARR_DATAW),
            .DST_W (DLMEM_CORE_W)
        ) req_in_if();

        VX_dlmem_bus_if #(
            .DATAW (DLMEM_RSP_DATAW),
            .DST_W (DLMEM_CORE_W)
        ) rsp_out_if();

        VX_dlmem_bus_if #(
            .DATAW (DLMEM_RSP_DATAW),
            .DST_W (DLMEM_CORE_W)
        ) rsp_in_if();

    `ifdef VX_CFG_EXT_DXA_ENABLE
        VX_dlmem_bus_if #(
            .DATAW (DLMEM_LINE_DATAW),
            .DST_W (DLMEM_CORE_W)
        ) line_if();

        dlmem_line_pkt_t line_pkt;
        always @(*) begin
            line_pkt           = '0;
            line_pkt.src       = DLMEM_CORE_W'(c);
            line_pkt.slot      = DLMEM_TAG_W'(line_slot[c]);
            line_pkt.line      = DLMEM_LINE_AW'(line_addr[c]);
            line_pkt.byteen    = line_byteen[c];
            line_pkt.data      = line_data[c];
            line_pkt.mbar_addr = DLMEM_LMEM_AW'(line_mbar[c]);
        end
        assign line_if.valid = line_valid[c];
        assign line_if.data  = line_pkt;
        assign line_if.dst   = DLMEM_CORE_W'(line_dst[c]);
        assign line_ready[c] = line_if.ready;
        `UNUSED_VAR (line_slot[c])
        `UNUSED_VAR (line_addr[c])
        `UNUSED_VAR (line_mbar[c])
        `UNUSED_VAR (line_dst[c])
    `endif

        localparam PORT = 32'(sm2sm_port(c));

        VX_sm2sm_port #(
            .INSTANCE_ID ($sformatf("sm2sm-port%0d", c)),
            .CORE_ID     (c)
        ) port (
            .clk        (clk),
            .reset      (reset),
            .req_in_if  (req_out_if),
        `ifdef VX_CFG_EXT_DXA_ENABLE
            .line_in_if (line_if),
        `endif
            .rsp_in_if  (rsp_out_if),
            .req_out_if (req_in_if),
            .rsp_out_if (rsp_in_if),
            .up_flit    (sm_up_flit[PORT]),
            .up_credit  (sm_up_credit[PORT]),
            .dn_flit    (sm_dn_flit[PORT]),
            .dn_credit  (sm_dn_credit[PORT]),
            .empty      (port_empty[c])
        );

        // Endpoints

        wire                   phase;
        wire                   sent_valid_w;
        wire [NW_WIDTH-1:0]    sent_wid_w;
        wire                   ack_valid, ack_phase;
        wire [DLMEM_ACK_W-1:0] ack_count;

        VX_dlmem_egress #(
            .INSTANCE_ID   ($sformatf("dlmem-egress%0d", c)),
            .CORE_ID       (c),
            .NUM_BLOCKS    (NB),
            .NUM_LANES     (NL),
            .LRSC_ASSERT   (LRSC_ASSERT),
            .OUT_BUF       (OUT_BUF)
        ) egress (
            .clk        (clk),
            .reset      (reset),
            .lsu_in_if  (lsu_if),
            .req_out_if (req_out_if),
            .rsp_in_if  (rsp_in_if),
            .phase      (phase),
            .sent_valid (sent_valid_w),
            .sent_wid   (sent_wid_w),
            .ack_valid  (ack_valid),
            .ack_phase  (ack_phase),
            .ack_count  (ack_count),
            // The bench's tracker counts stores only, which are done as they leave.
            `UNUSED_PIN (done_valid),
            `UNUSED_PIN (done_wid),
            .empty      (egress_empty[c])
        );

        VX_mem_bus_if #(
            .DATA_SIZE  (LMEM_INGRESS_DATA_SIZE),
            .TAG_WIDTH  (LSU_TAG_WIDTH),
            .ADDR_WIDTH (DLMEM_LMEM_AW - ING_OFF_W)
        ) lmem_bus_if();

    `ifdef VX_CFG_EXT_DXA_ENABLE
        VX_mem_bus_if #(
            .DATA_SIZE  (LMEM_DMA_DATA_SIZE),
            .TAG_WIDTH  (DXA_LMEM_TAG_W),
            .ATTR_WIDTH (DXA_LMEM_ATTR_W),
            .ADDR_WIDTH (LMEM_DMA_ADDR_WIDTH)
        ) dma_if();

        dxa_lmem_attr_t dma_attr;
        assign dma_attr = dxa_lmem_attr_t'(dma_if.req_data.attr);

        assign dma_valid[c]    = dma_if.req_valid;
        assign dma_addr[c]     = 32'(dma_if.req_data.addr);
        assign dma_data[c]     = dma_if.req_data.data;
        assign dma_byteen[c]   = dma_if.req_data.byteen;
        assign dma_slot[c]     = 8'(dma_attr.slot);
        assign dma_remote[c]   = dma_attr.remote && dma_if.req_data.rw;
        assign dma_if.req_ready = dma_ready[c];
        assign dma_if.rsp_valid = 1'b0;
        assign dma_if.rsp_data  = '0;
        `UNUSED_VAR (dma_attr)
        `UNUSED_VAR (dma_if.req_data.tag)
        `UNUSED_VAR (dma_if.rsp_ready)
    `endif

        VX_dlmem_ingress #(
            .INSTANCE_ID ($sformatf("dlmem-ingress%0d", c)),
            .OUT_BUF     (OUT_BUF)
        ) ingress (
            .clk         (clk),
            .reset       (reset),
            .req_in_if   (req_in_if),
            .lmem_bus_if (lmem_bus_if),
            .rsp_out_if  (rsp_out_if),
        `ifdef VX_CFG_EXT_DXA_ENABLE
            .slot_valid  (slot_valid[c]),
            .dma_out_if  (dma_if),
        `endif
            .empty       (ingress_empty[c])
        );

        // The port carries one 8-B word in a 32-B slot; the bench sees the word.
        wire [ING_OFF_W-1:0] req_word;
        wire [ING_WORDS-1:0] req_word_be;
        for (genvar w = 0; w < ING_WORDS; ++w) begin : g_word_be
            assign req_word_be[w] = (lmem_bus_if.req_data.byteen[w * WS +: WS] != 0);
        end
        VX_onehot_encoder #(
            .N (ING_WORDS)
        ) word_enc (
            .data_in   (req_word_be),
            .data_out  (req_word),
            `UNUSED_PIN (valid_out)
        );
        `RUNTIME_ASSERT (~lmem_bus_if.req_valid || $onehot(req_word_be),
            ("%t: dlmem_ep_top: core %0d's ingress slot carries %0d words", $time, c, $countones(req_word_be)))

        // A response holds its word only at the request's place in the slot.
        reg [(1 << TAGV_W)-1:0][ING_OFF_W-1:0] rsp_word_r;
        always @(posedge clk) begin
            if (lmem_bus_if.req_valid && lmem_bus_if.req_ready) begin
                rsp_word_r[lmem_bus_if.req_data.tag.value] <= req_word;
            end
        end
        reg [LMEM_INGRESS_DATA_SIZE*8-1:0] rsp_slot;
        always @(*) begin
            rsp_slot = {ING_WORDS{64'hbaadf00dbaadf00d}};
            rsp_slot[rsp_word_r[TAGV_W'(lmem_rsp_tag[c])] * XW +: XW] = lmem_rsp_data[c];
        end

        mem_bus_attr_t lmem_attr;
        assign lmem_attr = mem_bus_attr_t'(lmem_bus_if.req_data.attr);

        assign lmem_req_valid[c]        = lmem_bus_if.req_valid;
        assign lmem_req_rw[c]           = lmem_bus_if.req_data.rw;
        assign lmem_req_addr[c]         = 32'({lmem_bus_if.req_data.addr, req_word});
        assign lmem_req_data[c]         = lmem_bus_if.req_data.data[req_word * XW +: XW];
        assign lmem_req_byteen[c]       = lmem_bus_if.req_data.byteen[req_word * WS +: WS];
        assign lmem_req_local[c]        = lmem_attr.is_addr_local;
        assign lmem_req_amo[c]          = lmem_attr.amo.amo_valid;
        assign lmem_req_amo_op[c]       = lmem_attr.amo.amo_op;
        assign lmem_req_amo_unsigned[c] = lmem_attr.amo.amo_unsigned;
    `ifdef VX_CFG_EXT_ZACAS_ENABLE
        assign lmem_req_amo_cmp[c]      = lmem_attr.amo.amo_cmp;
    `else
        assign lmem_req_amo_cmp[c]      = '0;
    `endif
        assign lmem_req_hart_id[c]      = 32'(lmem_attr.amo.hart_id);
        assign lmem_req_tag[c]          = 16'(lmem_bus_if.req_data.tag.value);
        assign lmem_bus_if.req_ready    = lmem_req_ready[c];
        `UNUSED_VAR (lmem_attr)
        `UNUSED_VAR (lmem_bus_if.req_data.tag.uuid)

        assign lmem_bus_if.rsp_valid          = lmem_rsp_valid[c];
        assign lmem_bus_if.rsp_data.data      = rsp_slot;
        assign lmem_bus_if.rsp_data.tag       = {UUID_WIDTH'(0), TAGV_W'(lmem_rsp_tag[c])};
        assign lmem_rsp_ready[c] = lmem_bus_if.rsp_ready;
        `UNUSED_VAR (lmem_rsp_tag[c])

        // Store tracker

        wire [NB-1:0]                inc_valid_w;
        wire [NB-1:0][NW_WIDTH-1:0]  inc_wid_w;
        wire [NB-1:0][CNT_W-1:0]     inc_cnt_w;
        for (genvar b = 0; b < NB; ++b) begin : g_inc
            assign inc_valid_w[b] = wt_inc_valid[c * NB + b];
            assign inc_wid_w[b]   = NW_WIDTH'(wt_inc_wid[c * NB + b]);
            assign inc_cnt_w[b]   = CNT_W'(wt_inc_cnt[c * NB + b]);
            `UNUSED_VAR (wt_inc_wid[c * NB + b])
            `UNUSED_VAR (wt_inc_cnt[c * NB + b])
        end

        VX_dlmem_wtrack #(
            .NUM_INC (NB)
        ) wtrack (
            .clk       (clk),
            .reset     (reset),
            .inc_valid (inc_valid_w),
            .inc_wid   (inc_wid_w),
            .inc_cnt   (inc_cnt_w),
            .dec_valid (sent_valid_w),
            .dec_wid   (sent_wid_w),
            .dec_cnt   (CNT_W'(1)),
            .drained   (drained[c]),
            .empty     (wtrack_empty[c])
        );

        wire [NB-1:0] rel_grant = rel_granted[c * NB +: NB];

        VX_dlmem_release #(
            .INSTANCE_ID ($sformatf("dlmem-release%0d", c)),
            .NUM_REQS    (NB)
        ) release_unit (
            .clk        (clk),
            .reset      (reset),
            .request    (rel_request[c * NB +: NB]),
            .leave      (rel_request[c * NB +: NB] & rel_grant),
            .granted    (rel_granted[c * NB +: NB]),
            .exiting    (1'b0),
            .warp_clean (warp_clean[c]),
            .phase      (phase),
            .sent_valid (sent_valid_w),
            .sent_wid   (sent_wid_w),
            .ack_valid  (ack_valid),
            .ack_phase  (ack_phase),
            .ack_count  (ack_count),
            .empty      (release_empty[c])
        );

        // Observation

        dlmem_req_pkt_t req_inj_pkt;
        dlmem_rsp_pkt_t rsp_inj_pkt, rsp_ej_pkt;
        assign req_inj_pkt = dlmem_req_pkt_t'(req_out_if.data);
        assign rsp_inj_pkt = dlmem_rsp_pkt_t'(rsp_out_if.data);
        assign rsp_ej_pkt  = dlmem_rsp_pkt_t'(rsp_in_if.data);
        `UNUSED_VAR (req_inj_pkt)
        `UNUSED_VAR (rsp_inj_pkt)
        `UNUSED_VAR (rsp_ej_pkt)

        assign sent_valid[c]   = sent_valid_w;
        assign sent_wid[c]     = 8'(sent_wid_w);
        assign req_inj_fire[c] = req_out_if.valid && req_out_if.ready;
        assign req_inj_op[c]   = req_inj_pkt.op;
        assign req_inj_dst[c]  = 8'(req_out_if.dst);
        assign req_ej_fire[c]  = req_in_if.valid && req_in_if.ready;
        assign rsp_inj_fire[c] = rsp_out_if.valid && rsp_out_if.ready;
        assign rsp_inj_ack[c]  = rsp_inj_pkt.ack;
        assign rsp_ej_fire[c]  = rsp_in_if.valid && rsp_in_if.ready;
        assign rsp_ej_ack[c]   = rsp_ej_pkt.ack;
        assign rsp_ej_ready[c] = rsp_in_if.ready;
    end

endmodule
