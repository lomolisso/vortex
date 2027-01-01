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

// A core's DLMEM ingress: executes remote requests on the core's local memory
// and returns their responses. A request is accepted only into a free slot,
// which reserves its response, so the local-memory response port never stalls
// on the network; slots retire in local-memory completion order. A store that its
// bank has committed is only counted, per sender and phase, and VX_dlmem_acks
// returns the counts now and then. They take the way out before data does, so a
// full counter does not wait behind a stream of loads.
// An access with an mbarrier answers nobody: a complete_tx of its bytes follows
// the access's commit. With a TMA engine a store of that kind, a line of a copy
// or an st.async, goes straight to the local memory's DMA port, which commits it
// as it accepts it, once the older requests to its line are done; its complete_tx
// follows on the other port, so it reaches its bank later, and the bytes of further
// ones for the same mbarrier are added up while it waits. An atomic, or any of them
// without the engine, keeps a slot through both requests.
module VX_dlmem_ingress import VX_gpu_pkg::*, VX_dlmem_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_SLOTS = DLMEM_INGRESS_SLOTS,
    parameter OUT_BUF   = 3
) (
    input wire              clk,
    input wire              reset,

    VX_dlmem_bus_if.slave   req_in_if,
    VX_mem_bus_if.master    lmem_bus_if,
    VX_dlmem_bus_if.master  rsp_out_if,

`ifdef VX_CFG_EXT_DXA_ENABLE
    // The core's occupied CTA slots, and its local memory's DMA port.
    input wire [`VX_CFG_NUM_WARPS-1:0] slot_valid,
    VX_mem_bus_if.master    dma_out_if,
`endif

    output wire             empty
);
    localparam SLOT_W     = `LOG2UP(NUM_SLOTS);
    localparam WORD_W     = LSU_WORD_SIZE * 8;
    // The local memory takes one SM-to-SM slot per request; a lane sits at its offset in it.
    localparam ING_WORDS  = LMEM_INGRESS_DATA_SIZE / LSU_WORD_SIZE;
    localparam OFF_BITS   = `CLOG2(ING_WORDS);
    localparam OFF_W      = `UP(OFF_BITS);
    localparam LMEM_DATAW = 1 + (DLMEM_LMEM_AW - OFF_BITS) + LMEM_INGRESS_DATA_SIZE * 8 + LMEM_INGRESS_DATA_SIZE
                          + MEM_ATTR_WIDTH + LSU_TAG_WIDTH;
    `STATIC_ASSERT (LMEM_INGRESS_DATA_SIZE % LSU_WORD_SIZE == 0, ("dlmem ingress: the slot must be whole LSU words"))
    localparam RSP_DATAW  = DLMEM_CORE_W + DLMEM_RSP_DATAW;

    `STATIC_ASSERT (NUM_SLOTS >= 1, ("invalid parameter"))
    // One more tag bit marks the complete_tx whose response is dropped.
    `STATIC_ASSERT (SLOT_W + 1 <= LSU_TAG_WIDTH - UUID_WIDTH, ("dlmem ingress: local-memory tag too narrow"))

    reg [NUM_SLOTS-1:0]                    busy_r;
    reg [NUM_SLOTS-1:0]                    done_r;
    reg [NUM_SLOTS-1:0]                    ack_r;
    reg [NUM_SLOTS-1:0][DLMEM_CORE_W-1:0]  src_r;
    reg [NUM_SLOTS-1:0][DLMEM_TAG_W-1:0]   tag_r;
    reg [NUM_SLOTS-1:0][WORD_W-1:0]        data_r;
    reg [NUM_SLOTS-1:0][OFF_W-1:0]         off_r;
    reg [NUM_SLOTS-1:0]                    async_r;
    reg [NUM_SLOTS-1:0]                    cx_sent_r;
    reg [NUM_SLOTS-1:0][DLMEM_LMEM_AW-1:0] mbar_addr_r;
    reg [NUM_SLOTS-1:0][`CLOG2(LSU_WORD_SIZE+1)-1:0] bytes_r;

    // Accept into the lowest free slot.

    wire [SLOT_W-1:0] free_idx;
    wire              free_valid;

    VX_priority_encoder #(
        .N (NUM_SLOTS)
    ) free_sel (
        .data_in    (~busy_r),
        `UNUSED_PIN (onehot_out),
        .index_out  (free_idx),
        .valid_out  (free_valid)
    );

    dlmem_arr_pkt_t arr;
    dlmem_req_pkt_t req_pkt;
    assign arr     = dlmem_arr_pkt_t'(req_in_if.data);
    assign req_pkt = arr.word;
    `UNUSED_VAR (arr)
    `UNUSED_VAR (req_pkt)
    `UNUSED_VAR (req_in_if.dst)

    wire cx_valid;
    wire lmem_req_ready;

`ifdef VX_CFG_EXT_DXA_ENABLE
    wire is_line = arr.is_line;

    // The bytes of the lines taken and not yet completed, all of one mbarrier.
    reg                      done_valid_r;
    reg [DLMEM_LMEM_AW-1:0]  done_mbar_r;
    reg [DXA_TX_BYTES_W-1:0] done_bytes_r;

    // The oldest slot's complete_tx goes before the lines'.
    wire done_cx   = done_valid_r && ~cx_valid;
    wire done_fire = done_cx && lmem_req_ready;

    wire lmem_req_valid = req_in_if.valid && ~is_line && free_valid && ~cx_valid && ~done_valid_r;
    wire req_fire = lmem_req_valid && lmem_req_ready;

    // The DMA port is the shorter way: a line waits for the older requests to its own
    // line that the local memory has not performed yet.
    wire [DLMEM_LINE_AW-1:0] req_line = req_pkt.addr[DLMEM_LINE_BITS +: DLMEM_LINE_AW];
    wire [NUM_SLOTS-1:0] older;
    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_older
        reg [DLMEM_LINE_AW-1:0] line_r;
        always @(posedge clk) begin
            if (req_fire && (free_idx == SLOT_W'(s))) begin
                line_r <= req_line;
            end
        end
        assign older[s] = busy_r[s] && ~done_r[s] && (line_r == req_line);
    end

    wire line_ok   = (~done_valid_r || done_fire || (done_mbar_r == req_pkt.mbar_addr)) && (older == '0);
    wire line_fire = dma_out_if.req_valid && dma_out_if.req_ready;

    assign req_in_if.ready = is_line ? (dma_out_if.req_ready && line_ok)
                                     : (free_valid && lmem_req_ready && ~cx_valid && ~done_valid_r);

    // A copy fits the local memory, but lines of several may add up.
    wire [DXA_TX_BYTES_W-1:0] line_bytes = DXA_TX_BYTES_W'($countones(arr.line_byteen));
    wire [DXA_TX_BYTES_W-1:0] done_kept  = (done_valid_r && ~done_fire) ? done_bytes_r : '0;

    always @(posedge clk) begin
        if (reset) begin
            done_valid_r <= 1'b0;
        end else if (line_fire) begin
            done_valid_r <= 1'b1;
        end else if (done_fire) begin
            done_valid_r <= 1'b0;
        end
        if (line_fire) begin
            done_mbar_r  <= req_pkt.mbar_addr;
            done_bytes_r <= done_kept + line_bytes;
        end
    end

    dxa_lmem_attr_t line_attr;
    always @(*) begin
        line_attr        = '0;
        line_attr.slot   = NW_WIDTH'(req_pkt.tag);
        line_attr.remote = 1'b1;
    end

    `STATIC_ASSERT (LMEM_DMA_DATA_SIZE == DLMEM_LINE_SIZE, ("dlmem ingress: the local memory's DMA port must take a whole line"))

    assign dma_out_if.req_valid       = req_in_if.valid && is_line && line_ok;
    assign dma_out_if.req_data.rw     = 1'b1;
    assign dma_out_if.req_data.addr   = $bits(dma_out_if.req_data.addr)'(req_pkt.addr >> DLMEM_LINE_BITS);
    assign dma_out_if.req_data.data   = arr.line_data;
    assign dma_out_if.req_data.byteen = arr.line_byteen;
    assign dma_out_if.req_data.attr   = $bits(dma_out_if.req_data.attr)'(line_attr);
    assign dma_out_if.req_data.tag    = '0;
    assign dma_out_if.rsp_ready       = 1'b1;
    `UNUSED_VAR (dma_out_if.rsp_valid)
    `UNUSED_VAR (dma_out_if.rsp_data)

    `RUNTIME_ASSERT (~(line_fire && ((32'(done_kept) + 32'(line_bytes)) >> DXA_TX_BYTES_W) != 0),
        ("%t: *** %s: too many bytes wait for their complete_tx", $time, INSTANCE_ID))
`else
    wire lmem_req_valid = req_in_if.valid && free_valid && ~cx_valid;
    wire req_fire = lmem_req_valid && lmem_req_ready;

    assign req_in_if.ready = free_valid && lmem_req_ready && ~cx_valid;
`endif

    wire [OFF_W-1:0] req_off;
    if (OFF_BITS != 0) begin : g_req_off
        assign req_off = req_pkt.addr[OFF_BITS-1:0];
    end else begin : g_req_off0
        assign req_off = '0;
    end
    wire [DLMEM_LMEM_AW-OFF_BITS-1:0]    req_slot_addr = req_pkt.addr[DLMEM_LMEM_AW-1:OFF_BITS];
    wire [LMEM_INGRESS_DATA_SIZE*8-1:0]  req_slot_data = {ING_WORDS{req_pkt.data}};
    wire [LMEM_INGRESS_DATA_SIZE-1:0]    req_slot_be   = LMEM_INGRESS_DATA_SIZE'(req_pkt.byteen) << (32'(req_off) * LSU_WORD_SIZE);

    mem_bus_attr_t lmem_attr;
    always @(*) begin
        lmem_attr                  = '0;
        lmem_attr.is_addr_local    = 1'b1;
        lmem_attr.amo.amo_valid    = (req_pkt.op == DLMEM_OP_AMO);
        lmem_attr.amo.amo_op       = req_pkt.amo_op;
        lmem_attr.amo.amo_unsigned = req_pkt.amo_unsigned;
        lmem_attr.amo.hart_id      = req_pkt.hart_id;
    `ifdef VX_CFG_EXT_ZACAS_ENABLE
        lmem_attr.amo.amo_cmp      = req_pkt.amo_cmp;
    `endif
    end

    wire [LSU_TAG_WIDTH-1:0] lmem_tag = {UUID_WIDTH'(0), (LSU_TAG_WIDTH-UUID_WIDTH)'(free_idx)};

    // The oldest completed slot, if async, sends its complete_tx first; new
    // requests wait, and the local memory never waits on the network.
    wire [SLOT_W-1:0] head_slot;
    wire              cpl_empty;
    assign cx_valid = ~cpl_empty && async_r[head_slot] && ~cx_sent_r[head_slot];
    wire cx_fire = cx_valid && lmem_req_ready;

    // A complete_tx, an atomic of hart 0 whose response is dropped: the slot's, or
    // the lines'.
    localparam mem_bus_attr_t CX_ATTR = '{
        is_addr_local: 1'b1,
        amo: '{amo_valid: 1'b1, amo_op: AMO_OP_MBAR_COMPLETE_TX, default: '0},
        default: '0
    };
    wire [LSU_TAG_WIDTH-1:0] cx_tag = {UUID_WIDTH'(0), (LSU_TAG_WIDTH-UUID_WIDTH)'({1'b1, head_slot})};
`ifdef VX_CFG_EXT_DXA_ENABLE
    wire                     any_cx   = cx_valid || done_valid_r;
    wire [DLMEM_LMEM_AW-1:0] cx_addr  = cx_valid ? mbar_addr_r[head_slot] : done_mbar_r;
    wire [WORD_W-1:0]        cx_bytes = cx_valid ? WORD_W'(bytes_r[head_slot]) : WORD_W'(done_bytes_r);
`else
    wire                     any_cx   = cx_valid;
    wire [DLMEM_LMEM_AW-1:0] cx_addr  = mbar_addr_r[head_slot];
    wire [WORD_W-1:0]        cx_bytes = WORD_W'(bytes_r[head_slot]);
`endif
    wire [OFF_W-1:0] cx_off;
    if (OFF_BITS != 0) begin : g_cx_off
        assign cx_off = cx_addr[OFF_BITS-1:0];
    end else begin : g_cx_off0
        assign cx_off = '0;
    end
    wire [DLMEM_LMEM_AW-OFF_BITS-1:0] cx_slot_addr = cx_addr[DLMEM_LMEM_AW-1:OFF_BITS];
    wire [LMEM_INGRESS_DATA_SIZE-1:0] cx_slot_be   = LMEM_INGRESS_DATA_SIZE'({LSU_WORD_SIZE{1'b1}}) << (32'(cx_off) * LSU_WORD_SIZE);

    VX_elastic_buffer #(
        .DATAW   (LMEM_DATAW),
        .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF))
    ) lmem_req_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (lmem_req_valid || any_cx),
        .ready_in  (lmem_req_ready),
        .data_in   (any_cx ? {
            1'b0,
            cx_slot_addr,
            {ING_WORDS{cx_bytes}},
            cx_slot_be,
            MEM_ATTR_WIDTH'(CX_ATTR),
            cx_tag
        } : {
            (req_pkt.op == DLMEM_OP_ST),
            req_slot_addr,
            req_slot_data,
            req_slot_be,
            MEM_ATTR_WIDTH'(lmem_attr),
            lmem_tag
        }),
        .data_out  (lmem_bus_if.req_data),
        .valid_out (lmem_bus_if.req_valid),
        .ready_out (lmem_bus_if.req_ready)
    );

    // Local-memory responses complete their slot; they are never refused.
    // A complete_tx's response completes nothing.

    assign lmem_bus_if.rsp_ready = 1'b1;

    wire [SLOT_W-1:0] rsp_slot = lmem_bus_if.rsp_data.tag.value[SLOT_W-1:0];
    wire rsp_drop = lmem_bus_if.rsp_data.tag.value[SLOT_W];
    wire lmem_rsp_fire = lmem_bus_if.rsp_valid && ~rsp_drop;
    `UNUSED_VAR (lmem_bus_if.rsp_data.tag)

    wire              cpl_full;
    wire              rsp_buf_ready;

    wire                    ack_valid;
    wire [DLMEM_CORE_W-1:0] ack_dst;
    wire                    ack_phase;
    wire [DLMEM_ACK_W-1:0]  ack_count;
    wire                    acks_ready;
    wire                    acks_empty;

    // The slot of the oldest completion retires with its complete_tx, its count
    // or its data.
    wire head_store = ack_r[head_slot];
    wire head_async = async_r[head_slot];
    wire data_send  = ~cpl_empty && ~head_store && ~head_async && ~ack_valid;
    wire retire     = head_async ? (~cpl_empty && (cx_sent_r[head_slot] || cx_fire))
                    : head_store ? (~cpl_empty && acks_ready)
                                 : (data_send && rsp_buf_ready);

    VX_dlmem_acks #(
        .INSTANCE_ID (`SFORMATF(("%s-acks", INSTANCE_ID)))
    ) acks (
        .clk         (clk),
        .reset       (reset),
        .store_valid (~cpl_empty && head_store),
        .store_src   (src_r[head_slot]),
        .store_phase (tag_r[head_slot][0]),
        .store_ready (acks_ready),
        .ack_valid   (ack_valid),
        .ack_dst     (ack_dst),
        .ack_phase   (ack_phase),
        .ack_count   (ack_count),
        .ack_ready   (rsp_buf_ready),
        .empty       (acks_empty)
    );

    VX_fifo_queue #(
        .DATAW (SLOT_W),
        .DEPTH (NUM_SLOTS)
    ) cpl_fifo (
        .clk      (clk),
        .reset    (reset),
        .push     (lmem_rsp_fire),
        .pop      (retire),
        .data_in  (rsp_slot),
        .data_out (head_slot),
        .empty    (cpl_empty),
        .full     (cpl_full),
        `UNUSED_PIN (alm_empty),
        `UNUSED_PIN (alm_full),
        `UNUSED_PIN (size)
    );

    for (genvar s = 0; s < NUM_SLOTS; ++s) begin : g_slots
        wire alloc_s = req_fire && (free_idx == SLOT_W'(s));
        wire done_s  = lmem_rsp_fire && (rsp_slot == SLOT_W'(s));
        wire free_s  = retire && (head_slot == SLOT_W'(s));
        always @(posedge clk) begin
            if (reset) begin
                busy_r[s] <= 1'b0;
                done_r[s] <= 1'b0;
            end else if (alloc_s) begin
                busy_r[s] <= 1'b1;
            end else if (done_s) begin
                done_r[s] <= 1'b1;
            end else if (free_s) begin
                busy_r[s] <= 1'b0;
                done_r[s] <= 1'b0;
            end
            if (alloc_s) begin
                async_r[s]     <= req_pkt.mbar_valid;
                mbar_addr_r[s] <= req_pkt.mbar_addr;
                bytes_r[s]     <= `CLOG2(LSU_WORD_SIZE+1)'($countones(req_pkt.byteen));
                ack_r[s]       <= (req_pkt.op == DLMEM_OP_ST) && ~req_pkt.mbar_valid;
                src_r[s] <= req_pkt.src;
                tag_r[s] <= req_pkt.tag;
                off_r[s]    <= req_off;
            end
            if (alloc_s) begin
                cx_sent_r[s] <= 1'b0;
            end else if (cx_fire && (head_slot == SLOT_W'(s))) begin
                cx_sent_r[s] <= 1'b1;
            end
            if (done_s) begin
                data_r[s] <= lmem_bus_if.rsp_data.data[off_r[s] * WORD_W +: WORD_W];
            end
        end
    end

    // Counts and data go back to their requesters.

    dlmem_rsp_pkt_t rsp_pkt;
    always @(*) begin
        rsp_pkt      = '0;
        rsp_pkt.ack  = ack_valid;
        rsp_pkt.tag  = ack_valid ? DLMEM_TAG_W'(ack_phase) : tag_r[head_slot];
        rsp_pkt.data = ack_valid ? `VX_CFG_XLEN'(ack_count) : data_r[head_slot];
    end

    VX_elastic_buffer #(
        .DATAW   (RSP_DATAW),
        .SIZE    (`TO_OUT_BUF_SIZE(OUT_BUF)),
        .OUT_REG (`TO_OUT_BUF_REG(OUT_BUF))
    ) rsp_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (ack_valid || data_send),
        .ready_in  (rsp_buf_ready),
        .data_in   ({(ack_valid ? ack_dst : src_r[head_slot]), rsp_pkt}),
        .data_out  ({rsp_out_if.dst, rsp_out_if.data}),
        .valid_out (rsp_out_if.valid),
        .ready_out (rsp_out_if.ready)
    );

    assign empty = ~(|busy_r) && acks_empty && ~lmem_bus_if.req_valid && ~rsp_out_if.valid
    `ifdef VX_CFG_EXT_DXA_ENABLE
                && ~done_valid_r
    `endif
                ;

    `RUNTIME_ASSERT (~(lmem_rsp_fire && ((32'(rsp_slot) >= NUM_SLOTS) || ~busy_r[rsp_slot] || done_r[rsp_slot])),
        ("%t: *** %s local-memory response for a free or completed slot: slot=%0d", $time, INSTANCE_ID, rsp_slot))
    `RUNTIME_ASSERT (~(lmem_rsp_fire && cpl_full),
        ("%t: *** %s completion queue overflow", $time, INSTANCE_ID))
    `RUNTIME_ASSERT (~(retire && ~done_r[head_slot]),
        ("%t: *** %s an incomplete slot retires: slot=%0d", $time, INSTANCE_ID, head_slot))
`ifdef DBG_TRACE_MEM
    always @(posedge clk) begin
        if (~reset && req_fire && req_pkt.mbar_valid) begin
            `TRACE(2, ("%t: %s async-acc: src=%0d, addr=0x%0h, mbar=0x%0h, red=%0d, slot=%0d\n", $time, INSTANCE_ID,
                req_pkt.src, req_pkt.addr, req_pkt.mbar_addr, (req_pkt.op == DLMEM_OP_AMO), free_idx))
        end
        if (~reset && cx_fire) begin
            `TRACE(2, ("%t: %s async-cx: mbar=0x%0h, bytes=%0d, slot=%0d\n", $time, INSTANCE_ID,
                mbar_addr_r[head_slot], bytes_r[head_slot], head_slot))
        end
    end
`endif
`ifdef VX_CFG_EXT_DXA_ENABLE
    wire copy_fire = req_in_if.valid && req_in_if.ready && arr.from_tma;
    wire [NW_WIDTH-1:0] copy_slot = NW_WIDTH'(req_pkt.tag);
    `RUNTIME_ASSERT (~(copy_fire && ~slot_valid[copy_slot]),
        ("%t: *** %s DXA write into a retired CTA slot: slot=%0d from core %0d, addr=0x%0h",
         $time, INSTANCE_ID, copy_slot, req_pkt.src, req_pkt.addr))

`ifdef DBG_TRACE_DXA
    always @(posedge clk) begin
        if (~reset && line_fire) begin
            $write("DXA_TL,%0d,ROW_LINE_IN,%s,src=%0d,addr=0x%0h,byteen=0x%0h,slot=%0d,mbar=0x%0h\n",
                $time, INSTANCE_ID, req_pkt.src, req_pkt.addr, arr.line_byteen, copy_slot, req_pkt.mbar_addr);
        end
        if (~reset && done_fire) begin
            $write("DXA_TL,%0d,ROW_CX,%s,mbar=0x%0h,bytes=%0d\n",
                $time, INSTANCE_ID, done_mbar_r, done_bytes_r);
        end
    end
`endif
`endif
    `RUNTIME_ASSERT (~(req_in_if.valid && (req_pkt.op == 2'd3)),
        ("%t: *** %s invalid request opcode", $time, INSTANCE_ID))

endmodule
