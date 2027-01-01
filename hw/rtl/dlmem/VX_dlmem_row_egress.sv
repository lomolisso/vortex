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

`ifdef VX_CFG_EXT_DXA_ENABLE

// An SM's TMA engine towards other SMs. A beat of a remote copy holds the bytes
// the copy writes in one line of the target and leaves as one packet with the
// copy's mbarrier; a reduction's element is a packet of its own. A packet goes
// through the SM's network port, which has a register of one packet here.
module VX_dlmem_row_egress import VX_gpu_pkg::*, VX_dlmem_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter TAG_WIDTH = 1
) (
    input wire              clk,
    input wire              reset,

    // A beat of a remote copy: the destination's DMA word address, all banks.
    input  wire                                beat_valid,
    input  wire [LMEM_DMA_ADDR_WIDTH-1:0]      beat_addr,
    input  wire [LMEM_DMA_DATA_SIZE*8-1:0]     beat_data,
    input  wire [LMEM_DMA_DATA_SIZE-1:0]       beat_byteen,
    input  dxa_lmem_attr_t                     beat_attr,
    input  wire [TAG_WIDTH-1:0]                beat_tag,
    output wire                                beat_ready,

    input  wire                                amo_valid,
    input  dlmem_req_pkt_t                     amo_pkt,
    input  wire [DLMEM_CORE_W-1:0]             amo_dst,
    output wire                                amo_ready,

    VX_dlmem_bus_if.master                     row_out_if
);
    `UNUSED_SPARAM (INSTANCE_ID)

    `STATIC_ASSERT (LMEM_DMA_DATA_SIZE == DLMEM_LINE_SIZE, ("a beat of the engine is a line"))
    `STATIC_ASSERT (DXA_MBAR_OFF_W == DLMEM_LMEM_AW, ("an mbarrier offset is a DLMEM word address"))

    // The issuing core, the socket's local-memory route of the beat.
    wire [DLMEM_CORE_W-1:0] beat_src;
    if (NC_BITS != 0) begin : g_src
        assign beat_src = DLMEM_CORE_W'(beat_tag[1 +: NC_BITS]);
    end else begin : g_src0
        assign beat_src = '0;
    end

    dlmem_line_pkt_t beat_pkt, amo_line;
    always @(*) begin
        beat_pkt           = '0;
        beat_pkt.src       = beat_src;
        beat_pkt.slot      = DLMEM_TAG_W'(beat_attr.slot);
        beat_pkt.line      = DLMEM_LINE_AW'(beat_addr);
        beat_pkt.byteen    = beat_byteen;
        beat_pkt.data      = beat_data;
        beat_pkt.mbar_addr = DLMEM_LMEM_AW'(beat_attr.payload[DXA_MBAR_OFF_W-1:0]);
    end

    wire [DLMEM_LINE_BITS-1:0] amo_word = amo_pkt.addr[DLMEM_LINE_BITS-1:0];
    always @(*) begin
        amo_line              = '0;
        amo_line.src          = amo_pkt.src;
        amo_line.slot         = amo_pkt.tag;
        amo_line.is_amo       = 1'b1;
        amo_line.amo_op       = amo_pkt.amo_op;
        amo_line.amo_unsigned = amo_pkt.amo_unsigned;
        amo_line.hart_id      = amo_pkt.hart_id;
        amo_line.line         = amo_pkt.addr[DLMEM_LMEM_AW-1:DLMEM_LINE_BITS];
        amo_line.byteen       = DLMEM_LINE_SIZE'(amo_pkt.byteen) << (32'(amo_word) * LSU_WORD_SIZE);
        amo_line.data         = {DLMEM_LINE_WORDS{amo_pkt.data}};
        amo_line.mbar_addr    = amo_pkt.mbar_addr;
    end

    // One packet per cycle, an element ahead of a waiting beat. A beat without
    // bytes has nothing to send.
    wire   out_ready;
    assign amo_ready = out_ready;
    wire   amo_fire  = amo_valid && amo_ready;
    wire   beat_send = beat_valid && (| beat_byteen) && ~amo_fire;
    assign beat_ready = ~amo_fire && (out_ready || (beat_byteen == '0));

    // Refilled in the cycle its packet leaves.
    VX_pipe_buffer #(
        .DATAW (DLMEM_CORE_W + DLMEM_LINE_DATAW)
    ) out_buf (
        .clk       (clk),
        .reset     (reset),
        .valid_in  (amo_fire || beat_send),
        .ready_in  (out_ready),
        .data_in   (amo_fire ? {amo_dst, amo_line} : {DLMEM_CORE_W'(beat_attr.dst_core), beat_pkt}),
        .data_out  ({row_out_if.dst, row_out_if.data}),
        .valid_out (row_out_if.valid),
        .ready_out (row_out_if.ready)
    );

    `UNUSED_VAR (beat_attr)
    `UNUSED_VAR (beat_tag)
    `UNUSED_VAR (amo_pkt)

    `RUNTIME_ASSERT (~beat_valid || beat_attr.mode, ("%t: *** %s: a copy into another SM without an mbarrier", $time, INSTANCE_ID))

`ifdef DBG_TRACE_DXA
    always @(posedge clk) begin
        if (~reset && amo_fire) begin
            $write("DXA_TL,%0d,ROW_AMO,%s,dst=%0d,addr=0x%0h,byteen=0x%0h,mbar=0x%0h\n",
                $time, INSTANCE_ID, amo_dst, amo_pkt.addr, amo_pkt.byteen, amo_pkt.mbar_addr);
        end
        if (~reset && beat_send && beat_ready) begin
            $write("DXA_TL,%0d,ROW_LINE,%s,dst=%0d,slot=%0d,line=0x%0h,byteen=0x%0h,mbar=0x%0h\n",
                $time, INSTANCE_ID, beat_attr.dst_core, beat_attr.slot, beat_pkt.line, beat_byteen, beat_pkt.mbar_addr);
        end
    end
`endif

endmodule

`endif
