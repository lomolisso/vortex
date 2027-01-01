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

// Both ends of the acknowledgement of stores into other SMs, side by side; the
// bench carries stores and acknowledgements between them.
module VX_dlmem_release_top import VX_gpu_pkg::*, VX_dlmem_pkg::*; #(
    parameter NUM_REQS = 3
) (
    input  wire         clk,
    input  wire         reset,

    output wire [31:0]  num_reqs,
    output wire [31:0]  num_warps,
    output wire [31:0]  num_srcs,
    output wire [31:0]  threshold,
    output wire [31:0]  flush,
    output wire [31:0]  cycle,      // since reset

    input  wire [31:0]  request,
    input  wire [31:0]  leave,
    input  wire         exiting,
    input  wire         sent_valid,
    input  wire [31:0]  sent_wid,
    input  wire         rel_ack_valid,
    input  wire         rel_ack_phase,
    input  wire [31:0]  rel_ack_count,
    output wire [31:0]  granted,
    output wire [31:0]  warp_clean,
    output wire         phase,
    output wire         rel_empty,

    input  wire         store_valid,
    input  wire [31:0]  store_src,
    input  wire         store_phase,
    output wire         store_ready,
    output wire         ack_valid,
    output wire [31:0]  ack_dst,
    output wire         ack_phase,
    output wire [31:0]  ack_count,
    input  wire         ack_ready,
    output wire         acks_empty
);
    `STATIC_ASSERT (`VX_CFG_NUM_WARPS <= 32, ("a warp mask of more than 32 bits"))

    reg [31:0] cycle_r;
    always @(posedge clk) begin
        cycle_r <= reset ? '0 : (cycle_r + 1);
    end

    assign cycle     = cycle_r;
    assign num_reqs  = NUM_REQS;
    assign num_warps = `VX_CFG_NUM_WARPS;
    assign num_srcs  = DLMEM_NCC;
    assign threshold = `VX_CFG_DSM_ACK_THRESHOLD;
    assign flush     = `VX_CFG_DSM_ACK_FLUSH;

    wire [NUM_REQS-1:0]          granted_w;
    wire [`VX_CFG_NUM_WARPS-1:0] warp_clean_w;
    wire [DLMEM_CORE_W-1:0]      ack_dst_w;
    wire [DLMEM_ACK_W-1:0]       ack_count_w;
    assign granted    = 32'(granted_w);
    assign warp_clean = 32'(warp_clean_w);
    assign ack_dst    = 32'(ack_dst_w);
    assign ack_count  = 32'(ack_count_w);
    `UNUSED_VAR ({request, leave, sent_wid, rel_ack_count, store_src})

    VX_dlmem_release #(
        .INSTANCE_ID ("release"),
        .NUM_REQS    (NUM_REQS)
    ) release_unit (
        .clk        (clk),
        .reset      (reset),
        .request    (request[NUM_REQS-1:0]),
        .leave      (leave[NUM_REQS-1:0]),
        .granted    (granted_w),
        .exiting    (exiting),
        .warp_clean (warp_clean_w),
        .phase      (phase),
        .sent_valid (sent_valid),
        .sent_wid   (sent_wid[NW_WIDTH-1:0]),
        .ack_valid  (rel_ack_valid),
        .ack_phase  (rel_ack_phase),
        .ack_count  (rel_ack_count[DLMEM_ACK_W-1:0]),
        .empty      (rel_empty)
    );

    VX_dlmem_acks #(
        .INSTANCE_ID ("acks")
    ) acks (
        .clk         (clk),
        .reset       (reset),
        .store_valid (store_valid),
        .store_src   (store_src[DLMEM_CORE_W-1:0]),
        .store_phase (store_phase),
        .store_ready (store_ready),
        .ack_valid   (ack_valid),
        .ack_dst     (ack_dst_w),
        .ack_phase   (ack_phase),
        .ack_count   (ack_count_w),
        .ack_ready   (ack_ready),
        .empty       (acks_empty)
    );

endmodule
