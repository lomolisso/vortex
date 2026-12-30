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

// The memory ports of one requester through both adapters, back to back over a
// request link and a reply link per port.
module VX_noc_mem_path import VX_gpu_pkg::*, VX_noc_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter NUM_PORTS    = 1,
    parameter DATA_SIZE    = 64,
    parameter TAG_IN_WIDTH  = UUID_WIDTH + 1,
    parameter TAG_OUT_WIDTH = UUID_WIDTH + 1,
    parameter CORE_BASE    = 0,     // the SMs behind these ports
    parameter CORES        = 1,
    parameter SER          = `VX_CFG_NOC_LINK_SER,
    parameter STAGES       = `VX_CFG_NOC_LINK_STAGES,
    parameter CLK_DIV      = `VX_CFG_NOC_LINK_CLK_DIV,
    parameter CLK_MUL      = `VX_CFG_NOC_LINK_CLK_MUL
) (
    input  wire          clk,
    input  wire          reset,

    VX_mem_bus_if.slave  sm_bus_if [NUM_PORTS],
    VX_mem_bus_if.master l2_bus_if [NUM_PORTS],

    output wire          busy       // a request or a reply is on its way
);
    localparam REQ_CREDITS = noc_link_credits(SER, CLK_DIV, CLK_MUL, STAGES, NOC_REQ_MAX_LEN);
    localparam RSP_CREDITS = noc_link_credits(SER, CLK_DIV, CLK_MUL, STAGES, 1);

    wire [NUM_PORTS-1:0] sm_valid, sm_fence, sm_go;
    wire [NUM_PORTS-1:0] req_empty, rsp_empty;

    for (genvar p = 0; p < NUM_PORTS; ++p) begin : g_ports
        wire sm_head, sm_tail, sm_ready;
        noc_req_flit_t sm_flit;
        wire sm_rsp_valid, sm_rsp_ready;
        noc_rsp_flit_t sm_rsp_flit;

        VX_mem_to_link #(
            .INSTANCE_ID (`SFORMATF(("%s-near%0d", INSTANCE_ID, p))),
            .DATA_SIZE   (DATA_SIZE),
            .TAG_WIDTH   (TAG_IN_WIDTH),
            .CORE_BASE   (CORE_BASE),
            .CORES       (CORES)
        ) near (
            .clk       (clk),
            .reset     (reset),
            .bus_if    (sm_bus_if[p]),
            .req_valid (sm_valid[p]),
            .req_head  (sm_head),
            .req_tail  (sm_tail),
            .req_flit  (sm_flit),
            .req_ready (sm_ready && sm_go[p]),
            .req_fence (sm_fence[p]),
            .rsp_valid (sm_rsp_valid),
            .rsp_flit  (sm_rsp_flit),
            .rsp_ready (sm_rsp_ready)
        );

        wire l2_valid, l2_head, l2_tail, l2_ready;
        noc_req_flit_t l2_flit;

        VX_link #(
            .INSTANCE_ID (`SFORMATF(("%s-req%0d", INSTANCE_ID, p))),
            .DATAW   ($bits(noc_req_flit_t)),
            .SER     (SER),
            .CLK_DIV (CLK_DIV),
            .CLK_MUL (CLK_MUL),
            .STAGES  (STAGES),
            .CREDITS (16'(REQ_CREDITS)),
            .MAX_LEN (16'(NOC_REQ_MAX_LEN))
        ) req_link (
            .clk       (clk),
            .reset     (reset),
            .in_valid  (sm_valid[p] && sm_go[p]),
            .in_head   (sm_head),
            .in_tail   (sm_tail),
            .in_data   (sm_flit),
            .in_ready  (sm_ready),
            .empty     (req_empty[p]),
            .out_valid (l2_valid),
            .out_head  (l2_head),
            .out_tail  (l2_tail),
            .out_data  (l2_flit),
            .out_ready (l2_ready)
        );

        wire l2_rsp_valid, l2_rsp_ready;
        noc_rsp_flit_t l2_rsp_flit;

        VX_link_to_mem #(
            .INSTANCE_ID (`SFORMATF(("%s-far%0d", INSTANCE_ID, p))),
            .DATA_SIZE   (DATA_SIZE),
            .TAG_WIDTH   (TAG_OUT_WIDTH)
        ) far (
            .clk       (clk),
            .reset     (reset),
            .req_valid (l2_valid),
            .req_head  (l2_head),
            .req_tail  (l2_tail),
            .req_flit  (l2_flit),
            .req_ready (l2_ready),
            .rsp_valid (l2_rsp_valid),
            .rsp_flit  (l2_rsp_flit),
            .rsp_ready (l2_rsp_ready),
            .bus_if    (l2_bus_if[p])
        );

        VX_link #(
            .INSTANCE_ID (`SFORMATF(("%s-rsp%0d", INSTANCE_ID, p))),
            .DATAW   ($bits(noc_rsp_flit_t)),
            .SER     (SER),
            .CLK_DIV (CLK_DIV),
            .CLK_MUL (CLK_MUL),
            .STAGES  (STAGES),
            .CREDITS (16'(RSP_CREDITS)),
            .MAX_LEN (16'd1)
        ) rsp_link (
            .clk       (clk),
            .reset     (reset),
            .in_valid  (l2_rsp_valid),
            .in_head   (1'b1),
            .in_tail   (1'b1),
            .in_data   (l2_rsp_flit),
            .in_ready  (l2_rsp_ready),
            .empty     (rsp_empty[p]),
            .out_valid (sm_rsp_valid),
            `UNUSED_PIN (out_head),
            `UNUSED_PIN (out_tail),
            .out_data  (sm_rsp_flit),
            .out_ready (sm_rsp_ready)
        );
    end

    // A requester that spreads its lines over several ports has several links,
    // and only the L2's inputs put its stores in order: its fence leaves alone,
    // once everything it sent before has been taken there.
    if (NUM_PORTS > 1) begin : g_fence
        reg  [NUM_PORTS-1:0] open_r;    // inside a packet
        wire any_fence = (| sm_fence);
        wire still     = (& req_empty) && ~(| open_r);
        for (genvar p = 0; p < NUM_PORTS; ++p) begin : g_go
            assign sm_go[p] = open_r[p] || ~any_fence || (sm_fence[p] && still);
            always @(posedge clk) begin
                if (reset) begin
                    open_r[p] <= 1'b0;
                end else if (sm_valid[p] && sm_go[p]) begin
                    open_r[p] <= ~(g_ports[p].sm_ready && g_ports[p].sm_tail);
                end
            end
        end
    end else begin : g_no_fence
        assign sm_go = '1;
        `UNUSED_VAR (sm_fence)
    end

    assign busy = (| sm_valid) || ~(& req_empty) || ~(& rsp_empty);

endmodule
