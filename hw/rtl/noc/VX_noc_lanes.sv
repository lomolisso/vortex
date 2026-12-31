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

// The lanes between the CPCs and the MPs of a partition: LANES per pair and
// direction, wires with flops that nothing can stall. A die or clock boundary
// between compute and memory cuts these and no others.
//
// Lane k of the pair (c, m) is number m * LANES + k at the CPC and c * LANES + k
// at the MP.
module VX_noc_lanes #(
    parameter NUM_CPCS  = 1,
    parameter NUM_MPS   = 1,
    parameter LANES     = 1,
    parameter STAGES    = 0,
    parameter REQ_BEATW = 1,
    parameter RSP_BEATW = 1,
    parameter REQ_CREDITW = 1,                  // bit 0: a credit; above it whose place it is
    parameter CLK_DIV   = 1,
    parameter CLK_MUL   = 1,
    parameter CL        = NUM_MPS * LANES,      // lanes at one CPC
    parameter ML        = NUM_CPCS * LANES      // and at one MP
) (
    input  wire                                       clk,
    input  wire                                       reset,

    input  wire [NUM_CPCS-1:0][CL-1:0]                cpc_req_valid,
    input  wire [NUM_CPCS-1:0][CL-1:0]                cpc_req_head,
    input  wire [NUM_CPCS-1:0][CL-1:0]                cpc_req_tail,
    input  wire [NUM_CPCS-1:0][CL-1:0][REQ_BEATW-1:0] cpc_req_data,
    output wire [NUM_CPCS-1:0][CL-1:0][REQ_CREDITW-1:0] cpc_req_credit,

    output wire [NUM_MPS-1:0][ML-1:0]                 mp_req_valid,
    output wire [NUM_MPS-1:0][ML-1:0]                 mp_req_head,
    output wire [NUM_MPS-1:0][ML-1:0]                 mp_req_tail,
    output wire [NUM_MPS-1:0][ML-1:0][REQ_BEATW-1:0]  mp_req_data,
    input  wire [NUM_MPS-1:0][ML-1:0][REQ_CREDITW-1:0] mp_req_credit,

    input  wire [NUM_MPS-1:0][ML-1:0]                 mp_rsp_valid,
    input  wire [NUM_MPS-1:0][ML-1:0]                 mp_rsp_head,
    input  wire [NUM_MPS-1:0][ML-1:0]                 mp_rsp_tail,
    input  wire [NUM_MPS-1:0][ML-1:0][RSP_BEATW-1:0]  mp_rsp_data,
    output wire [NUM_MPS-1:0][ML-1:0]                 mp_rsp_credit,

    output wire [NUM_CPCS-1:0][CL-1:0]                cpc_rsp_valid,
    output wire [NUM_CPCS-1:0][CL-1:0]                cpc_rsp_head,
    output wire [NUM_CPCS-1:0][CL-1:0]                cpc_rsp_tail,
    output wire [NUM_CPCS-1:0][CL-1:0][RSP_BEATW-1:0] cpc_rsp_data,
    input  wire [NUM_CPCS-1:0][CL-1:0]                cpc_rsp_credit,

    // A beat on the wires, for counters, in the order of the sending side.
    output wire [NUM_CPCS*CL-1:0]                     req_beat,
    output wire [NUM_MPS*ML-1:0]                      rsp_beat
);
    wire last;
    VX_link_phase #(
        .CLK_DIV (CLK_DIV)
    ) phase (
        .clk   (clk),
        .reset (reset),
        `UNUSED_PIN (first),
        .last  (last)
    );

    for (genvar c = 0; c < NUM_CPCS; ++c) begin : g_cpc
        for (genvar m = 0; m < NUM_MPS; ++m) begin : g_mp
            for (genvar k = 0; k < LANES; ++k) begin : g_lane
                localparam A = m * LANES + k;
                localparam B = c * LANES + k;
                assign req_beat[c * CL + A] = cpc_req_valid[c][A] && last;
                assign rsp_beat[m * ML + B] = mp_rsp_valid[m][B] && last;
                VX_link_wires #(
                    .DATAW   (2 + REQ_BEATW),
                    .CLASSES (REQ_CREDITW),
                    .CLK_DIV (CLK_DIV),
                    .CLK_MUL (CLK_MUL),
                    .STAGES  (STAGES)
                ) req_wires (
                    .clk        (clk),
                    .reset      (reset),
                    .in_valid   (cpc_req_valid[c][A]),
                    .in_data    ({cpc_req_head[c][A], cpc_req_tail[c][A], cpc_req_data[c][A]}),
                    .out_valid  (mp_req_valid[m][B]),
                    .out_data   ({mp_req_head[m][B], mp_req_tail[m][B], mp_req_data[m][B]}),
                    .in_credit  (mp_req_credit[m][B]),
                    .out_credit (cpc_req_credit[c][A])
                );
                VX_link_wires #(
                    .DATAW   (2 + RSP_BEATW),
                    .CLK_DIV (CLK_DIV),
                    .CLK_MUL (CLK_MUL),
                    .STAGES  (STAGES)
                ) rsp_wires (
                    .clk        (clk),
                    .reset      (reset),
                    .in_valid   (mp_rsp_valid[m][B]),
                    .in_data    ({mp_rsp_head[m][B], mp_rsp_tail[m][B], mp_rsp_data[m][B]}),
                    .out_valid  (cpc_rsp_valid[c][A]),
                    .out_data   ({cpc_rsp_head[c][A], cpc_rsp_tail[c][A], cpc_rsp_data[c][A]}),
                    .in_credit  (cpc_rsp_credit[c][A]),
                    .out_credit (mp_rsp_credit[m][B])
                );
            end
        end
    end

endmodule
