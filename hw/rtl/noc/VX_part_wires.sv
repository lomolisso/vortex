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

// The wires of one direction between two ports: what `from` drives reaches `to`
// some link cycles later. The data goes with it, the credits are for the data
// that comes the other way.
module VX_part_wires import VX_noc_pkg::*, VX_part_pkg::*; (
    input  wire         clk,
    input  wire         reset,
    input  part_wires_t from,
    output part_wires_t to
);
    // A credit wire has the length and the clock of the data wires that it
    // belongs to.
    VX_link_wires #(
        .DATAW   ($bits(part_req_beat_t) - 1),
        .CLK_DIV (PART_REQ_CLK_DIV),
        .CLK_MUL (PART_REQ_CLK_MUL),
        .STAGES  (PART_REQ_STAGES)
    ) requests (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (from.req.valid),
        .in_data    ({from.req.cls, from.req.head, from.req.tail, from.req.data}),
        .out_valid  (to.req.valid),
        .out_data   ({to.req.cls, to.req.head, to.req.tail, to.req.data}),
        .in_credit  (from.req_credit),
        .out_credit (to.req_credit)
    );

    VX_link_wires #(
        .DATAW   ($bits(part_rsp_beat_t) - 1),
        .CLK_DIV (PART_RSP_CLK_DIV),
        .CLK_MUL (PART_RSP_CLK_MUL),
        .STAGES  (PART_RSP_STAGES)
    ) replies (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (from.rsp.valid),
        .in_data    ({from.rsp.cls, from.rsp.head, from.rsp.tail, from.rsp.data}),
        .out_valid  (to.rsp.valid),
        .out_data   ({to.rsp.cls, to.rsp.head, to.rsp.tail, to.rsp.data}),
        .in_credit  (from.rsp_credit),
        .out_credit (to.rsp_credit)
    );

endmodule
