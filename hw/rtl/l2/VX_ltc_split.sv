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

// Behind one slice of an LTC: its channel of the memory controller, and its
// lane to the hub with everything that is not DRAM, system memory and device
// registers. Requests stay in order, so one that waits for the hub holds up
// those behind it; the hub must take them without waiting for DRAM. Answers
// come in turns.
//
// sim/simx/mem/ltc_lane.h is this design in C++.
module VX_ltc_split import VX_noc_pkg::*, VX_l2_pkg::*; (
    input  wire         clk,
    input  wire         reset,

    // The slice's memory port.
    input  wire         mem_req_valid,
    input  wire         mem_req_head,
    input  wire         mem_req_tail,
    input  l2_mem_req_t mem_req,
    output wire         mem_req_ready,

    output wire         mem_rsp_valid,
    output l2_mem_rsp_t mem_rsp,
    input  wire         mem_rsp_ready,

    output wire         dram_req_valid,
    output wire         dram_req_head,
    output wire         dram_req_tail,
    output l2_mem_req_t dram_req,
    input  wire         dram_req_ready,

    input  wire         dram_rsp_valid,
    input  l2_mem_rsp_t dram_rsp,
    output wire         dram_rsp_ready,

    output wire         hub_req_valid,
    output wire         hub_req_head,
    output wire         hub_req_tail,
    output l2_mem_req_t hub_req,
    input  wire         hub_req_ready,

    input  wire         hub_rsp_valid,
    input  l2_mem_rsp_t hub_rsp,
    output wire         hub_rsp_ready
);
    // The slice marks its requests in the lowest bits of their tag.
    wire to_hub = (mem_req.hdr.tag[$bits(l2_mem_e)-1:0] == L2_MEM_IO);

    assign dram_req_valid = mem_req_valid && ~to_hub;
    assign dram_req_head  = mem_req_head;
    assign dram_req_tail  = mem_req_tail;
    assign dram_req       = mem_req;

    assign hub_req_valid  = mem_req_valid && to_hub;
    assign hub_req_head   = mem_req_head;
    assign hub_req_tail   = mem_req_tail;
    assign hub_req        = mem_req;

    assign mem_req_ready  = to_hub ? hub_req_ready : dram_req_ready;

    VX_part_merge #(
        .DATAW  ($bits(l2_mem_rsp_t)),
        .INPUTS (2)
    ) answers (
        .clk        (clk),
        .reset      (reset),
        .in_valid   ({hub_rsp_valid, dram_rsp_valid}),
        .in_tail    (2'b11),
        .in_data    ({hub_rsp, dram_rsp}),
        .in_ready   ({hub_rsp_ready, dram_rsp_ready}),
        .out_valid  (mem_rsp_valid),
        `UNUSED_PIN (out_tail),
        .out_data   (mem_rsp),
        .out_ready  (mem_rsp_ready)
    );

endmodule
