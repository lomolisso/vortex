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

`ifndef L2_ENTRIES
`define L2_ENTRIES 64
`endif

// The decision stage alone, for synthesis. Its inputs go straight into
// registers inside; its outputs end in registers here, as they do in a lane.
module VX_l2_decide_top import VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter SETS         = 128,
    parameter WAYS         = 8,
    parameter ENTRIES      = `L2_ENTRIES,
    parameter WAITING      = 128,
    parameter TAG_LATENCY  = 2,
    parameter TAG_INTERVAL = 1,
    parameter CANDIDATES   = 4,
    parameter SETW         = `LOG2UP(SETS),
    parameter WAYW         = `LOG2UP(WAYS),
    parameter ENTW         = `LOG2UP(ENTRIES),
    parameter HOMEW        = $bits(noc_home_t),
    parameter OUTW         = 12 + SETW + WAYW + ENTW + 3 * NOC_SECTORS + 2 * (NOC_ADDR_WIDTH + HOMEW)
                           + ENTRIES * NOC_SECTORS + CANDIDATES * (WAYW + 1)
) (
    input  wire                      clk,
    input  wire                      reset,

    input  wire                      in_valid,
    input  wire [2:0]                in_kind,
    input  wire [SETW-1:0]           in_set,
    input  wire [WAYW-1:0]           in_way,
    input  wire [NOC_ADDR_WIDTH-1:0] in_addr,
    input  wire [HOMEW-1:0]          in_home,
    input  wire [ENTW-1:0]           in_ent,
    input  wire [NOC_SECTORS-1:0]    in_smask,
    input  wire [NOC_SECTORS-1:0]    in_need,
    input  wire                      in_store,
    input  wire                      in_nokeep,
    input  wire [CANDIDATES-1:0][SETW-1:0] cand_set,

    output reg  [OUTW-1:0]           q
);
    wire                      ready, look_ready;
    wire                      out_valid, out_go, out_wait, out_new, out_evict, ent_freed;
    l2_kind_e                 out_kind;
    wire [SETW-1:0]           out_set;
    wire [WAYW-1:0]           out_way;
    wire [NOC_SECTORS-1:0]    out_smask, out_fetch, out_dirty;
    wire [ENTW-1:0]           out_ent;
    wire [NOC_ADDR_WIDTH-1:0] out_addr, evict_addr;
    wire [HOMEW-1:0]          out_home, evict_home;
    wire [ENTRIES-1:0][NOC_SECTORS-1:0] ent_coming;
    wire [CANDIDATES-1:0][WAYW:0] cand_busy;
    reg  [CANDIDATES-1:0][SETW-1:0] cand_set_r;

    VX_l2_decide #(
        .SETS         (SETS),
        .WAYS         (WAYS),
        .ENTRIES      (ENTRIES),
        .WAITING      (WAITING),
        .TAG_LATENCY  (TAG_LATENCY),
        .TAG_INTERVAL (TAG_INTERVAL),
        .CANDIDATES   (CANDIDATES)
    ) decide (
        .in_kind  (l2_kind_e'(in_kind)),
        .cand_set (cand_set_r),
        `UNUSED_PIN (out_miss),
        `UNUSED_PIN (tag_reads),
        `UNUSED_PIN (tag_writes),
        .*
    );

    always @(posedge clk) begin
        cand_set_r <= cand_set;
        q <= OUTW'({ready, look_ready, out_valid, out_go, out_wait, out_new, out_evict, ent_freed, out_kind,
                    out_set, out_way, out_ent, out_smask, out_fetch, out_dirty, out_addr, out_home,
                    evict_addr, evict_home, ent_coming, cand_busy});
    end

endmodule
