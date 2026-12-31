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

// Where the SM with index `sm` of a partition is: its CPC, and its place there. The
// index counts the CPCs of a GPC before the TPCs of a CPC (sw/common/vx_hier.h).
// Wires only, all counts are powers of two.
module VX_noc_sm_place #(
    parameter NUM_CPCS     = 1,         // in the partition
    parameter CPCS_PER_GPC = 1,
    parameter TPCS_PER_CPC = 1,
    parameter SMS_PER_TPC  = 1,
    parameter SMS_PER_CPC  = TPCS_PER_CPC * SMS_PER_TPC,
    parameter SMW          = `LOG2UP(NUM_CPCS * SMS_PER_CPC),
    parameter CPCW         = `LOG2UP(NUM_CPCS),
    parameter INW          = `LOG2UP(SMS_PER_CPC)
) (
    input  wire [SMW-1:0]  sm,
    output wire [CPCW-1:0] cpc,
    output wire [INW-1:0]  in_cpc
);
    localparam TPCS_PER_GPC = CPCS_PER_GPC * TPCS_PER_CPC;

    wire [31:0] tpc    = 32'(sm) / SMS_PER_TPC;
    wire [31:0] in_gpc = tpc % TPCS_PER_GPC;
    assign cpc    = CPCW'((tpc / TPCS_PER_GPC) * CPCS_PER_GPC + in_gpc % CPCS_PER_GPC);
    assign in_cpc = INW'((in_gpc / CPCS_PER_GPC) * SMS_PER_TPC + 32'(sm) % SMS_PER_TPC);

endmodule
