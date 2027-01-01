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

// The slot of the SM-to-SM network in a TPC. Link i belongs to SM i. No topology
// has a switch here yet: the links of the SMs pass through.
module VX_sm2sm_tpc import VX_gpu_pkg::*, VX_noc_pkg::*, VX_sm2sm_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter D = SMS_PER_TPC,
    parameter U = SM2SM_LINKS_PER_TPC
) (
    input  wire                     clk,
    input  wire                     reset,

    // Links below: from there going up, and to there.
    input  sm2sm_flit_t [D-1:0]     dn_up_flit,
    output sm2sm_credit_t [D-1:0]   dn_up_credit,
    output sm2sm_flit_t [D-1:0]     dn_dn_flit,
    input  sm2sm_credit_t [D-1:0]   dn_dn_credit,

    // Links above: to there, and from there going down.
    output sm2sm_tpc_flit_t [U-1:0] up_up_flit,
    input  sm2sm_credit_t [U-1:0]   up_up_credit,
    input  sm2sm_tpc_flit_t [U-1:0] up_dn_flit,
    output sm2sm_credit_t [U-1:0]   up_dn_credit
);
    `UNUSED_VAR ({clk, reset})
    `UNUSED_SPARAM (INSTANCE_ID)

    if (SM2SM_TOPOLOGY == SM2SM_PLANES || SM2SM_TOPOLOGY == SM2SM_FLAT) begin : g_wires
        `STATIC_ASSERT(D == U, ("this SM-to-SM topology takes VX_CFG_SM2SM_LINKS_PER_TPC = VX_CFG_SMS_PER_TPC"))
        assign up_up_flit   = dn_up_flit;
        assign dn_up_credit = up_up_credit;
        assign dn_dn_flit   = up_dn_flit;
        assign up_dn_credit = dn_dn_credit;
    end else begin : g_unknown
        `STATIC_ASSERT(0, ("unknown SM-to-SM topology"))
    end

endmodule
