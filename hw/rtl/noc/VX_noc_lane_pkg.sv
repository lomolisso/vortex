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

// The lanes between the switches of the CPCs (VX_cpc) and those of the memory
// partitions (VX_mp): LANES per pair and direction. Lane k of MP m is number
// m * LANES + k at a CPC, lane k of CPC c number c * LANES + k at an MP.
package VX_noc_lane_pkg;

`IGNORE_UNUSED_BEGIN

    localparam LANES     = `VX_CFG_NOC_LANES;
    localparam NUM_CPCS  = VX_gpu_pkg::GPCS_PER_PARTITION * VX_gpu_pkg::CPCS_PER_GPC;    // in a partition
    localparam NUM_MPS   = VX_gpu_pkg::MPS_PER_PARTITION;
    localparam CPC_LANES = NUM_MPS * LANES;     // at one CPC
    localparam MP_LANES  = NUM_CPCS * LANES;    // at one MP

    localparam REQ_DATAW = $bits(VX_noc_pkg::noc_req_flit_t);
    localparam RSP_DATAW = $bits(VX_noc_pkg::noc_rsp_flit_t);
    localparam REQ_BEATW = `CDIV(REQ_DATAW, `VX_CFG_NOC_LINK_SER) * `VX_CFG_NOC_LINK_CLK_MUL;
    localparam RSP_BEATW = `CDIV(RSP_DATAW, `VX_CFG_NOC_LINK_SER) * `VX_CFG_NOC_LINK_CLK_MUL;

    // A credit for a request names the slice of the MP whose place it is.
    localparam REQ_CREDITW = 1 + `LOG2UP(VX_gpu_pkg::SLICES_PER_MP);

    // Where a flit names the slice it goes to, and a reply the SM.
    localparam REQ_DST_LSB = VX_noc_pkg::NOC_SECTOR_BITS + $bits(VX_noc_pkg::noc_req_hdr_t)
                           - $bits(VX_noc_pkg::noc_req_op_e) - $bits(VX_noc_pkg::noc_node_t);
    localparam RSP_DST_LSB = VX_noc_pkg::NOC_LINE_BITS + $bits(VX_noc_pkg::noc_rsp_hdr_t)
                           - $bits(VX_noc_pkg::noc_rsp_op_e) - $bits(VX_noc_pkg::noc_node_t);
    localparam RSP_MAX_LEN = 1;

    // The wires of a lane; a credit wire runs the other way.
    typedef struct packed {
        logic                 valid;
        logic                 head;
        logic                 tail;
        logic [REQ_BEATW-1:0] data;
    } req_lane_t;

    typedef struct packed {
        logic                 valid;
        logic                 head;
        logic                 tail;
        logic [RSP_BEATW-1:0] data;
    } rsp_lane_t;

`IGNORE_UNUSED_END

endpackage
