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

// The lanes between the L2 slices and the hub (VX_hub): one per slice and
// direction, their ends in the memory partition (VX_hub_port) and in the hub.
package VX_hub_pkg;

`IGNORE_UNUSED_BEGIN

    localparam REQ_DATAW = $bits(VX_l2_pkg::l2_mem_req_t);
    localparam RSP_DATAW = $bits(VX_l2_pkg::l2_mem_rsp_t);
    localparam REQ_BEATW = `CDIV(REQ_DATAW, `VX_CFG_NOC_HUB_SER);
    localparam RSP_BEATW = `CDIV(RSP_DATAW, `VX_CFG_NOC_HUB_SER);

    // A write brings a flit for each block of its line, an answer is one flit.
    localparam BLOCKS      = VX_noc_pkg::NOC_LINE_SIZE / VX_l2_pkg::L2_MEM_BYTES;
    localparam REQ_CREDITS = `MAX(2, BLOCKS);
    localparam RSP_CREDITS = 2;

    // The part of a tag that a slice uses for I/O: its entry and the mark.
    localparam TAGW = VX_l2_pkg::L2_IOW + $bits(VX_l2_pkg::l2_mem_e);

    // The wires of a lane; a credit wire runs the other way.
    typedef struct packed {
        logic                 valid;
        logic                 head;
        logic                 tail;
        logic [REQ_BEATW-1:0] data;
    } req_lane_t;

    typedef struct packed {
        logic                 valid;
        logic [RSP_BEATW-1:0] data;
    } rsp_lane_t;

`IGNORE_UNUSED_END

endpackage
