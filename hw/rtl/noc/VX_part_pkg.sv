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

// The links between GPU partitions: which there are, and what they carry.
// Slices, crossbars and counters do not know the links; PartTopology in
// sim/simx/mem/part_link.h is this choice in C++.

`include "VX_define.vh"

package VX_part_pkg;

`IGNORE_UNUSED_BEGIN

    import VX_noc_pkg::*;

    // Slice s of each partition has a link of its own to slice s of every other
    // one, with the same number at both ends, and nothing passes through a
    // third partition.
    localparam PART_LINKS      = `UP(NOC_PARTITIONS - 1);   // of one slice
    localparam PART_LINK_WIDTH = `LOG2UP(PART_LINKS);

    // The links of several partitions merge at the far end, and at the near end
    // packets for different partitions wait behind each other. So that one which
    // waits for its turn does not stop the others, the far buffer holds a round
    // trip and this many of the longest packets: two of every link.
    localparam PART_LINK_TURNS = (PART_LINKS > 1) ? 2 * PART_LINKS : 1;

    // The link that a packet takes.
    function automatic logic [PART_LINK_WIDTH-1:0] part_link_of(
        input logic [NOC_PART_WIDTH-1:0] from, input logic [NOC_PART_WIDTH-1:0] to
    );
        return PART_LINK_WIDTH'((from ^ to) - NOC_PART_WIDTH'(1));
    endfunction

    // The other end of a partition's link: its partition, and its number there.
    function automatic integer part_far(input integer part, input integer link);
        return part ^ (link + 1);
    endfunction

    function automatic integer part_far_link(input integer part, input integer link);
        return link;
    endfunction

    ///////////////////////////////////////////////////////////////////////////

    localparam PART_REQ_SER     = `VX_CFG_PARTLINK_REQ_SER;
    localparam PART_REQ_CLK_DIV = `VX_CFG_PARTLINK_REQ_CLK_DIV;
    localparam PART_REQ_CLK_MUL = `VX_CFG_PARTLINK_REQ_CLK_MUL;
    localparam PART_REQ_STAGES  = `VX_CFG_PARTLINK_REQ_STAGES;
    localparam PART_REQ_MAX_LEN = NOC_REQ_MAX_LEN;
    localparam PART_REQ_CREDITS = (`VX_CFG_PARTLINK_REQ_CREDITS != 0) ? `VX_CFG_PARTLINK_REQ_CREDITS
        : noc_link_credits(PART_REQ_SER, PART_REQ_CLK_DIV, PART_REQ_CLK_MUL, PART_REQ_STAGES, PART_LINK_TURNS * PART_REQ_MAX_LEN);

    localparam PART_RSP_SER     = `VX_CFG_PARTLINK_RSP_SER;
    localparam PART_RSP_CLK_DIV = `VX_CFG_PARTLINK_RSP_CLK_DIV;
    localparam PART_RSP_CLK_MUL = `VX_CFG_PARTLINK_RSP_CLK_MUL;
    localparam PART_RSP_STAGES  = `VX_CFG_PARTLINK_RSP_STAGES;
    localparam PART_RSP_BITS    = `VX_CFG_PARTLINK_RSP_BYTES * 8;
    localparam PART_RSP_BLOCKS  = NOC_LINE_BITS / PART_RSP_BITS;    // flits of a whole line
    localparam PART_RSP_CREDITS = (`VX_CFG_PARTLINK_RSP_CREDITS != 0) ? `VX_CFG_PARTLINK_RSP_CREDITS
        : noc_link_credits(PART_RSP_SER, PART_RSP_CLK_DIV, PART_RSP_CLK_MUL, PART_RSP_STAGES, PART_LINK_TURNS * PART_RSP_BLOCKS);

    // Some of a line's blocks, one per flit, lowest first.
    typedef struct packed {
    `ifdef SIMULATION
        logic [NOC_TRACE_WIDTH-1:0] trace;
    `endif
        noc_rsp_hdr_t             hdr;
        logic [PART_RSP_BITS-1:0] data;
    } part_rsp_flit_t;

    localparam PART_REQ_BEATW = `CDIV($bits(noc_req_flit_t), PART_REQ_SER) * PART_REQ_CLK_MUL;
    localparam PART_RSP_BEATW = `CDIV($bits(part_rsp_flit_t), PART_RSP_SER) * PART_RSP_CLK_MUL;

    // What the wires of one link carry in a core cycle. Credits go against the
    // data they are for.
    typedef struct packed {
        logic                       valid;
        logic [NOC_CLASS_WIDTH-1:0] cls;
        logic                       head;
        logic                       tail;
        logic [PART_REQ_BEATW-1:0]  data;
    } part_req_beat_t;

    typedef struct packed {
        logic                       valid;
        logic [NOC_CLASS_WIDTH-1:0] cls;
        logic                       head;
        logic                       tail;
        logic [PART_RSP_BEATW-1:0]  data;
    } part_rsp_beat_t;

    typedef struct packed {
        part_req_beat_t req;
        part_rsp_beat_t rsp;
        logic           req_credit;
        logic           rsp_credit;
    } part_wires_t;

    ///////////////////////////////////////////////////////////////////////////

    // Counters since the last reset, of what one slice gave to its links;
    // PartLinkPerf and PartFlow are the C++ forms.
    typedef logic [VX_gpu_pkg::PERF_CTR_BITS-1:0] part_ctr_t;

    typedef struct packed {
        part_ctr_t flits;
        part_ctr_t bytes;       // of data and byte masks; a flit that is all header has none
        part_ctr_t waits;       // cycles in which a flit was at the link and not taken
    } part_way_perf_t;

    typedef struct packed {
        part_way_perf_t req;
        part_way_perf_t rsp;
    } part_link_perf_t;

    typedef struct packed {
        part_ctr_t requests;
        part_ctr_t request_bytes;
        part_ctr_t replies;
        part_ctr_t reply_bytes;
    } part_flow_t;

    typedef struct packed {
        part_link_perf_t [PART_LINKS-1:0] links;
        part_flow_t [NOC_PARTITIONS-1:0][NOC_PARTITIONS-1:0] flows;    // partitions of requester and home
    } part_perf_t;

`IGNORE_UNUSED_END

endpackage
