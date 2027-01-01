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

// The network between the SMs of a GPC. It fills one slot per level, VX_sm2sm_tpc,
// _cpc and _gpc, whose ports are the same for every topology; nothing outside the
// three modules knows which one is built. A new topology is a constant here and a
// branch in each slot. What it must promise:
//   - requests of one SM to one other SM for the same line of shared memory arrive
//     in order; nothing else has an order;
//   - requests and replies never wait for each other except for a turn on a wire.
package VX_sm2sm_pkg;

    import VX_gpu_pkg::*;
    import VX_noc_pkg::*;

`IGNORE_UNUSED_BEGIN

    // Every SM leads to one 16 x 16 crossbar of the GPC.
    localparam SM2SM_FLAT        = 0;
    // The H100's: a CPC sends over a few uplinks, chosen by the line, to planes that
    // reach every CPC; an egress block per SM position collects from all planes.
    localparam SM2SM_PLANES      = 1;

    // The setting is one of these names, so an unknown one does not compile.
    function automatic integer sm2sm_topology();
        localparam FLAT   = SM2SM_FLAT;
        localparam PLANES = SM2SM_PLANES;
        return `VX_CFG_SM2SM_TOPOLOGY;
    endfunction
    localparam SM2SM_TOPOLOGY      = sm2sm_topology();

    localparam SM2SM_CLASSES       = 2;     // 0: requests, 1: replies
    localparam SM2SM_LINKS_PER_TPC = `VX_CFG_SM2SM_LINKS_PER_TPC;
    localparam SM2SM_LINKS_PER_CPC = `VX_CFG_SM2SM_LINKS_PER_CPC;
    localparam SM2SM_CPC_LINKS     = TPCS_PER_CPC * SM2SM_LINKS_PER_TPC;    // below a CPC
    localparam SM2SM_GPC_LINKS     = CPCS_PER_GPC * SM2SM_LINKS_PER_CPC;    // below the GPC
    // Flits per class behind every link, the SM's included, and so its credits.
    localparam SM2SM_DEPTH         = `VX_CFG_SM2SM_DEPTH;
    localparam SM2SM_STAGES_SM     = `VX_CFG_SM2SM_STAGES_SM;
    localparam SM2SM_STAGES_CPC    = `VX_CFG_SM2SM_STAGES_CPC;

    // Bytes of data per flit. The packets name a line's bytes by 32-byte sectors
    // whatever the links are; a wider flit carries more of them at once.
    localparam SM2SM_FLIT_BYTES    = `VX_CFG_SM2SM_FLIT_BYTES;
    localparam SM2SM_FLIT_BITS     = SM2SM_FLIT_BYTES * 8;
    localparam SM2SM_FLIT_SECTORS  = SM2SM_FLIT_BYTES / NOC_SECTOR_SIZE;
    localparam SM2SM_LINE_FLITS    = NOC_LINE_SIZE / SM2SM_FLIT_BYTES;
    localparam SM2SM_REQ_MAX_LEN   = SM2SM_LINE_FLITS + 1;                  // with the byte mask
    localparam SM2SM_RSP_MAX_LEN   = SM2SM_LINE_FLITS;
    localparam SM2SM_BLOCK_WIDTH   = `LOG2UP(SM2SM_LINE_FLITS);

    localparam SM2SM_REQ_HDR_WIDTH = $bits(noc_sm_req_hdr_t);
    localparam SM2SM_RSP_HDR_WIDTH = $bits(noc_sm_rsp_hdr_t);
    localparam SM2SM_HDR_WIDTH     = `MAX(SM2SM_REQ_HDR_WIDTH, SM2SM_RSP_HDR_WIDTH);
    localparam SM2SM_PORT_WIDTH    = `LOG2UP(SMS_PER_GPC);

    // The shorter header sits at the top bits, so op and dst are in one place.
    typedef struct packed {
`ifdef SIMULATION
        logic [NOC_TRACE_WIDTH-1:0]   trace;
`endif
        logic [SM2SM_HDR_WIDTH-1:0]   hdr;
        logic [SM2SM_FLIT_BITS-1:0]   data;
    } sm2sm_body_t;

    // The wires of a link in one direction (VX_link_tx with one phit per flit).
    typedef struct packed {
        logic                         valid;
        logic [NOC_CLASS_WIDTH-1:0]   cls;
        logic                         head;
        logic                         tail;
        sm2sm_body_t                  body;
    } sm2sm_flit_t;

    // The links above a TPC and above a CPC. All levels have one width today: a slot
    // whose links differ has to cut its packets anew, and no slot does that yet
    // (VX_config.toml refuses it).
    typedef sm2sm_flit_t sm2sm_tpc_flit_t;
    typedef sm2sm_flit_t sm2sm_cpc_flit_t;

    typedef logic [SM2SM_CLASSES-1:0] sm2sm_credit_t;

    localparam SM2SM_BODY_WIDTH    = $bits(sm2sm_body_t);

    // The flit-wide blocks of a line that a packet carries.
    function automatic logic [SM2SM_LINE_FLITS-1:0] sm2sm_blocks(input logic [NOC_SECTORS-1:0] smask);
        for (integer b = 0; b < SM2SM_LINE_FLITS; ++b) begin
            sm2sm_blocks[b] = (| smask[b * SM2SM_FLIT_SECTORS +: SM2SM_FLIT_SECTORS]);
        end
    endfunction

    function automatic logic [NOC_LEN_WIDTH-1:0] sm2sm_req_len(
        input noc_req_op_e op, input logic [NOC_SECTORS-1:0] smask, input noc_bytes_e bytes
    );
        if (!noc_has_payload(op) || smask == '0) begin
            return NOC_LEN_WIDTH'(1);
        end
        return NOC_LEN_WIDTH'($countones(sm2sm_blocks(smask))) + NOC_LEN_WIDTH'(noc_has_mask_flit(op, bytes));
    endfunction

    // The k-th block present, lowest first.
    function automatic logic [SM2SM_BLOCK_WIDTH-1:0] sm2sm_kth_block(
        input logic [NOC_SECTORS-1:0] smask, input logic [NOC_LEN_WIDTH-1:0] k
    );
        return SM2SM_BLOCK_WIDTH'(noc_kth_sector(NOC_SECTORS'(sm2sm_blocks(smask)), k));
    endfunction

    function automatic noc_node_t sm2sm_dst(input logic [SM2SM_HDR_WIDTH-1:0] hdr);
        noc_sm_req_hdr_t h;
        h = hdr[SM2SM_HDR_WIDTH-1 -: SM2SM_REQ_HDR_WIDTH];
        return h.dst;
    endfunction

    // An SM as {CPC, TPC, SM in TPC}, the order of the links below the GPC.
    function automatic logic [SM2SM_PORT_WIDTH-1:0] sm2sm_port(input integer sm);
        return SM2SM_PORT_WIDTH'((sm_cpc(sm) * TPCS_PER_CPC + sm_tpc_slot(sm)) * SMS_PER_TPC + sm_parity(sm));
    endfunction

    // What spreads the packets over equal paths: the line of a request. A reply has
    // no order, and its tag differs between the answers one SM waits for.
    localparam SM2SM_KEY_WIDTH     = `MAX(NOC_SMLINE_WIDTH, NOC_TAG_WIDTH);

    function automatic logic [SM2SM_KEY_WIDTH-1:0] sm2sm_key(
        input logic [NOC_CLASS_WIDTH-1:0] cls, input logic [SM2SM_HDR_WIDTH-1:0] hdr
    );
        noc_sm_req_hdr_t q;
        noc_sm_rsp_hdr_t r;
        q = hdr[SM2SM_HDR_WIDTH-1 -: SM2SM_REQ_HDR_WIDTH];
        r = hdr[SM2SM_HDR_WIDTH-1 -: SM2SM_RSP_HDR_WIDTH];
        return (cls == '0) ? SM2SM_KEY_WIDTH'(q.smline) : SM2SM_KEY_WIDTH'(r.tag);
    endfunction

`IGNORE_UNUSED_END

endpackage
