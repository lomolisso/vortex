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

// The packets that travel between SMs, L2 slices and GPU partitions. The C++
// form is sw/common/packet_ref.h; both must list the same fields. Widths follow
// the configuration: 6-bit indices, 11-bit shared-memory lines and groups of 16
// at 64 SMs and 64 slices per partition.

`include "VX_define.vh"

package VX_noc_pkg;

`IGNORE_UNUSED_BEGIN

    localparam NOC_PARTITIONS   = `VX_CFG_NUM_PARTITIONS;
    localparam NOC_PART_WIDTH   = `UP(`CLOG2(NOC_PARTITIONS));
    localparam NOC_PART_SMS     = VX_gpu_pkg::NUM_TOTAL_CORES / NOC_PARTITIONS;
    localparam NOC_PART_SLICES  = `VX_CFG_NUM_SLICES / NOC_PARTITIONS;
    localparam NOC_INDEX_WIDTH  = `UP(`CLOG2(`MAX(NOC_PART_SMS, NOC_PART_SLICES)));
    localparam NOC_MEM_ADDR     = 48;

    localparam NOC_LINE_SIZE    = 128;
    localparam NOC_SECTOR_SIZE  = 32;
    localparam NOC_SECTORS      = NOC_LINE_SIZE / NOC_SECTOR_SIZE;
    localparam NOC_SECTOR_BITS  = NOC_SECTOR_SIZE * 8;
    localparam NOC_LINE_BITS    = NOC_LINE_SIZE * 8;
    localparam NOC_ADDR_WIDTH   = NOC_MEM_ADDR - `CLOG2(NOC_LINE_SIZE);
    localparam NOC_BYTE_WIDTH   = `CLOG2(NOC_SECTOR_SIZE);

`ifdef VX_CFG_NOC_ADAPTER_ENABLE
    // The adapters carry the memory bus's tag.
    localparam NOC_TAG_WIDTH    = `MAX(12, VX_gpu_pkg::SOCKET_MEM_ARB_TAG_WIDTH - VX_gpu_pkg::UUID_WIDTH);
`else
    localparam NOC_TAG_WIDTH    = 12;
`endif

    // A line of one SM's shared memory.
    localparam NOC_SMLINE_WIDTH = `UP(`VX_CFG_LMEM_LOG_SIZE - `CLOG2(NOC_LINE_SIZE));
    localparam NOC_BAR_WIDTH    = 15;
    localparam NOC_GEN_WIDTH    = VX_gpu_pkg::GANG_EPOCH_W;
    localparam NOC_GROUP_SIZE   = VX_gpu_pkg::SMS_PER_GPC;  // SMs one reply can reach
    localparam NOC_WARP_WIDTH   = 6;
    localparam NOC_THREAD_WIDTH = 5;
    localparam NOC_CLASS_WIDTH  = 2;    // on every lane, however many it uses
    localparam NOC_REQ_MAX_LEN  = NOC_SECTORS + 1;
    localparam NOC_LEN_WIDTH    = `CLOG2(NOC_REQ_MAX_LEN + 1);

    ///////////////////////////////////////////////////////////////////////////

    typedef enum logic [1:0] {
        NOC_SM    = 2'd0,
        NOC_SLICE = 2'd1,
        NOC_HUB   = 2'd2,
        NOC_MEM   = 2'd3    // memory side, below the L2
    } noc_kind_e;

    typedef struct packed {
        logic [NOC_PART_WIDTH-1:0]  part;
        noc_kind_e                  kind;
        logic [NOC_INDEX_WIDTH-1:0] index;
    } noc_node_t;

    typedef struct packed {
        logic [NOC_PART_WIDTH-1:0]  part;
        logic [NOC_INDEX_WIDTH-1:0] slice;
    } noc_home_t;

    typedef enum logic [3:0] {
        NOC_RD        = 4'd0,
        NOC_RD_PUSH   = 4'd1,   // the answer goes to the group named in the data
        NOC_WR        = 4'd2,
        NOC_AT        = 4'd3,
        NOC_AT_RET    = 4'd4,   // answered with the old values
        NOC_FENCE     = 4'd5,
        NOC_INV       = 4'd6,
        NOC_FLUSH     = 4'd7,
        NOC_COPY_ACK  = 4'd8,   // reserved for a coherence policy
        NOC_SM_RD     = 4'd12,
        NOC_SM_WR     = 4'd13,
        NOC_SM_AT     = 4'd14,
        NOC_SM_AT_RET = 4'd15
    } noc_req_op_e;

    typedef enum logic [3:0] {
        NOC_DATA      = 4'd0,   // matches a tag of its receiver
        NOC_PUSH      = 4'd1,   // nobody there asked; placed by ux; tag names the issuer, for the MP alone
        NOC_ACK       = 4'd2,
        NOC_COPY_INV  = 4'd3    // reserved for a coherence policy
    } noc_rsp_op_e;

    typedef enum logic [1:0] {
        NOC_BYTES_SECTORS = 2'd0,   // whole sectors
        NOC_BYTES_RUN     = 2'd1,   // one run, first and last
        NOC_BYTES_MASK    = 2'd2    // a mask flit leads the packet
    } noc_bytes_e;

    typedef enum logic [1:0] {
        NOC_SCOPE_NONE    = 2'd0,
        NOC_SCOPE_CLUSTER = 2'd1,
        NOC_SCOPE_GPU     = 2'd2,
        NOC_SCOPE_SYSTEM  = 2'd3
    } noc_scope_e;

    typedef enum logic [2:0] {
        NOC_HINT_NONE     = 3'd0,
        NOC_HINT_NO_KEEP  = 3'd1
    } noc_hint_e;

    typedef enum logic [1:0] {
        NOC_ELEM_SIGNED   = 2'd0,
        NOC_ELEM_UNSIGNED = 2'd1,
        NOC_ELEM_FLOAT    = 2'd2,
        NOC_ELEM_BFLOAT   = 2'd3
    } noc_ekind_e;

    typedef struct packed {
        logic [4:0]                  aop;    // VX_gpu_pkg::amo_op_e
        logic [1:0]                  esize;  // 2 << esize bytes
        noc_ekind_e                  ekind;
        logic [NOC_WARP_WIDTH-1:0]   warp;
        logic [NOC_THREAD_WIDTH-1:0] thread;
        logic [NOC_BYTE_WIDTH-1:0]   first;  // first valid byte of the lowest sector
        logic [NOC_BYTE_WIDTH-1:0]   last;   // last valid byte of the highest sector
    } noc_aux_t;

    // Where the receivers of a push put it, and how a multicast changes it.
    // The shared-memory line and shift give the place of byte 0 of the global
    // line, which may lie before the row, modulo the block's address range: a
    // tensor row starts at any element. With fill, smask, first and last name
    // the bytes to fill and the data are not valid.
    typedef struct packed {
        logic [2:0]                        layer;
        logic [1:0]                        swizzle;
        logic [`CLOG2(NOC_LINE_SIZE)-1:0]  shift;   // bytes
        logic [4:0]                        first;
        logic [4:0]                        last;
        logic                              fill;
        logic                              fill_nan;
        logic [1:0]                        esize;
    } noc_xform_t;

    typedef struct packed {
        logic [7:0]                  cluster;
        logic [NOC_GEN_WIDTH-1:0]    gen;     // of the cluster number, so that a late push misses its next owner
        logic [NOC_SMLINE_WIDTH-1:0] smline;
        logic [NOC_BAR_WIDTH-1:0]    bar;
        logic                        phase;
        noc_xform_t                  xform;
    } noc_ux_t;

    // The low data bits of an RD_PUSH.
    typedef struct packed {
        noc_node_t                 group;   // its first SM
        logic [NOC_GROUP_SIZE-1:0] rmask;
        noc_ux_t                   ux;
    } noc_push_t;

    ///////////////////////////////////////////////////////////////////////////
    // Headers. dst is the only field a crossbar or a link end may read; rqst
    // and home never change on the way.

    typedef struct packed {
        noc_req_op_e               op;
        noc_node_t                 dst;
        noc_node_t                 rqst;
        noc_node_t                 ret;     // who gets the answer, under tag
        logic [NOC_TAG_WIDTH-1:0]  tag;
        noc_home_t                 home;
        logic [NOC_ADDR_WIDTH-1:0] addr;
        logic [NOC_SECTORS-1:0]    smask;
        noc_bytes_e                bytes;
        logic                      ackw;
        noc_scope_e                scope;
        noc_hint_e                 hint;
        noc_aux_t                  aux;
    } noc_req_hdr_t;

    typedef struct packed {
        noc_req_op_e                 op;
        noc_node_t                   dst;
        noc_node_t                   rqst;
        noc_node_t                   ret;
        logic [NOC_TAG_WIDTH-1:0]    tag;
        logic [NOC_SMLINE_WIDTH-1:0] smline;
        logic                        bar_valid;
        logic [NOC_BAR_WIDTH-1:0]    bar;
        logic [NOC_SECTORS-1:0]      smask;
        noc_bytes_e                  bytes;
        logic                        ackw;
        noc_aux_t                    aux;
    } noc_sm_req_hdr_t;

    typedef struct packed {
        noc_rsp_op_e               op;
        noc_node_t                 dst;     // first SM of the group rmask counts from
        logic [NOC_TAG_WIDTH-1:0]  tag;
        logic [NOC_SECTORS-1:0]    smask;
        logic [1:0]                status;
        logic [NOC_GROUP_SIZE-1:0] rmask;
        noc_ux_t                   ux;
    } noc_rsp_hdr_t;

    typedef struct packed {
        noc_rsp_op_e               op;
        noc_node_t                 dst;
        logic [NOC_TAG_WIDTH-1:0]  tag;
        logic [NOC_SECTORS-1:0]    smask;
        logic [1:0]                status;
    } noc_sm_rsp_hdr_t;

    // Flits, one lane-wide data block beside its header. The trace id follows
    // one request through every hop of a simulation and is no wire of the chip.
`ifdef SIMULATION
    localparam NOC_TRACE_WIDTH = 44;
    `define NOC_TRACE_FIELD logic [NOC_TRACE_WIDTH-1:0] trace;
`else
    localparam NOC_TRACE_WIDTH = 0;
    `define NOC_TRACE_FIELD
`endif

    typedef struct packed {
        `NOC_TRACE_FIELD
        noc_req_hdr_t               hdr;
        logic [NOC_SECTOR_BITS-1:0] data;
    } noc_req_flit_t;

    typedef struct packed {
        `NOC_TRACE_FIELD
        noc_sm_req_hdr_t            hdr;
        logic [NOC_SECTOR_BITS-1:0] data;
    } noc_sm_req_flit_t;

    // The lane out of an SM: requests in class 0, SM-to-SM replies in class 1.
    // A shorter header sits at the top bits, so op and dst are in one place.
    localparam NOC_OUT_HDR_WIDTH = `MAX($bits(noc_req_hdr_t), $bits(noc_sm_req_hdr_t));

    typedef struct packed {
        `NOC_TRACE_FIELD
        logic [NOC_OUT_HDR_WIDTH-1:0] hdr;
        logic [NOC_SECTOR_BITS-1:0]   data;
    } noc_out_flit_t;

    typedef struct packed {
        `NOC_TRACE_FIELD
        noc_rsp_hdr_t               hdr;
        logic [NOC_LINE_BITS-1:0]   data;
    } noc_rsp_flit_t;

    typedef struct packed {
        `NOC_TRACE_FIELD
        noc_sm_rsp_hdr_t            hdr;
        logic [NOC_SECTOR_BITS-1:0] data;
    } noc_sm_rsp_flit_t;

    ///////////////////////////////////////////////////////////////////////////

    function automatic logic noc_is_sm_op(input noc_req_op_e op);
        return op inside {NOC_SM_RD, NOC_SM_WR, NOC_SM_AT, NOC_SM_AT_RET};
    endfunction

    function automatic logic noc_has_payload(input noc_req_op_e op);
        return op inside {NOC_WR, NOC_AT, NOC_AT_RET, NOC_SM_WR, NOC_SM_AT, NOC_SM_AT_RET};
    endfunction

    // Whether the slice answers. An answer is one flit from the MP on.
    function automatic logic noc_has_reply(input noc_req_op_e op, input logic ackw);
        return !noc_has_payload(op) || (op inside {NOC_AT_RET, NOC_SM_AT_RET}) || ackw;
    endfunction

    // The place it takes in the reply store of its slice (VX_noc_places): bit 0 for an
    // answer, bit 1 for a push.
    function automatic logic [1:0] noc_need(input noc_req_op_e op, input logic ackw);
        return (op == NOC_RD_PUSH) ? 2'b10 : {1'b0, noc_has_reply(op, ackw)};
    endfunction

    // The SM whose request took that place.
    function automatic logic [NOC_TAG_WIDTH-1:0] noc_issuer(input noc_rsp_hdr_t hdr);
        return (hdr.op == NOC_PUSH) ? hdr.tag : NOC_TAG_WIDTH'(hdr.dst.index);
    endfunction

    // The SMs a push goes to, bit k for index dst + k; 0 for a reply that goes to dst alone.
    function automatic logic [NOC_GROUP_SIZE-1:0] noc_push_set(input noc_rsp_hdr_t hdr);
        return (hdr.op == NOC_PUSH) ? hdr.rmask : '0;
    endfunction

    function automatic logic noc_has_mask_flit(input noc_req_op_e op, input noc_bytes_e bytes);
        return noc_has_payload(op) && (bytes == NOC_BYTES_MASK);
    endfunction

    function automatic logic [NOC_LEN_WIDTH-1:0] noc_sectors_of(input logic [NOC_SECTORS-1:0] smask);
        logic [NOC_LEN_WIDTH-1:0] n;
        n = '0;
        for (integer s = 0; s < NOC_SECTORS; ++s) begin
            n += NOC_LEN_WIDTH'(smask[s]);
        end
        return n;
    endfunction

    // Flits of a request on a 32-byte lane.
    function automatic logic [NOC_LEN_WIDTH-1:0] noc_req_len(
        input noc_req_op_e op, input logic [NOC_SECTORS-1:0] smask, input noc_bytes_e bytes
    );
        logic [NOC_LEN_WIDTH-1:0] n;
        n = noc_sectors_of(smask);
        if (!noc_has_payload(op) || n == '0) begin
            return NOC_LEN_WIDTH'(1);
        end
        return n + NOC_LEN_WIDTH'(noc_has_mask_flit(op, bytes));
    endfunction

    // Flits of a reply on a lane of `lane_sectors` sectors: one per lane-wide
    // block touched.
    function automatic logic [NOC_LEN_WIDTH-1:0] noc_rsp_len(
        input noc_rsp_op_e op, input logic [NOC_SECTORS-1:0] smask, input integer lane_sectors
    );
        logic [NOC_LEN_WIDTH-1:0] n;
        logic any;
        n = '0;
        for (integer s = 0; s < NOC_SECTORS; s += lane_sectors) begin
            any = 1'b0;
            for (integer t = 0; t < lane_sectors; ++t) begin
                any |= smask[s + t];
            end
            n += NOC_LEN_WIDTH'(any);
        end
        if (!(op inside {NOC_DATA, NOC_PUSH}) || n == '0) begin
            return NOC_LEN_WIDTH'(1);
        end
        return n;
    endfunction

    // The k-th sector present, lowest first.
    function automatic logic [`CLOG2(NOC_SECTORS)-1:0] noc_kth_sector(
        input logic [NOC_SECTORS-1:0] smask, input logic [NOC_LEN_WIDTH-1:0] k
    );
        logic [`CLOG2(NOC_SECTORS)-1:0] idx;
        logic [NOC_LEN_WIDTH-1:0] n;
        idx = '0;
        n   = '0;
        for (integer s = 0; s < NOC_SECTORS; ++s) begin
            if (smask[s]) begin
                if (n == k) idx = `CLOG2(NOC_SECTORS)'(s);
                n += NOC_LEN_WIDTH'(1);
            end
        end
        return idx;
    endfunction

    // The valid bytes of a packet that has no mask flit.
    function automatic logic [NOC_LINE_SIZE-1:0] noc_byte_mask(
        input logic [NOC_SECTORS-1:0] smask, input noc_bytes_e bytes,
        input logic [NOC_BYTE_WIDTH-1:0] first, input logic [NOC_BYTE_WIDTH-1:0] last
    );
        logic [NOC_LINE_SIZE-1:0] mask;
        logic [NOC_SECTORS-1:0] below, above;
        for (integer s = 0; s < NOC_SECTORS; ++s) begin
            below[s] = 1'b0;
            above[s] = 1'b0;
            for (integer t = 0; t < NOC_SECTORS; ++t) begin
                if (t < s) below[s] |= smask[t];
                if (t > s) above[s] |= smask[t];
            end
            for (integer b = 0; b < NOC_SECTOR_SIZE; ++b) begin
                mask[s * NOC_SECTOR_SIZE + b] = smask[s]
                    && ((bytes != NOC_BYTES_RUN) || below[s] || (NOC_BYTE_WIDTH'(b) >= first))
                    && ((bytes != NOC_BYTES_RUN) || above[s] || (NOC_BYTE_WIDTH'(b) <= last));
            end
        end
        return mask;
    endfunction

    typedef struct packed {
        logic [NOC_SECTORS-1:0]    smask;
        noc_bytes_e                bytes;
        logic [NOC_BYTE_WIDTH-1:0] first;
        logic [NOC_BYTE_WIDTH-1:0] last;
    } noc_byte_code_t;

    // The shortest form of a set of bytes. Trees and no chain over the bytes: it
    // stands between an L1 and its port's queue in one cycle.
    function automatic noc_byte_code_t noc_code_bytes(input logic [NOC_LINE_SIZE-1:0] mask);
        noc_byte_code_t c;
        logic [NOC_SECTORS-1:0]     part;
        logic [NOC_LINE_SIZE-1:0]   starts, ends, index_bit;
        logic [2*NOC_LINE_SIZE-1:0] one, two;  // of the starts below a node, 1 is the root
        c      = '0;
        starts = mask & ~(mask << 1);
        ends   = mask & ~(mask >> 1);
        for (integer s = 0; s < NOC_SECTORS; ++s) begin
            c.smask[s] = (| mask[s * NOC_SECTOR_SIZE +: NOC_SECTOR_SIZE]);
            part[s]    = c.smask[s] && ~(& mask[s * NOC_SECTOR_SIZE +: NOC_SECTOR_SIZE]);
        end
        one = {starts, NOC_LINE_SIZE'(0)};
        two = '0;
        for (integer n = NOC_LINE_SIZE - 1; n >= 1; --n) begin
            one[n] = one[2*n] || one[2*n+1];
            two[n] = two[2*n] || two[2*n+1] || (one[2*n] && one[2*n+1]);
        end
        if (part == '0) begin
            c.bytes = NOC_BYTES_SECTORS;
        end else if (two[1]) begin
            c.bytes = NOC_BYTES_MASK;
        end else begin
            c.bytes = NOC_BYTES_RUN;
        end
        // A run has one start and one end: the OR of their numbers is the number.
        for (integer k = 0; k < NOC_BYTE_WIDTH; ++k) begin
            for (integer b = 0; b < NOC_LINE_SIZE; ++b) begin
                index_bit[b] = 1'(b >> k);
            end
            c.first[k] = (| (starts & index_bit)) && (c.bytes == NOC_BYTES_RUN);
            c.last[k]  = (| (ends & index_bit)) && (c.bytes == NOC_BYTES_RUN);
        end
        return c;
    endfunction

    // What the elements of an atomic (VX_gpu_pkg::amo_op_e) are.
    function automatic noc_ekind_e noc_amo_kind(input logic [4:0] aop, input logic is_unsigned);
        case (aop)
            5'h12, 5'h14, 5'h16, 5'h17: return NOC_ELEM_FLOAT;
            5'h13, 5'h15, 5'h18, 5'h19: return NOC_ELEM_BFLOAT;
            default: return is_unsigned ? NOC_ELEM_UNSIGNED : NOC_ELEM_SIGNED;
        endcase
    endfunction

    // The LSU's test (VX_lsu_slice); a slice repeats it, no packet says it.
    function automatic logic noc_is_io(input logic [NOC_MEM_ADDR-1:0] addr);
        return (addr >= NOC_MEM_ADDR'(`VX_MEM_IO_BASE_ADDR)) && (addr < NOC_MEM_ADDR'(`VX_MEM_IO_END_ADDR));
    endfunction

    // Credits of a class on a VX_link that keep it at one flit per flit time.
    function automatic integer noc_link_credits(
        input integer ser, input integer clk_div, input integer clk_mul, input integer stages, input integer max_len
    );
        integer flit, trip;
        flit = ser * clk_div / clk_mul;
        trip = flit + clk_div + 2 * (stages * clk_div / clk_mul);
        return 1 << `CLOG2(`CDIV(trip, flit) + max_len - 1);
    endfunction

    // Computed where it is needed: a line's home and its requester are the
    // facts, and more than two partitions make "the other one" meaningless.
    function automatic logic noc_is_remote(input noc_node_t rqst, input noc_home_t home);
        return rqst.part != home.part;
    endfunction

`IGNORE_UNUSED_END

    `PACKAGE_ASSERT(NOC_LINE_SIZE <= NOC_SECTOR_BITS)
    `PACKAGE_ASSERT($bits(noc_push_t) <= NOC_SECTOR_BITS)
    `PACKAGE_ASSERT(NOC_PART_SMS * NOC_PARTITIONS == VX_gpu_pkg::NUM_TOTAL_CORES)
    `PACKAGE_ASSERT(NOC_PART_SLICES * NOC_PARTITIONS == `VX_CFG_NUM_SLICES)
    `PACKAGE_ASSERT((1 << NOC_INDEX_WIDTH) >= NOC_PART_SMS && (1 << NOC_INDEX_WIDTH) >= NOC_PART_SLICES)
    `PACKAGE_ASSERT((NOC_LINE_SIZE << NOC_SMLINE_WIDTH) >= (1 << `VX_CFG_LMEM_LOG_SIZE))
    `PACKAGE_ASSERT(NOC_GROUP_SIZE <= NOC_PART_SMS)
    `PACKAGE_ASSERT(`VX_CFG_MEM_ADDR_WIDTH <= NOC_MEM_ADDR)
    `PACKAGE_ASSERT(VX_gpu_pkg::NW_BITS <= NOC_WARP_WIDTH && VX_gpu_pkg::NT_BITS <= NOC_THREAD_WIDTH)

endpackage
