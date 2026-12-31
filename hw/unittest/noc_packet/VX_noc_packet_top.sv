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

// Every kind of packet through the lane it uses. The bench hands a header over
// as the bits sw/common/packet_ref.h packs; it comes back field by field, as
// the structs of VX_noc_pkg read it. Streams: 0 requests and SM-to-SM requests
// out of an SM, 1 SM-to-SM replies out of an SM, 2 replies from slices, 3
// SM-to-SM requests and 4 replies into an SM. The package's functions and the
// four policy modules are on ports of their own.
module VX_noc_packet_top import VX_noc_pkg::*; #(
    localparam NUM_STREAMS = 5,
    localparam HDR_WORDS   = 5,
    localparam NUM_FIELDS  = 26,
    localparam NUM_INFO    = 14
) (
    input  wire                                           clk,
    input  wire                                           reset,

    output wire [NUM_INFO-1:0][31:0]                      info,

    input  wire [NUM_STREAMS-1:0]                         in_valid,
    input  wire [NUM_STREAMS-1:0]                         in_head,
    input  wire [NUM_STREAMS-1:0]                         in_tail,
    input  wire [NUM_STREAMS-1:0][HDR_WORDS*32-1:0]       in_hdr,
    input  wire [NUM_STREAMS-1:0][NOC_LINE_BITS-1:0]      in_data,
    input  wire [NUM_STREAMS-1:0][63:0]                   in_trace,
    output wire [NUM_STREAMS-1:0]                         in_ready,

    output wire [NUM_STREAMS-1:0]                         out_valid,
    output wire [NUM_STREAMS-1:0]                         out_head,
    output wire [NUM_STREAMS-1:0]                         out_tail,
    output wire [NUM_STREAMS-1:0][NUM_FIELDS-1:0][63:0]   out_field,
    output wire [NUM_STREAMS-1:0][NOC_LINE_BITS-1:0]      out_data,
    output wire [NUM_STREAMS-1:0][63:0]                   out_trace,
    output wire [NUM_FIELDS-1:0][63:0]                    out_push,
    input  wire [NUM_STREAMS-1:0]                         out_ready,

    input  wire [3:0]                                     fn_op,
    input  wire [NOC_SECTORS-1:0]                         fn_smask,
    input  wire [1:0]                                     fn_bytes,
    input  wire [NOC_BYTE_WIDTH-1:0]                      fn_first,
    input  wire [NOC_BYTE_WIDTH-1:0]                      fn_last,
    input  wire [2:0]                                     fn_k,
    input  wire [NOC_LINE_SIZE-1:0]                       fn_mask,
    output wire [3:0][7:0]                                fn_len,
    output wire [7:0]                                     fn_sector,
    output wire [NOC_LINE_SIZE-1:0]                       fn_byte_mask,
    output wire [3:0][7:0]                                fn_code,

    input  wire [2:0][7:0]                                pol_self,
    input  wire [7:0]                                     pol_rqst_part,
    input  wire [63:0]                                    pol_line,
    input  wire [2:0]                                     pol_hint,
    output wire [1:0][7:0]                                pol_home,
    output wire [1:0][2:0][7:0]                           pol_dst,
    output wire [1:0]                                     pol_leave,
    output wire [1:0]                                     pol_keep,
    output wire                                           pol_remote,
    output wire                                           pol_quiet
);
    typedef logic [NUM_FIELDS-1:0][63:0] fields_t;

    `define FIELD(x) f[i] = 64'(x); i += 1;
    `define FIELD_NODE(x) `FIELD(x.part) `FIELD(x.kind) `FIELD(x.index)
    `define FIELD_AUX(x) `FIELD(x.aop) `FIELD(x.esize) `FIELD(x.ekind) `FIELD(x.warp) `FIELD(x.thread) \
        `FIELD(x.first) `FIELD(x.last)
    `define FIELD_UX(x) `FIELD(x.cluster) `FIELD(x.gen) `FIELD(x.smline) `FIELD(x.bar) `FIELD(x.phase) \
        `FIELD(x.xform.layer) `FIELD(x.xform.swizzle) `FIELD(x.xform.shift) `FIELD(x.xform.first) \
        `FIELD(x.xform.last) `FIELD(x.xform.fill) `FIELD(x.xform.fill_nan) `FIELD(x.xform.esize)

    function automatic fields_t req_fields(input noc_req_hdr_t h);
        fields_t f;
        integer i;
        f = '0;
        i = 0;
        `FIELD(h.op) `FIELD_NODE(h.dst) `FIELD_NODE(h.rqst) `FIELD_NODE(h.ret) `FIELD(h.tag)
        `FIELD(h.home.part) `FIELD(h.home.slice) `FIELD(h.addr) `FIELD(h.smask) `FIELD(h.bytes)
        `FIELD(h.ackw) `FIELD(h.scope) `FIELD(h.hint) `FIELD_AUX(h.aux)
        return f;
    endfunction

    function automatic fields_t sm_req_fields(input noc_sm_req_hdr_t h);
        fields_t f;
        integer i;
        f = '0;
        i = 0;
        `FIELD(h.op) `FIELD_NODE(h.dst) `FIELD_NODE(h.rqst) `FIELD_NODE(h.ret) `FIELD(h.tag)
        `FIELD(h.smline) `FIELD(h.bar_valid) `FIELD(h.bar) `FIELD(h.smask) `FIELD(h.bytes)
        `FIELD(h.ackw) `FIELD_AUX(h.aux)
        return f;
    endfunction

    function automatic fields_t rsp_fields(input noc_rsp_hdr_t h);
        fields_t f;
        integer i;
        f = '0;
        i = 0;
        `FIELD(h.op) `FIELD_NODE(h.dst) `FIELD(h.tag) `FIELD(h.smask) `FIELD(h.status) `FIELD(h.rmask)
        `FIELD_UX(h.ux)
        return f;
    endfunction

    function automatic fields_t sm_rsp_fields(input noc_sm_rsp_hdr_t h);
        fields_t f;
        integer i;
        f = '0;
        i = 0;
        `FIELD(h.op) `FIELD_NODE(h.dst) `FIELD(h.tag) `FIELD(h.smask) `FIELD(h.status)
        return f;
    endfunction

    function automatic fields_t push_fields(input noc_push_t h);
        fields_t f;
        integer i;
        f = '0;
        i = 0;
        `FIELD_NODE(h.group) `FIELD(h.rmask) `FIELD_UX(h.ux)
        return f;
    endfunction

    assign info = {
        32'($bits(noc_push_t)), 32'($bits(noc_sm_rsp_hdr_t)), 32'($bits(noc_rsp_hdr_t)),
        32'($bits(noc_sm_req_hdr_t)), 32'($bits(noc_req_hdr_t)),
        32'(NOC_REQ_MAX_LEN), 32'(NOC_TRACE_WIDTH), 32'(NOC_TAG_WIDTH), 32'(NOC_GROUP_SIZE),
        32'(NOC_SMLINE_WIDTH), 32'(NOC_INDEX_WIDTH), 32'(NOC_PART_SLICES), 32'(NOC_PART_SMS), 32'(NOC_PARTITIONS)
    };

    `UNUSED_VAR ({in_hdr, in_data, in_trace})

    // Out of an SM: a header shorter than the lane sits at its top bits.

    localparam OUTW = NOC_OUT_HDR_WIDTH;
    localparam REQW = $bits(noc_req_hdr_t);
    localparam SRQW = $bits(noc_sm_req_hdr_t);
    localparam SRSW = $bits(noc_sm_rsp_hdr_t);
    localparam OUTF = $bits(noc_out_flit_t);

    noc_out_flit_t [1:0] smo_in, smo_out;
    wire in_sm_op = in_hdr[0][HDR_WORDS*32-1];  // the bench's mark: the bits are those of an SM-to-SM header

    assign smo_in[0].trace = in_trace[0][NOC_TRACE_WIDTH-1:0];
    assign smo_in[0].hdr   = in_sm_op ? (OUTW'(in_hdr[0][SRQW-1:0]) << (OUTW - SRQW))
                                      : (OUTW'(in_hdr[0][REQW-1:0]) << (OUTW - REQW));
    assign smo_in[0].data  = in_data[0][NOC_SECTOR_BITS-1:0];
    assign smo_in[1].trace = in_trace[1][NOC_TRACE_WIDTH-1:0];
    assign smo_in[1].hdr   = OUTW'(in_hdr[1][SRSW-1:0]) << (OUTW - SRSW);
    assign smo_in[1].data  = in_data[1][NOC_SECTOR_BITS-1:0];

    VX_link #(
        .INSTANCE_ID ("sm-out"),
        .DATAW   (OUTF),
        .CLASSES (2),
        .STAGES  (1),
        .CREDITS ({16'd8, 16'd8}),
        .MAX_LEN ({16'(NOC_SECTORS), 16'(NOC_REQ_MAX_LEN)})
    ) sm_out (
        .clk       (clk),
        .reset     (reset),
        .in_valid  (in_valid[1:0]),
        .in_head   (in_head[1:0]),
        .in_tail   (in_tail[1:0]),
        .in_data   (smo_in),
        .in_ready  (in_ready[1:0]),
        `UNUSED_PIN (empty),
        .out_valid (out_valid[1:0]),
        .out_head  (out_head[1:0]),
        .out_tail  (out_tail[1:0]),
        .out_data  (smo_out),
        .out_ready (out_ready[1:0])
    );

    noc_req_op_e out_op;
    assign out_op = noc_req_op_e'(smo_out[0].hdr[OUTW-1 -: 4]);

    assign out_field[0] = noc_is_sm_op(out_op) ? sm_req_fields(smo_out[0].hdr[OUTW-1 -: SRQW])
                                               : req_fields(smo_out[0].hdr[OUTW-1 -: REQW]);
    assign out_push     = push_fields(smo_out[0].data[$bits(noc_push_t)-1:0]);
    assign out_field[1] = sm_rsp_fields(smo_out[1].hdr[OUTW-1 -: SRSW]);
    for (genvar i = 0; i < 2; ++i) begin : g_smo
        assign out_data[i]  = NOC_LINE_BITS'(smo_out[i].data);
        assign out_trace[i] = 64'(smo_out[i].trace);
    end

    // Into an SM from the slices, at 2:1.

    noc_rsp_flit_t rsp_in, rsp_out;
    assign rsp_in = '{trace: in_trace[2][NOC_TRACE_WIDTH-1:0], hdr: in_hdr[2][$bits(noc_rsp_hdr_t)-1:0], data: in_data[2]};

    VX_link #(
        .INSTANCE_ID ("slice-sm"),
        .DATAW   ($bits(noc_rsp_flit_t)),
        .SER     (2),
        .STAGES  (3),
        .CREDITS (16'd8),
        .MAX_LEN (16'd1)
    ) slice_sm (
        .clk       (clk),
        .reset     (reset),
        .in_valid  (in_valid[2]),
        .in_head   (in_head[2]),
        .in_tail   (in_tail[2]),
        .in_data   (rsp_in),
        .in_ready  (in_ready[2]),
        `UNUSED_PIN (empty),
        .out_valid (out_valid[2]),
        .out_head  (out_head[2]),
        .out_tail  (out_tail[2]),
        .out_data  (rsp_out),
        .out_ready (out_ready[2])
    );

    assign out_field[2] = rsp_fields(rsp_out.hdr);
    assign out_data[2]  = rsp_out.data;
    assign out_trace[2] = 64'(rsp_out.trace);

    // Into an SM from other SMs, one flit in 4 cycles.

    noc_sm_req_flit_t [1:0] smi_in, smi_out;
    assign smi_in[0] = '{trace: in_trace[3][NOC_TRACE_WIDTH-1:0], hdr: in_hdr[3][SRQW-1:0], data: in_data[3][NOC_SECTOR_BITS-1:0]};
    assign smi_in[1] = '{trace: in_trace[4][NOC_TRACE_WIDTH-1:0], hdr: SRQW'(in_hdr[4][SRSW-1:0]) << (SRQW - SRSW),
                         data: in_data[4][NOC_SECTOR_BITS-1:0]};

    VX_link #(
        .INSTANCE_ID ("sm-in"),
        .DATAW   ($bits(noc_sm_req_flit_t)),
        .CLASSES (2),
        .SER     (4),
        .STAGES  (1),
        .CREDITS ({16'd4, 16'd8}),
        .MAX_LEN ({16'(NOC_SECTORS), 16'(NOC_REQ_MAX_LEN)})
    ) sm_in (
        .clk       (clk),
        .reset     (reset),
        .in_valid  (in_valid[4:3]),
        .in_head   (in_head[4:3]),
        .in_tail   (in_tail[4:3]),
        .in_data   (smi_in),
        .in_ready  (in_ready[4:3]),
        `UNUSED_PIN (empty),
        .out_valid (out_valid[4:3]),
        .out_head  (out_head[4:3]),
        .out_tail  (out_tail[4:3]),
        .out_data  (smi_out),
        .out_ready (out_ready[4:3])
    );

    assign out_field[3] = sm_req_fields(smi_out[0].hdr);
    assign out_field[4] = sm_rsp_fields(smi_out[1].hdr[SRQW-1 -: SRSW]);
    for (genvar i = 0; i < 2; ++i) begin : g_smi
        assign out_data[3 + i]  = NOC_LINE_BITS'(smi_out[i].data);
        assign out_trace[3 + i] = 64'(smi_out[i].trace);
    end

    // Functions.

    noc_byte_code_t code;
    assign code = noc_code_bytes(fn_mask);

    assign fn_len[0]    = 8'(noc_req_len(noc_req_op_e'(fn_op), fn_smask, noc_bytes_e'(fn_bytes)));
    assign fn_len[1]    = 8'(noc_rsp_len(noc_rsp_op_e'(fn_op), fn_smask, 1));
    assign fn_len[2]    = 8'(noc_rsp_len(noc_rsp_op_e'(fn_op), fn_smask, 2));
    assign fn_len[3]    = 8'(noc_rsp_len(noc_rsp_op_e'(fn_op), fn_smask, 4));
    assign fn_sector    = 8'(noc_kth_sector(fn_smask, fn_k));
    assign fn_byte_mask = noc_byte_mask(fn_smask, noc_bytes_e'(fn_bytes), fn_first, fn_last);
    assign fn_code      = {8'(code.last), 8'(code.first), 8'(code.bytes), 8'(code.smask)};

    // Policies, "home only" in element 0 and with remote caching in element 1.

    noc_node_t self, rqst;
    noc_home_t home;
    assign self = '{part: NOC_PART_WIDTH'(pol_self[0]), kind: noc_kind_e'(pol_self[1][1:0]), index: NOC_INDEX_WIDTH'(pol_self[2])};
    assign rqst = '{part: NOC_PART_WIDTH'(pol_rqst_part), kind: NOC_SM, index: '0};
    `UNUSED_VAR ({pol_self, pol_line, pol_rqst_part})

    VX_addr_map addr_map (
        .line (pol_line[NOC_ADDR_WIDTH-1:0]),
        .home (home)
    );
    assign pol_home   = {8'(home.slice), 8'(home.part)};
    assign pol_remote = noc_is_remote(rqst, home);

    for (genvar r = 0; r < 2; ++r) begin : g_policy
        noc_node_t dst;
        VX_noc_route #(
            .REMOTE_CACHING (r)
        ) route (
            .self  (self),
            .home  (home),
            .dst   (dst),
            .leave (pol_leave[r])
        );
        assign pol_dst[r] = {8'(dst.index), 8'(dst.kind), 8'(dst.part)};

        VX_l2_alloc #(
            .REMOTE_CACHING (r)
        ) alloc (
            .self (self),
            .home (home),
            .hint (noc_hint_e'(pol_hint)),
            .keep (pol_keep[r])
        );
    end

    wire coh_write_ready, coh_inv_valid, coh_fence_ready;
    VX_l2_coh coh (
        .clk         (clk),
        .reset       (reset),
        .write_valid (1'b1),
        .write_addr  (pol_line[NOC_ADDR_WIDTH-1:0]),
        .write_rqst  (rqst),
        .write_ready (coh_write_ready),
        .inv_valid   (coh_inv_valid),
        `UNUSED_PIN (inv_addr),
        `UNUSED_PIN (inv_dst),
        .inv_ready   (1'b0),
        .ack_valid   (1'b0),
        .ack_tag     ('0),
        .fence_ready (coh_fence_ready)
    );
    assign pol_quiet = coh_write_ready && !coh_inv_valid && coh_fence_ready;

endmodule
