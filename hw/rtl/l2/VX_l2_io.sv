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

// I/O accesses. They go to memory one after the other, in the order in which
// they came, and nothing of them is kept. One entry is given out per cycle.
module VX_l2_io import VX_noc_pkg::*, VX_l2_pkg::*; (
    input  wire                         clk,
    input  wire                         reset,
    input  noc_node_t                   self,

    // the flits at the inputs
    input  wire                         first_side,     // served before the other
    input  wire [1:0]                   valid,
    input  noc_req_flit_t [1:0]         flit,
    input  wire [1:0]                   tail,
    input  wire [1:0][NOC_LEN_WIDTH-1:0] count,         // flits of the packet before this one
    output wire [1:0]                   take,

    output wire [L2_IOS-1:0]            busy,           // memory has not answered

    output wire                         out_valid,
    output wire [L2_IOW-1:0]            out_index,
    output wire [NOC_SECTORS-1:0]       out_smask,
    input  wire                         out_take,
    input  wire [L2_IOW-1:0]            read_index,     // while it is sent
    output l2_io_t                      read_req,
    output wire [NOC_LINE_SIZE-1:0]     read_mask,
    output wire [NOC_LINE_BITS-1:0]     read_data,

    input  wire                         rsp_valid,
    input  wire [L2_IOW-1:0]            rsp_index,
    input  l2_mem_rsp_t                 rsp,

    output wire [1:0][L2_IOS-1:0]       answer_valid,   // of each side
    output l2_answer_t [L2_IOS-1:0]     answer,
    output wire [L2_IOS-1:0][NOC_LINE_BITS-1:0] data,
    input  wire [1:0][L2_IOS-1:0]       answer_taken
);
    localparam S = NOC_SECTORS;

    typedef struct packed {
        l2_io_t                     io;
        noc_node_t                  ret;
        logic [NOC_TAG_WIDTH-1:0]   tag;
        logic                       ackw;
    } entry_t;

    reg     [L2_IOS-1:0]                    used, full, done;
    entry_t [L2_IOS-1:0]                    entries;
    reg     [L2_IOS-1:0][S-1:0]             to_come;
    reg     [L2_IOS-1:0][NOC_LINE_SIZE-1:0] mask;
    reg     [L2_IOS-1:0][NOC_LINE_BITS-1:0] data_r;
    reg     [L2_IOW-1:0]                    io_in, io_out;
    reg     [1:0][L2_IOW-1:0]               mine;       // of the packet each side is in

    wire [1:0] start, starts;
    assign start = {count[1] == '0, count[0] == '0};
    wire open = ~used[io_in];
    wire first_starts = valid[first_side] && start[first_side];
    assign starts[0]  = valid[0] && start[0] && open && (~first_side || ~first_starts);
    assign starts[1]  = valid[1] && start[1] && open && (first_side || ~first_starts);
    assign take       = valid & (~start | starts);

    wire [1:0][L2_IOW-1:0]        at;
    wire [1:0]                    mask_flit, writes;
    wire [1:0][L2_SECTW-1:0]      sector;
    wire [1:0][NOC_LINE_SIZE-1:0] byte_mask;
    entry_t [1:0]                 entry_n;

    for (genvar i = 0; i < 2; ++i) begin : g_sides
        noc_req_hdr_t hdr;
        assign hdr = flit[i].hdr;
        wire has_mask       = noc_has_mask_flit(hdr.op, hdr.bytes);
        assign at[i]        = start[i] ? io_in : mine[i];
        assign mask_flit[i] = take[i] && has_mask && start[i];
        assign writes[i]    = take[i] && noc_has_payload(hdr.op) && ~mask_flit[i];
        assign sector[i]    = noc_kth_sector(hdr.smask, count[i] - NOC_LEN_WIDTH'(has_mask));
        assign byte_mask[i] = noc_byte_mask(hdr.smask, hdr.bytes, hdr.aux.first, hdr.aux.last);

        always @(*) begin
            entry_n[i].io.read  = (hdr.op == NOC_RD);
            entry_n[i].io.addr  = hdr.addr;
            entry_n[i].io.smask = hdr.smask;
            entry_n[i].ret      = hdr.ret;
            entry_n[i].tag      = hdr.tag;
            entry_n[i].ackw     = hdr.ackw;
        `ifdef SIMULATION
            entry_n[i].io.trace = flit[i].trace;
        `endif
        end

        always @(posedge clk) begin
            if (starts[i]) begin
                mine[i] <= io_in;
            end
        end
        `UNUSED_VAR (hdr)
        `RUNTIME_ASSERT(~take[i] || (hdr.op == NOC_RD) || (hdr.op == NOC_WR), ("I/O takes reads and writes only"))
    end

    for (genvar e = 0; e < L2_IOS; ++e) begin : g_entries
        wire [1:0] here, begins, sets_mask;
        for (genvar i = 0; i < 2; ++i) begin : g_sides
            assign here[i]      = take[i] && (at[i] == L2_IOW'(e));
            assign begins[i]    = starts[i] && (io_in == L2_IOW'(e));
            assign sets_mask[i] = mask_flit[i] && here[i];
        end
        wire from  = begins[1];
        wire comes = rsp_valid && (rsp_index == L2_IOW'(e));
        wire acked = comes && (rsp.hdr.op == NOC_ACK);
        wire [S-1:0] to_come_n = to_come[e] & ~rsp.hdr.smask;
        wire last  = comes && (acked || (to_come_n == '0));

        always @(posedge clk) begin
            if (| begins) begin
                used[e]    <= 1'b1;
                done[e]    <= 1'b0;
                entries[e] <= entry_n[from];
                to_come[e] <= entry_n[from].io.smask;
                mask[e]    <= sets_mask[from] ? flit[from].data[NOC_LINE_SIZE-1:0] : byte_mask[from];
            end else begin
                if (last) begin
                    done[e] <= 1'b1;
                end
                if (comes && ~acked) begin
                    to_come[e] <= to_come_n;
                end
                if ((acked && ~entries[e].ackw) || answer_taken[0][e] || answer_taken[1][e]) begin
                    used[e] <= 1'b0;
                end
            end
            if (| (here & tail)) begin
                full[e] <= 1'b1;
            end else if ((| begins) || (out_take && (io_out == L2_IOW'(e)))) begin
                full[e] <= 1'b0;
            end
            if (reset) begin
                used[e] <= 1'b0;
                full[e] <= 1'b0;
                done[e] <= 1'b0;
            end
        end

        for (genvar s = 0; s < S; ++s) begin : g_sectors
            wire [1:0] fills;
            assign fills[0] = here[0] && writes[0] && (sector[0] == L2_SECTW'(s));
            assign fills[1] = here[1] && writes[1] && (sector[1] == L2_SECTW'(s));
            always @(posedge clk) begin
                if (| fills) begin
                    data_r[e][s*NOC_SECTOR_BITS +: NOC_SECTOR_BITS] <= fills[1] ? flit[1].data : flit[0].data;
                end else if (comes && ~acked && rsp.hdr.smask[s]) begin
                    data_r[e][s*NOC_SECTOR_BITS +: NOC_SECTOR_BITS] <= rsp.data[(s % L2_MEM_SECTORS)*NOC_SECTOR_BITS +: NOC_SECTOR_BITS];
                end
            end
        end

        assign answer[e].dst   = entries[e].ret;
        assign answer[e].tag   = entries[e].tag;
        assign answer[e].smask = entries[e].io.read ? entries[e].io.smask : '0;
    `ifdef SIMULATION
        assign answer[e].trace = entries[e].io.trace;
    `endif
        wire away = (entries[e].ret.part != self.part);
        assign answer_valid[L2_XBAR][e] = used[e] && done[e] && ~away;
        assign answer_valid[L2_LINK][e] = used[e] && done[e] && away;
        `RUNTIME_ASSERT(~comes || (used[e] && ~done[e]), ("memory answers an I/O access that is not there"))
    end

    always @(posedge clk) begin
        if (reset) begin
            io_in  <= '0;
            io_out <= '0;
        end else begin
            io_in  <= L2_IOW'((32'(io_in) + 32'(| starts)) % L2_IOS);
            io_out <= L2_IOW'((32'(io_out) + 32'(out_take)) % L2_IOS);
        end
    end

    assign busy      = used & ~done;
    assign out_valid = used[io_out] && full[io_out];
    assign out_index = io_out;
    assign out_smask = entries[io_out].io.smask;
    assign read_req  = entries[read_index].io;
    assign read_mask = mask[read_index];
    assign read_data = data_r[read_index];
    assign data      = data_r;
    `UNUSED_VAR (self)
    `UNUSED_VAR (rsp)

endmodule
