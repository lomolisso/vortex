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

// The L2 controllers of all partitions with the links between them, as a GPU has
// them, and the ports of every slice in a form that a C++ bench can fill:
// headers as the bits that sw/common/packet_ref.h packs, everything in whole
// words. Slices are numbered partition by partition.
module VX_ltc_top import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*, VX_part_pkg::*; #(
    localparam N         = NOC_PARTITIONS * SLICES_PER_PARTITION,
    localparam REQ_WORDS = 5,
    localparam RSP_WORDS = 5,
    localparam NUM_INFO  = 11,
    localparam NUM_SETTING = 9,
    localparam NUM_PERF  = $bits(l2_perf_t) / $bits(l2_ctr_t),
    localparam NUM_PART  = $bits(part_perf_t) / $bits(part_ctr_t),
    localparam NUM_CACHE = $bits(cache_perf_t) / PERF_CTR_BITS
) (
    input  wire                             clk,
    input  wire                             reset,

    output wire [NUM_INFO-1:0][31:0]        info,
    output wire [NUM_SETTING-1:0][31:0]     setting,

    input  wire [N-1:0]                     req_valid,
    input  wire [N-1:0]                     req_head,
    input  wire [N-1:0]                     req_tail,
    input  wire [REQ_WORDS*32-1:0]          req_hdr [N],
    input  wire [NOC_SECTOR_BITS-1:0]       req_data [N],
    input  wire [63:0]                      req_trace [N],
    output wire [N-1:0]                     req_ready,

    output wire [N-1:0]                     rsp_valid,
    output wire [N-1:0]                     rsp_head,
    output wire [N-1:0]                     rsp_tail,
    output wire [RSP_WORDS*32-1:0]          rsp_hdr [N],
    output wire [NOC_LINE_BITS-1:0]         rsp_data [N],
    output wire [63:0]                      rsp_trace [N],
    input  wire [N-1:0]                     rsp_ready,

    output wire [N-1:0]                     bus_valid,
    output wire [N-1:0]                     bus_write,
    output wire [N-1:0]                     bus_io,
    output wire [63:0]                      bus_addr [N],     // in blocks
    output wire [31:0]                      bus_tag [N],
    output wire [L2_MEM_BYTES*8-1:0]        bus_data [N],
    output wire [63:0]                      bus_byteen [N],
    input  wire [N-1:0]                     bus_ready,

    input  wire [N-1:0]                     back_valid,
    input  wire [31:0]                      back_tag [N],
    input  wire [L2_MEM_BYTES*8-1:0]        back_data [N],
    output wire [N-1:0]                     back_ready,

    output wire [N-1:0]                     hub_req_valid,
    output wire [N-1:0]                     hub_req_head,
    output wire [N-1:0]                     hub_req_tail,
    output wire [REQ_WORDS*32-1:0]          hub_req_hdr [N],
    output wire [L2_MEM_BYTES*8-1:0]        hub_req_data [N],
    output wire [63:0]                      hub_req_byteen [N],
    output wire [63:0]                      hub_req_trace [N],
    input  wire [N-1:0]                     hub_req_ready,

    input  wire [N-1:0]                     hub_rsp_valid,
    input  wire [RSP_WORDS*32-1:0]          hub_rsp_hdr [N],
    input  wire [L2_MEM_BYTES*8-1:0]        hub_rsp_data [N],
    output wire [N-1:0]                     hub_rsp_ready,

    output wire [L2_LANES-1:0]              commit_valid [N],
    output wire [L2_LANES-1:0][63:0]        commit_trace [N],
    output wire [L2_LANES-1:0][7:0]         commit_smask [N],
    output wire [L2_LANES-1:0]              commit_fail [N],

    output wire [NUM_PERF-1:0][63:0]        perf [N],
    output wire [NUM_PART-1:0][63:0]        part_perf [N],
    output wire [NUM_CACHE-1:0][63:0]       cache_perf [N]    // what the GPU counts of a slice
);
    localparam HUB_REQ_DATAW = $bits(l2_mem_req_t);
    localparam HUB_RSP_DATAW = $bits(l2_mem_rsp_t);

    `STATIC_ASSERT($bits(noc_req_hdr_t) <= REQ_WORDS * 32, ("request header too wide"))
    `STATIC_ASSERT($bits(noc_rsp_hdr_t) <= RSP_WORDS * 32, ("reply header too wide"))
    `STATIC_ASSERT(NOC_PART_SLICES == SLICES_PER_PARTITION, ("two numbers of slices"))

    assign info = {
        32'($bits(noc_rsp_hdr_t)), 32'($bits(noc_req_hdr_t)), 32'(L2_MEM_BYTES), 32'(L2_WAYS), 32'(L2_SETS),
        32'(L2_LANES), 32'(NOC_SMLINE_WIDTH), 32'(NOC_GROUP_SIZE), 32'(NOC_PART_SLICES), 32'(NOC_PART_SMS),
        32'(NOC_PARTITIONS)
    };
    assign setting = {
        32'($bits(part_wires_t)), 32'(NOC_PARTITIONS - 1), 32'(`VX_CFG_PARTLINK_RSP_BYTES),
        32'(PART_RSP_STAGES), 32'(PART_RSP_SER), 32'(PART_RSP_CREDITS),
        32'(PART_REQ_STAGES), 32'(PART_REQ_SER), 32'(PART_REQ_CREDITS)
    };

    noc_req_flit_t [N-1:0] req;
    noc_rsp_flit_t [N-1:0] rsp;
    l2_mem_req_t   [N-1:0] hub_req;
    l2_mem_rsp_t   [N-1:0] hub_rsp;
    cache_perf_t   [N-1:0] slice_perf;

    VX_mem_bus_if #(
        .DATA_SIZE (L2_SECTOR_SIZE),
        .TAG_WIDTH (L2_MEM_TAG_WIDTH)
    ) mem_bus_if [N] ();

    part_wires_t [NOC_PARTITIONS-1:0][SLICES_PER_PARTITION-1:0][PART_LINKS-1:0] link_out, link_in;

    VX_part_fabric links (
        .clk   (clk),
        .reset (reset),
        .from  (link_out),
        .to    (link_in)
    );

    for (genvar i = 0; i < N; ++i) begin : g_ports
        assign req[i].trace   = $bits(req[i].trace)'(req_trace[i]);
        assign req[i].hdr     = noc_req_hdr_t'(req_hdr[i][$bits(noc_req_hdr_t)-1:0]);
        assign req[i].data    = req_data[i];
        assign rsp_hdr[i]     = (RSP_WORDS*32)'(rsp[i].hdr);
        assign rsp_data[i]    = rsp[i].data;
        assign rsp_trace[i]   = 64'(rsp[i].trace);

        assign bus_valid[i]   = mem_bus_if[i].req_valid;
        assign bus_write[i]   = mem_bus_if[i].req_data.rw;
        mem_bus_attr_t attr;
        assign attr           = mem_bus_if[i].req_data.attr;
        assign bus_io[i]      = attr.is_addr_io;
        `UNUSED_VAR (attr)
        assign bus_addr[i]    = 64'(mem_bus_if[i].req_data.addr);
        assign bus_tag[i]     = 32'(mem_bus_if[i].req_data.tag.value);
        assign bus_data[i]    = mem_bus_if[i].req_data.data;
        assign bus_byteen[i]  = 64'(mem_bus_if[i].req_data.byteen);
        assign mem_bus_if[i].req_ready = bus_ready[i];

        assign mem_bus_if[i].rsp_valid          = back_valid[i];
        assign mem_bus_if[i].rsp_data.data      = back_data[i];
        assign mem_bus_if[i].rsp_data.tag.uuid  = '0;
        assign mem_bus_if[i].rsp_data.tag.value = (L2_MEM_TAG_WIDTH - UUID_WIDTH)'(back_tag[i]);
        assign back_ready[i]  = mem_bus_if[i].rsp_ready;

        assign hub_req_hdr[i]    = (REQ_WORDS*32)'(hub_req[i].hdr);
        assign hub_req_data[i]   = hub_req[i].data;
        assign hub_req_byteen[i] = 64'(hub_req[i].byteen);
        assign hub_req_trace[i]  = 64'(hub_req[i].trace);
        assign hub_rsp[i].hdr    = noc_rsp_hdr_t'(hub_rsp_hdr[i][$bits(noc_rsp_hdr_t)-1:0]);
        assign hub_rsp[i].data   = hub_rsp_data[i];

        wire [NUM_CACHE-1:0][PERF_CTR_BITS-1:0] cache_list = slice_perf[i];
        for (genvar c = 0; c < NUM_CACHE; ++c) begin : g_cache
            assign cache_perf[i][c] = 64'(cache_list[c]);
        end
    end
    `UNUSED_VAR ({hub_rsp_valid})

    for (genvar p = 0; p < NOC_PARTITIONS; ++p) begin : g_parts
        for (genvar t = 0; t < SLICES_PER_PARTITION / SLICES_PER_LTC; ++t) begin : g_ltcs
            localparam M  = SLICES_PER_LTC;
            localparam AT = p * SLICES_PER_PARTITION + t * M;

            VX_mem_bus_if #(
                .DATA_SIZE (L2_SECTOR_SIZE),
                .TAG_WIDTH (L2_MEM_TAG_WIDTH)
            ) ltc_mem_bus_if [M] ();

            for (genvar i = 0; i < M; ++i) begin : g_mem
                `ASSIGN_VX_MEM_BUS_IF (mem_bus_if[AT + i], ltc_mem_bus_if[i]);
            end

            VX_ltc #(
                .INSTANCE_ID   (`SFORMATF(("p%0d-ltc%0d", p, t))),
                .PARTITION_ID  (p),
                .LTC_ID        (t),
                .HUB_REQ_DATAW (HUB_REQ_DATAW),
                .HUB_RSP_DATAW (HUB_RSP_DATAW)
            ) ltc (
                .clk           (clk),
                .reset         (reset),
                .req_valid     (req_valid[AT +: M]),
                .req_head      (req_head[AT +: M]),
                .req_tail      (req_tail[AT +: M]),
                .req_flit      (req[AT +: M]),
                .req_ready     (req_ready[AT +: M]),
                .rsp_valid     (rsp_valid[AT +: M]),
                .rsp_head      (rsp_head[AT +: M]),
                .rsp_tail      (rsp_tail[AT +: M]),
                .rsp_flit      (rsp[AT +: M]),
                .rsp_ready     (rsp_ready[AT +: M]),
                .link_out      (link_out[p][t * M +: M]),
                .link_in       (link_in[p][t * M +: M]),
                .hub_req_valid (hub_req_valid[AT +: M]),
                .hub_req_head  (hub_req_head[AT +: M]),
                .hub_req_tail  (hub_req_tail[AT +: M]),
                .hub_req_data  (hub_req[AT +: M]),
                .hub_req_ready (hub_req_ready[AT +: M]),
                .hub_rsp_valid (hub_rsp_valid[AT +: M]),
                .hub_rsp_data  (hub_rsp[AT +: M]),
                .hub_rsp_ready (hub_rsp_ready[AT +: M]),
                .slice_perf    (slice_perf[AT +: M]),
                .mem_bus_if    (ltc_mem_bus_if)
            );

            // Read where they are made: the levels above have no use for them.
            for (genvar i = 0; i < M; ++i) begin : g_slices
                l2_commit_t [L2_LANES-1:0] commit;
                l2_perf_t                  counters;
                part_perf_t                link_counters;
                assign commit   = ltc.g_slices[i].commit;
                assign counters = ltc.g_slices[i].perf;
                if (NOC_PARTITIONS > 1) begin : g_links
                    assign link_counters = ltc.g_slices[i].g_links.link_perf;
                end else begin : g_no_links
                    assign link_counters = '0;
                end

                for (genvar l = 0; l < L2_LANES; ++l) begin : g_commits
                    assign commit_valid[AT + i][l] = commit[l].valid;
                    assign commit_trace[AT + i][l] = 64'(commit[l].trace);
                    assign commit_smask[AT + i][l] = 8'(commit[l].smask);
                    assign commit_fail[AT + i][l]  = commit[l].sc_fail;
                end
                wire [NUM_PERF-1:0][$bits(l2_ctr_t)-1:0] counter_list = counters;
                for (genvar c = 0; c < NUM_PERF; ++c) begin : g_perf
                    assign perf[AT + i][c] = 64'(counter_list[c]);
                end
                wire [NUM_PART-1:0][$bits(part_ctr_t)-1:0] link_list = link_counters;
                for (genvar c = 0; c < NUM_PART; ++c) begin : g_part
                    assign part_perf[AT + i][c] = 64'(link_list[c]);
                end
            end
        end
    end

endmodule
