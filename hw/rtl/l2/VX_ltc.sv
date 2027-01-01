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

// One LTC: its L2 slices, for each its channel of this LTC's memory controller,
// its lane to the hub and its ends of the partition links. The slices have
// nothing in common.
//
// sim/simx/mem/ltc_lane.h is what belongs to one slice in C++, cycle for cycle.
module VX_ltc import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*, VX_part_pkg::*; #(
    parameter `STRING INSTANCE_ID = "",
    parameter PARTITION_ID  = 0,
    parameter LTC_ID        = 0,     // in the partition
    parameter HUB_REQ_DATAW = $bits(l2_mem_req_t),
    parameter HUB_RSP_DATAW = $bits(l2_mem_rsp_t),
    parameter NUM_SLICES    = SLICES_PER_LTC
) (
    input  wire                 clk,
    input  wire                 reset,

    // The crossbars' side.
    input  wire [NUM_SLICES-1:0] req_valid,
    input  wire [NUM_SLICES-1:0] req_head,
    input  wire [NUM_SLICES-1:0] req_tail,
    input  noc_req_flit_t [NUM_SLICES-1:0] req_flit,
    output wire [NUM_SLICES-1:0] req_ready,
    output wire [NUM_SLICES-1:0] rsp_valid,
    output wire [NUM_SLICES-1:0] rsp_head,
    output wire [NUM_SLICES-1:0] rsp_tail,
    output noc_rsp_flit_t [NUM_SLICES-1:0] rsp_flit,
    input  wire [NUM_SLICES-1:0] rsp_ready,

    // To the slice of the same number in the other partitions: wires only, up to
    // the level that has all partitions.
    output part_wires_t [NUM_SLICES-1:0][PART_LINKS-1:0] link_out,
    input  part_wires_t [NUM_SLICES-1:0][PART_LINKS-1:0] link_in,

    // System memory and I/O, one lane per slice in each direction, as the slice's
    // memory packets: l2_mem_req_t and l2_mem_rsp_t. Each request is answered.
    output wire [NUM_SLICES-1:0] hub_req_valid,
    output wire [NUM_SLICES-1:0] hub_req_head,
    output wire [NUM_SLICES-1:0] hub_req_tail,
    output wire [NUM_SLICES-1:0][HUB_REQ_DATAW-1:0] hub_req_data,
    input  wire [NUM_SLICES-1:0] hub_req_ready,
    input  wire [NUM_SLICES-1:0] hub_rsp_valid,
    input  wire [NUM_SLICES-1:0][HUB_RSP_DATAW-1:0] hub_rsp_data,
    output wire [NUM_SLICES-1:0] hub_rsp_ready,

`ifdef PERF_ENABLE
    output cache_perf_t [NUM_SLICES-1:0] slice_perf,
`endif

    VX_mem_bus_if.master        mem_bus_if [NUM_SLICES * L2_MEM_PORTS]
);
    `STATIC_ASSERT(L2_MEM_PORTS == 1, ("a slice has one channel of its memory controller"))
    `STATIC_ASSERT(L2_MEM_BYTES == L2_SECTOR_SIZE, ("the slices use the memory bus at its full width"))
    `STATIC_ASSERT(HUB_REQ_DATAW == $bits(l2_mem_req_t) && HUB_RSP_DATAW == $bits(l2_mem_rsp_t), ("a hub lane carries the slice's memory packets"))

    `HIER_ROW (("HIER VX_ltc %0d in VX_mp %0d: %0d VX_l2_slice, %0d memory ports",
        PARTITION_ID * MPS_PER_PARTITION * LTCS_PER_MP + LTC_ID, PARTITION_ID * MPS_PER_PARTITION + LTC_ID / LTCS_PER_MP,
        NUM_SLICES, NUM_SLICES * L2_MEM_PORTS))

    for (genvar s = 0; s < NUM_SLICES; ++s) begin : g_slices
        localparam SLICE = LTC_ID * NUM_SLICES + s;     // in the partition

        `HIER_ROW (("HIER VX_l2_slice %0d in VX_ltc %0d: %0d memory ports",
            PARTITION_ID * SLICES_PER_PARTITION + SLICE, PARTITION_ID * MPS_PER_PARTITION * LTCS_PER_MP + LTC_ID, L2_MEM_PORTS))

        wire noc_node_t self = '{part: NOC_PART_WIDTH'(PARTITION_ID), kind: NOC_SLICE, index: NOC_INDEX_WIDTH'(SLICE)};

        // Requests of other partitions, and their replies.
        wire           far_req_valid, far_req_head, far_req_tail, far_req_ready;
        noc_req_flit_t far_req;
        wire           far_rsp_valid, far_rsp_ready;
        noc_rsp_flit_t far_rsp;
        // Requests of this partition for homes elsewhere, and what comes back.
        wire           fwd_valid, fwd_head, fwd_tail, fwd_ready;
        noc_req_flit_t fwd;
        wire           lrsp_valid, lrsp_ready;
        noc_rsp_flit_t lrsp;

        wire           mem_req_valid, mem_req_head, mem_req_tail, mem_req_ready;
        l2_mem_req_t   mem_req;
        wire           mem_rsp_valid, mem_rsp_ready;
        l2_mem_rsp_t   mem_rsp;

        // A reply is one flit.
        wire           far_rsp_head, far_rsp_tail;
        `UNUSED_VAR ({far_rsp_head, far_rsp_tail})

    `ifdef NOC_TEST_SLOW_SLICE
        // For the tests of the order between slices: the last one takes a request
        // each NOC_TEST_SLOW_SLICE cycles.
        reg [31:0] slow_r;
        always @(posedge clk) begin
            slow_r <= (reset || slow_r == 32'(`NOC_TEST_SLOW_SLICE - 1)) ? '0 : slow_r + 32'd1;
        end
        wire open = (slow_r == '0) || (SLICE != SLICES_PER_PARTITION - 1);
    `else
        wire open = 1'b1;
    `endif
        wire near_ready;
        assign req_ready[s] = near_ready && open;

    `ifdef PERF_ENABLE
        // The counters that today's caches share. A slice counts its misses for
        // reads, atomics and partial stores together, and nothing of the time that
        // memory takes.
        l2_perf_t    perf;
        cache_perf_t shared;
        always @(*) begin
            shared = '0;
            for (integer p = 0; p < NOC_PARTITIONS; ++p) begin
                shared.reads  = shared.reads + perf.requests[L2_READS][p] + perf.requests[L2_ATOMICS][p];
                shared.writes = shared.writes + perf.requests[L2_WRITES][p];
            end
            shared.read_misses = perf.misses;
            shared.evictions   = perf.mem_writes;
            shared.bank_stalls = perf.waits[L2_NO_LINE] + perf.waits[L2_NO_WAY];
            shared.mshr_stalls = perf.waits[L2_NO_ENTRY] + perf.waits[L2_NO_RECORD];
        end
        assign slice_perf[s] = shared;
        `UNUSED_VAR (perf)
    `endif
    `ifdef SIMULATION
        l2_commit_t [L2_LANES-1:0] commit;
        `UNUSED_VAR (commit)
    `endif

        VX_l2_slice slice (
            .clk           (clk),
            .reset         (reset),
            .self          (self),
            .req_valid     ({far_req_valid, req_valid[s] && open}),
            .req_head      ({far_req_head, req_head[s]}),
            .req_tail      ({far_req_tail, req_tail[s]}),
            .req           ({far_req, req_flit[s]}),
            .req_ready     ({far_req_ready, near_ready}),
            .rsp_valid     ({far_rsp_valid, rsp_valid[s]}),
            .rsp_head      ({far_rsp_head, rsp_head[s]}),
            .rsp_tail      ({far_rsp_tail, rsp_tail[s]}),
            .rsp           ({far_rsp, rsp_flit[s]}),
            .rsp_ready     ({far_rsp_ready, rsp_ready[s]}),
            .fwd_valid     (fwd_valid),
            .fwd_head      (fwd_head),
            .fwd_tail      (fwd_tail),
            .fwd           (fwd),
            .fwd_ready     (fwd_ready),
            .lrsp_valid    (lrsp_valid),
            .lrsp_head     (1'b1),
            .lrsp_tail     (1'b1),
            .lrsp          (lrsp),
            .lrsp_ready    (lrsp_ready),
            .mem_req_valid (mem_req_valid),
            .mem_req_head  (mem_req_head),
            .mem_req_tail  (mem_req_tail),
            .mem_req       (mem_req),
            .mem_req_ready (mem_req_ready),
            .mem_rsp_valid (mem_rsp_valid),
            .mem_rsp       (mem_rsp),
            .mem_rsp_ready (mem_rsp_ready)
        `ifdef PERF_ENABLE
            ,
            .perf          (perf)
        `endif
        `ifdef SIMULATION
            ,
            .commit        (commit)
        `endif
        );

        if (NOC_PARTITIONS > 1) begin : g_links
        `ifdef PERF_ENABLE
            part_perf_t link_perf;
            `UNUSED_VAR (link_perf)
        `endif
            VX_part_port #(
                .INSTANCE_ID (`SFORMATF(("%s-l2s%0d", INSTANCE_ID, SLICE)))
            ) port (
                .clk        (clk),
                .reset      (reset),
                .part       (self.part),
                .fwd_valid  (fwd_valid),
                .fwd_head   (fwd_head),
                .fwd_tail   (fwd_tail),
                .fwd        (fwd),
                .fwd_ready  (fwd_ready),
                .req_valid  (far_req_valid),
                .req_head   (far_req_head),
                .req_tail   (far_req_tail),
                .req        (far_req),
                .req_ready  (far_req_ready),
                .rsp_valid  (far_rsp_valid),
                .rsp        (far_rsp),
                .rsp_ready  (far_rsp_ready),
                .lrsp_valid (lrsp_valid),
                .lrsp       (lrsp),
                .lrsp_ready (lrsp_ready),
                .link_out   (link_out[s]),
                .link_in    (link_in[s])
            `ifdef PERF_ENABLE
                ,
                .perf       (link_perf)
            `endif
            );
        end else begin : g_no_links
            assign far_req_valid = 1'b0;
            assign far_req_head  = 1'b0;
            assign far_req_tail  = 1'b0;
            assign far_req       = '0;
            assign far_rsp_ready = 1'b0;
            assign fwd_ready     = 1'b0;
            assign lrsp_valid    = 1'b0;
            assign lrsp          = '0;
            assign link_out[s]   = '0;
            `UNUSED_VAR ({far_req_ready, far_rsp, fwd_head, fwd_tail, fwd, lrsp_ready, link_in[s]})
            `RUNTIME_ASSERT(~(fwd_valid || far_rsp_valid), ("%t: *** %s: a packet for another partition", $time, INSTANCE_ID))
        end

        wire         dram_req_valid, dram_req_head, dram_req_tail, dram_req_ready;
        l2_mem_req_t dram_req;
        wire         dram_rsp_valid, dram_rsp_ready;
        l2_mem_rsp_t dram_rsp;

        VX_ltc_split split (
            .clk            (clk),
            .reset          (reset),
            .mem_req_valid  (mem_req_valid),
            .mem_req_head   (mem_req_head),
            .mem_req_tail   (mem_req_tail),
            .mem_req        (mem_req),
            .mem_req_ready  (mem_req_ready),
            .mem_rsp_valid  (mem_rsp_valid),
            .mem_rsp        (mem_rsp),
            .mem_rsp_ready  (mem_rsp_ready),
            .dram_req_valid (dram_req_valid),
            .dram_req_head  (dram_req_head),
            .dram_req_tail  (dram_req_tail),
            .dram_req       (dram_req),
            .dram_req_ready (dram_req_ready),
            .dram_rsp_valid (dram_rsp_valid),
            .dram_rsp       (dram_rsp),
            .dram_rsp_ready (dram_rsp_ready),
            .hub_req_valid  (hub_req_valid[s]),
            .hub_req_head   (hub_req_head[s]),
            .hub_req_tail   (hub_req_tail[s]),
            .hub_req        (hub_req_data[s]),
            .hub_req_ready  (hub_req_ready[s]),
            .hub_rsp_valid  (hub_rsp_valid[s]),
            .hub_rsp        (hub_rsp_data[s]),
            .hub_rsp_ready  (hub_rsp_ready[s])
        );

        VX_mem_bus_if #(
            .DATA_SIZE (L2_SECTOR_SIZE),
            .TAG_WIDTH (L2_MEM_TAG_WIDTH)
        ) slice_mem_bus_if();

        // The memory below the L2 works on places, the slice and the hub on addresses.
        `ASSIGN_VX_MEM_BUS_HASH_IF (mem_bus_if[s], slice_mem_bus_if, L2_SECTOR_SIZE);

        VX_noc_mem_bus #(
            .INSTANCE_ID (`SFORMATF(("%s-l2s%0d-mem", INSTANCE_ID, SLICE))),
            .MEM_BYTES   (L2_MEM_BYTES),
            .TAG_WIDTH   (L2_MEM_TAG_WIDTH)
        ) dram (
            .clk        (clk),
            .reset      (reset),
            .req_valid  (dram_req_valid),
            .req_head   (dram_req_head),
            .req_tail   (dram_req_tail),
            .req_hdr    (dram_req.hdr),
            .req_byteen (dram_req.byteen),
            .req_data   (dram_req.data),
        `ifdef SIMULATION
            .req_uuid   (`UP(UUID_WIDTH)'(dram_req.trace)),
        `else
            .req_uuid   ('0),
        `endif
            .req_ready  (dram_req_ready),
            .rsp_valid  (dram_rsp_valid),
            .rsp_hdr    (dram_rsp.hdr),
            .rsp_data   (dram_rsp.data),
            .rsp_ready  (dram_rsp_ready),
            .mem_bus_if (slice_mem_bus_if)
        );

    `ifdef TRAFFIC_STATS
        // Requests of this partition's SMs, and those that come over the link.
        for (genvar k = 0; k < 2; ++k) begin : g_traffic
            VX_traffic_packet #(
                .LEVEL  ("l2"),
                .CLIENT ("sm"),
                .PLACE  (`SFORMATF(("partition%0d-slice%0d", PARTITION_ID, SLICE))),
                .SLICE  (PARTITION_ID * SLICES_PER_PARTITION + SLICE)
            ) traffic (
                .clk   (clk),
                .reset (reset),
                .fire  (k ? (far_req_valid && far_req_ready) : (req_valid[s] && req_ready[s])),
                .head  (k ? far_req_head : req_head[s]),
                .tail  (k ? far_req_tail : req_tail[s]),
                .flit  (k ? far_req : req_flit[s])
            );
        end
    `endif
    end

endmodule
