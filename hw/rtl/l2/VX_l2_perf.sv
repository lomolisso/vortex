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

// Counts what a slice does. The bank counters are pulses taken at the ports of
// the memories, so an access that the control did not mean to make shows.
module VX_l2_perf import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter N = L2_LANES,
    parameter B = L2_BANKS
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire [N-1:0][L2_WAITS-1:0]   waits,
    input  wire [N-1:0]                 hits,
    input  wire [N-1:0]                 misses,
    input  wire [N-1:0]                 tag_reads,
    input  wire [N-1:0]                 tag_writes,
    input  wire [B-1:0]                 data_reads,
    input  wire [B-1:0]                 data_writes,
    input  wire [N-1:0][1:0]            oper_reads,
    input  wire [N-1:0][1:0]            oper_writes,
    input  wire [N-1:0][1:0]            record_reads,
    input  wire [N-1:0][1:0]            record_writes,
    input  l2_count_t [1:0]             requests,
    input  wire                         fwd_flit,
    input  wire                         mem_read,
    input  wire                         mem_write,
    input  wire [NOC_LEN_WIDTH-1:0]     mem_read_sectors,
    input  wire [NOC_LEN_WIDTH-1:0]     mem_write_sectors,

    output l2_perf_t                    perf
);
    localparam CW = `CLOG2(N + 1);

    l2_perf_t perf_r;

    wire [L2_WAITS-1:0][CW-1:0] wait_sum;
    wire [CW-1:0] hit_sum, miss_sum;
    `POP_COUNT(hit_sum, hits);
    `POP_COUNT(miss_sum, misses);
    for (genvar w = 0; w < L2_WAITS; ++w) begin : g_waits
        wire [N-1:0] lanes;
        for (genvar l = 0; l < N; ++l) begin : g_lanes
            assign lanes[l] = waits[l][w];
        end
        `POP_COUNT(wait_sum[w], lanes);
        always @(posedge clk) begin
            perf_r.waits[w] <= reset ? '0 : (perf_r.waits[w] + PERF_CTR_BITS'(wait_sum[w]));
        end
    end

    for (genvar l = 0; l < N; ++l) begin : g_tags
        always @(posedge clk) begin
            perf_r.tags[l].reads  <= reset ? '0 : (perf_r.tags[l].reads + PERF_CTR_BITS'(tag_reads[l]));
            perf_r.tags[l].writes <= reset ? '0 : (perf_r.tags[l].writes + PERF_CTR_BITS'(tag_writes[l]));
        end
        for (genvar b = 0; b < 2; ++b) begin : g_banks
            always @(posedge clk) begin
                perf_r.operands[2*l+b].reads  <= reset ? '0 : (perf_r.operands[2*l+b].reads + PERF_CTR_BITS'(oper_reads[l][b]));
                perf_r.operands[2*l+b].writes <= reset ? '0 : (perf_r.operands[2*l+b].writes + PERF_CTR_BITS'(oper_writes[l][b]));
                perf_r.records[2*l+b].reads   <= reset ? '0 : (perf_r.records[2*l+b].reads + PERF_CTR_BITS'(record_reads[l][b]));
                perf_r.records[2*l+b].writes  <= reset ? '0 : (perf_r.records[2*l+b].writes + PERF_CTR_BITS'(record_writes[l][b]));
            end
        end
    end

    for (genvar b = 0; b < B; ++b) begin : g_data
        always @(posedge clk) begin
            perf_r.data[b].reads  <= reset ? '0 : (perf_r.data[b].reads + PERF_CTR_BITS'(data_reads[b]));
            perf_r.data[b].writes <= reset ? '0 : (perf_r.data[b].writes + PERF_CTR_BITS'(data_writes[b]));
        end
    end

    for (genvar k = 0; k < L2_CLASSES; ++k) begin : g_classes
        for (genvar p = 0; p < NOC_PARTITIONS; ++p) begin : g_parts
            wire [1:0] counts;
            for (genvar i = 0; i < 2; ++i) begin : g_sides
                assign counts[i] = requests[i].valid && (32'(requests[i].kind) == k) && (requests[i].part == NOC_PART_WIDTH'(p));
            end
            wire [NOC_LEN_WIDTH:0] sectors = (NOC_LEN_WIDTH+1)'(counts[0] ? requests[0].sectors : '0)
                                           + (NOC_LEN_WIDTH+1)'(counts[1] ? requests[1].sectors : '0);
            always @(posedge clk) begin
                perf_r.requests[k][p] <= reset ? '0 : (perf_r.requests[k][p] + PERF_CTR_BITS'(counts[0]) + PERF_CTR_BITS'(counts[1]));
                perf_r.bytes[k][p]    <= reset ? '0 : (perf_r.bytes[k][p] + PERF_CTR_BITS'(sectors) * NOC_SECTOR_SIZE);
            end
        end
    end

    always @(posedge clk) begin
        if (reset) begin
            perf_r.cycles          <= '0;
            perf_r.fwd_flits       <= '0;
            perf_r.hits            <= '0;
            perf_r.misses          <= '0;
            perf_r.mem_reads       <= '0;
            perf_r.mem_read_bytes  <= '0;
            perf_r.mem_writes      <= '0;
            perf_r.mem_write_bytes <= '0;
        end else begin
            perf_r.cycles          <= perf_r.cycles + PERF_CTR_BITS'(1);
            perf_r.fwd_flits       <= perf_r.fwd_flits + PERF_CTR_BITS'(fwd_flit);
            perf_r.hits            <= perf_r.hits + PERF_CTR_BITS'(hit_sum);
            perf_r.misses          <= perf_r.misses + PERF_CTR_BITS'(miss_sum);
            perf_r.mem_reads       <= perf_r.mem_reads + PERF_CTR_BITS'(mem_read);
            perf_r.mem_read_bytes  <= perf_r.mem_read_bytes + PERF_CTR_BITS'(mem_read_sectors) * NOC_SECTOR_SIZE;
            perf_r.mem_writes      <= perf_r.mem_writes + PERF_CTR_BITS'(mem_write);
            perf_r.mem_write_bytes <= perf_r.mem_write_bytes + PERF_CTR_BITS'(mem_write_sectors) * NOC_SECTOR_SIZE;
        end
    end

    assign perf = perf_r;

endmodule
