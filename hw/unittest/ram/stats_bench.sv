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

`include "VX_platform.vh"

// Memories of every kind under accesses that depend on the cycle only, so that the
// counts can be worked out by hand (stats_expect.tsv). 1200 cycles after reset.
module stats_bench;
    localparam N = 1200;
    reg clk = 0;
    reg reset = 1;
    integer t = 0;
    always #1 clk = ~clk;
    always @(posedge clk) begin
        if (reset) begin
            // these accesses must not count
            t <= t + 1;
            if (t == 5) begin
                reset <= 0;
                t <= 0;
            end
        end else begin
            t <= t + 1;
            if (t == N-1) $finish;
        end
    end

`define IDLE_PORTS .rdata(), .rd_ready(), .wr_ready(), .wdata('0)
    wire [5:0] a = t[5:0];

    // reads 1/2 or 1/4 of the cycles, writes half of the bytes in 1/4
    VX_ram #(.DATAW(32), .SIZE(64), .MASKW(4), .PORTS("1RW"), .BANKS(2)) one_port (
        .clk, .reset, .raddr({2{a}}), .waddr({2{a}}), .wmask({2{4'b0101}}),
        .read({t % 4 >= 2, t % 4 == 2}), .write({t % 4 == 1, t % 4 == 0}), `IDLE_PORTS);

    VX_ram #(.DATAW(64), .SIZE(256), .PORTS("1R1W"), .LATENCY(2), .STORE("SRAM")) two_port (
        .clk, .reset, .raddr(8'(t)), .waddr(8'(t + 1)), .wmask(1'b1),
        .read(1'b1), .write(t % 3 == 0), `IDLE_PORTS);

    // mask 00, 01, 10, 11 in turn: a write of nothing is an access of 0 bits
    VX_ram #(.DATAW(40), .SIZE(64), .MASKW(2), .PORTS("1R1W")) masked (
        .clk, .reset, .raddr(a), .waddr(6'(a + 1)), .wmask(t[2:1]),
        .read(t % 5 == 0), .write(t % 2 == 0), `IDLE_PORTS);

    VX_ram #(.DATAW(64), .SIZE(512), .MASKW(8), .PORTS("1RW"), .INTERVAL(2), .LATENCY(2)) interval2 (
        .clk, .reset, .raddr(9'(t)), .waddr(9'(t)), .wmask(8'h0f),
        .read((t % 2 == 0) && (t % 8 != 0)), .write(t % 8 == 0), `IDLE_PORTS);

    // a register in front of the memory: the counter sits behind it
    VX_ram #(.DATAW(32), .SIZE(512), .PORTS("1R1W"), .INTERVAL(2), .LATENCY(3)) latency3 (
        .clk, .reset, .raddr(9'(t)), .waddr(9'(t + 7)), .wmask(1'b1),
        .read(t % 6 == 2), .write(t % 4 == 0), `IDLE_PORTS);

    VX_ram #(.DATAW(32), .SIZE(32), .LATENCY(0), .STORE("FLOPS"), .COLLISION("OLD")) async (
        .clk, .reset, .raddr(5'(t)), .waddr(5'(t)), .wmask(1'b1),
        .read(1'b1), .write(t % 10 == 0), `IDLE_PORTS);

    VX_dp_ram #(.DATAW(32), .SIZE(64), .WRENW(4), .OUT_REG(1)) dp (
        .clk, .reset, .raddr(a), .waddr(a), .wren(4'b0111), .wdata('0), .rdata(),
        .read(t % 2 == 1), .write(t % 4 == 1));

    // wren of a memory without a mask means nothing
    VX_sp_ram #(.DATAW(16), .SIZE(64), .OUT_REG(1)) sp (
        .clk, .reset, .addr(a), .wren(1'b0), .wdata('0), .rdata(),
        .read(t % 6 == 3), .write(t % 6 == 0));

    // a cache's line fill: the victim is read while the new data is written
    VX_sp_ram #(.DATAW(32), .SIZE(64), .OUT_REG(1), .RDW_MODE("R")) sp_fill (
        .clk, .reset, .addr(a), .wren(1'b1), .wdata('0), .rdata(),
        .read(t % 2 == 0), .write(t % 3 == 0));
endmodule
