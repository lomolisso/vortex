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

// Use counters of one memory bank, in simulators built with RAM_STATS only: they cost about
// a tenth of the build time. With +ram_stats=<file> each bank adds one line to that file when
// the simulation ends; hw/scripts/ram_stats.py reads it.
//
//   enabled  cycles in which an access starts; idle is the rest. A memory with
//            INTERVAL 2 is thus at most half enabled.
//   wbits    bits written, after the mask.
//   both     cycles with a read and a write. The behavioural one-port memory does both
//            at one address; a one-port macro cannot.
//
// Reset cycles do not count. LATENCY 0 is an asynchronous read: `read` of such a memory
// says that the output is looked at, often always.

`ifdef RAM_STATS
`TRACING_OFF
module VX_ram_stats #(
    parameter DATAW    = 32,
    parameter SIZE     = 64,
    parameter MASKW    = 1,
    parameter `STRING PORTS = "1R1W",
    parameter BANK     = 0,
    parameter BANKS    = 1,
    parameter LATENCY  = 1,
    parameter INTERVAL = 1,
    parameter SRAM     = 0
) (
    input wire             clk,
    input wire             reset,
    input wire             read,
    input wire             write,
    input wire [MASKW-1:0] wmask
);
    localparam longint MASK_BITS = 64'(DATAW) / 64'(MASKW);

    string  file, cells;
    integer fd;
    reg     on;
    longint cycles, reads, writes, enabled, wbits, both;

    initial begin
        on      = $value$plusargs("ram_stats=%s", file) != 0;
        if (SRAM != 0) cells = "sram"; else cells = "flops";
        cycles  = 0;
        reads   = 0;
        writes  = 0;
        enabled = 0;
        wbits   = 0;
        both    = 0;
    end

    always @(posedge clk) begin
        if (on && ~reset) begin
            cycles <= cycles + 1;
            if (read) begin
                reads <= reads + 1;
            end
            if (write) begin
                writes <= writes + 1;
                wbits  <= wbits + longint'($countones(wmask)) * MASK_BITS;
            end
            if (read || write) begin
                enabled <= enabled + 1;
            end
            if (read && write) begin
                both <= both + 1;
            end
        end
    end

    final begin
        if (on) begin
            fd = $fopen(file, "a");
            $fwrite(fd, "%m\t%0d\t%0d\t%0d\t%0d\t%0d\t%s\t%0d\t%0d\t%s\t%0d\t%0d\t%0d\t%0d\t%0d\t%0d\n",
                BANK, BANKS, SIZE, DATAW, MASK_BITS, PORTS, LATENCY, INTERVAL, cells,
                cycles, reads, writes, enabled, wbits, both);
            $fclose(fd);
        end
    end

endmodule
`TRACING_ON
`endif
