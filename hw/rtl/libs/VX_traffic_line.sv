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

// Counts the accesses of one interface that carries lines, blocks or parts of them, in
// simulators built with TRAFFIC_STATS only. sim/common/traffic_stats.h holds the
// definitions, for this model and SimX alike; docs/traffic_counters.md lists the levels.

// The address is 64 bits wide whatever the interface: with $bits(<interface member>) as a
// parameter value, Verilator 5.050 gives other interfaces of the design wrong widths.

`ifdef TRAFFIC_STATS
`include "dpi_traffic.vh"
`TRACING_OFF
module VX_traffic_line import VX_gpu_pkg::*; #(
    parameter `STRING LEVEL  = "",
    parameter `STRING CLIENT = "",
    parameter `STRING PLACE  = "",
    parameter DATA_SIZE      = 64
) (
    input wire                      clk,
    input wire                      reset,
    input wire                      fire,
    input wire                      rw,
    input wire [63:0]               addr,     // in units of DATA_SIZE
    input wire [DATA_SIZE-1:0]      byteen,
    input wire [MEM_ATTR_WIDTH-1:0] attr
);
    mem_bus_attr_t a;
    assign a = mem_bus_attr_t'(attr);
    `UNUSED_VAR (a)

    int unit_id;
    initial unit_id = dpi_traffic_open(LEVEL, CLIENT, PLACE);

    always @(posedge clk) begin
        if (~reset && fire && unit_id >= 0) begin
            dpi_traffic_line(unit_id,
                             (a.is_flush || a.is_fence || a.is_inval) ? 3 : a.amo.amo_valid ? 2 : rw ? 1 : 0,
                             addr << `CLOG2(DATA_SIZE), 128'(byteen), DATA_SIZE);
        end
    end
endmodule
`TRACING_ON
`endif
