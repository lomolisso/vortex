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

// Counts the accesses of one port by their bytes, as VX_traffic_line does for lines.

`ifdef TRAFFIC_STATS
`include "dpi_traffic.vh"
`TRACING_OFF
module VX_traffic_bytes #(
    parameter `STRING LEVEL  = "",
    parameter `STRING CLIENT = "",
    parameter `STRING PLACE  = ""
) (
    input wire       clk,
    input wire       reset,
    input wire       fire,
    input wire [1:0] cls,     // 0 read, 1 write, 2 atomic, 3 other
    input int        bytes
);
    int unit_id;
    initial unit_id = dpi_traffic_open(LEVEL, CLIENT, PLACE);

    always @(posedge clk) begin
        if (~reset && fire && unit_id >= 0) begin
            dpi_traffic_bytes(unit_id, 32'(cls), (cls == 2'd3) ? 0 : bytes);
        end
    end
endmodule
`TRACING_ON
`endif
