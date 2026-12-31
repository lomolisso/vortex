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

// The wires of all links between partitions, each from one slice's end to the
// other. Which ends belong together is VX_part_pkg's to say.
module VX_part_fabric import VX_noc_pkg::*, VX_part_pkg::*; #(
    parameter SLICES = NOC_PART_SLICES
) (
    input  wire clk,
    input  wire reset,
    input  part_wires_t [NOC_PARTITIONS-1:0][SLICES-1:0][PART_LINKS-1:0] from,
    output part_wires_t [NOC_PARTITIONS-1:0][SLICES-1:0][PART_LINKS-1:0] to
);
    if (NOC_PARTITIONS > 1) begin : g_links
        for (genvar p = 0; p < NOC_PARTITIONS; ++p) begin : g_parts
            for (genvar k = 0; k < PART_LINKS; ++k) begin : g_links
                for (genvar s = 0; s < SLICES; ++s) begin : g_slices
                    VX_part_wires wires (
                        .clk   (clk),
                        .reset (reset),
                        .from  (from[part_far(p, k)][s][part_far_link(p, k)]),
                        .to    (to[p][s][k])
                    );
                end
            end
        end
    end else begin : g_none
        assign to = '0;
        `UNUSED_VAR ({clk, reset})
        `UNUSED_VAR (from)
    end

endmodule
