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

// Address map: the home of a line, computed once, at the SM's edge. Any
// function of the address will do as long as every SM uses the same one; this
// one selects bits and needs power-of-two slice counts.
module VX_addr_map import VX_noc_pkg::*; (
    input  wire [NOC_ADDR_WIDTH-1:0] line,
    output noc_home_t                home
);
    localparam SLICE_BITS = `CLOG2(NOC_PART_SLICES);
    localparam PART_BITS  = `CLOG2(NOC_PARTITIONS);

    if (!`IS_POW2(NOC_PART_SLICES)) begin : g_refuse
        $error("%0d slices per partition need an address map that divides", NOC_PART_SLICES);
    end

    assign home.slice = NOC_INDEX_WIDTH'(line & NOC_ADDR_WIDTH'(NOC_PART_SLICES - 1));
    assign home.part  = NOC_PART_WIDTH'((line >> SLICE_BITS) & NOC_ADDR_WIDTH'((1 << PART_BITS) - 1));

endmodule
