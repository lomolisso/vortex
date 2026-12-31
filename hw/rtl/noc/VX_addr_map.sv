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
// function of the address will do as long as every SM uses the same one
// (docs/address_hashing.md). The packet keeps the plain address.
module VX_addr_map import VX_noc_pkg::*; (
    input  wire [NOC_ADDR_WIDTH-1:0] line,
    output noc_home_t                home
);
    wire [`UP(`CLOG2(NOC_PART_SLICES))-1:0] slice;

    VX_hash_home #(
        .LINE_WIDTH (NOC_ADDR_WIDTH)
    ) hash_home (
        .line (line),
        .home (home.part)
    );

    VX_hash_slice #(
        .LINE_WIDTH (NOC_ADDR_WIDTH)
    ) hash_slice (
        .line  (line),
        .slice (slice)
    );

    assign home.slice = NOC_INDEX_WIDTH'(slice);

endmodule
