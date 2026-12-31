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

// Place and inverse with the parameters of this build, for the three bus widths they are used at.
module VX_hash_config_top (
    input  wire [63:0]      addr,
    input  wire [63:0]      place_in,
    output wire [2:0][63:0] place,
    output wire [2:0][63:0] unplace
);
    for (genvar i = 0; i < 3; ++i) begin : g_size
        localparam SIZE = 32 << i;
        localparam LSB  = `CLOG2(SIZE);
        localparam W    = `VX_CFG_MEM_ADDR_WIDTH - LSB;
        wire [W-1:0] p, u;
        VX_hash_place   #(.DATA_SIZE (SIZE)) hash_place   (.addr_in (addr[LSB +: W]), .addr_out (p));
        VX_hash_unplace #(.DATA_SIZE (SIZE)) hash_unplace (.addr_in (place_in[LSB +: W]), .addr_out (u));
        assign place[i]   = 64'(p) << LSB;
        assign unplace[i] = 64'(u) << LSB;
    end
    `UNUSED_VAR (addr)
    `UNUSED_VAR (place_in)

endmodule
