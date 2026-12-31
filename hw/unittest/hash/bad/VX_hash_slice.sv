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

// Wrong on purpose: it stands in for hw/rtl/hash/VX_hash_slice.sv in the bench's run-bad target.
// The low bits are ANDed instead of XORed with the upper ones, so two lines of a row that differ
// only in a slice bit share one place, which the bench must report.
module VX_hash_slice #(
    parameter KIND        = 0,
    parameter HOME_KIND   = 0,
    parameter PARTITIONS  = 1,
    parameter MPS         = 1,
    parameter SLICES      = 1,
    parameter GRANULE     = 0,
    parameter SEED        = 0,
    parameter LINE_WIDTH  = 1,
    parameter SLICE_WIDTH = `UP(`CLOG2(MPS) + `CLOG2(SLICES))
) (
    input  wire [LINE_WIDTH-1:0]  line,
    output wire [SLICE_WIDTH-1:0] slice
);
    `UNUSED_PARAM (KIND)
    `UNUSED_PARAM (HOME_KIND)
    `UNUSED_PARAM (PARTITIONS)
    `UNUSED_PARAM (GRANULE)
    `UNUSED_PARAM (SEED)
    `UNUSED_VAR (line)
    if (MPS * SLICES == 1) begin : g_one
        assign slice = '0;
    end else begin : g_and
        assign slice = line[SLICE_WIDTH-1:0] & line[SLICE_WIDTH +: SLICE_WIDTH];
    end
endmodule
