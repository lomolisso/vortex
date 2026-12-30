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

// Free places of a table, one taken per cycle, any number given back. The next
// place is found without waiting for `take`, which comes late in its cycle: it
// is the first free one other than the place now offered.
`TRACING_OFF
module VX_l2_free #(
    parameter SIZE  = 32,
    parameter ADDRW = `LOG2UP(SIZE)
) (
    input  wire             clk,
    input  wire             reset,
    input  wire             take,
    input  wire [SIZE-1:0]  give,
    output wire             valid,
    output wire [ADDRW-1:0] index
);
    reg [SIZE-1:0]  free_r;
    reg             valid_r;
    reg [ADDRW-1:0] index_r;

    wire             other_valid;
    wire [ADDRW-1:0] other;

    wire [SIZE-1:0] offered = SIZE'(valid_r) << index_r;

    VX_priority_encoder #(
        .N (SIZE)
    ) pick (
        .data_in   (free_r & ~offered),
        .index_out (other),
        .valid_out (other_valid),
        `UNUSED_PIN (onehot_out)
    );

    always @(posedge clk) begin
        if (reset) begin
            free_r  <= '1;
            valid_r <= 1'b0;
        end else begin
            free_r <= (free_r | give) & ~(take ? offered : '0);
            if (take || ~valid_r) begin
                valid_r <= other_valid;
                index_r <= other;
            end
        end
        `ASSERT(reset || ~take || valid_r, ("no place is free"));
    end

    assign valid = valid_r;
    assign index = index_r;

endmodule
`TRACING_ON
