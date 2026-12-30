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

// Stand-in for the array that ram_table.py writes from the macro table, for the flows
// that estimate SRAM area from its shape.
(* blackbox, keep_hierarchy = "yes" *)
module VX_ram_array #(
    parameter DATAW    = 1,
    parameter SIZE     = 1,
    parameter MASKW    = 1,
    parameter ONE_PORT = 0,
    parameter ADDRW    = (SIZE > 1) ? $clog2(SIZE) : 1
) (
    input  wire             clk,
    input  wire             read,
    input  wire             write,
    input  wire [MASKW-1:0] wmask,
    input  wire [ADDRW-1:0] raddr,
    input  wire [ADDRW-1:0] waddr,
    input  wire [DATAW-1:0] wdata,
    output wire [DATAW-1:0] rdata
);
    localparam LANEW = DATAW / MASKW;

    reg [DATAW-1:0] mem [0:SIZE-1];
    reg [DATAW-1:0] rdata_r;

    always @(posedge clk) begin
        if (write) begin
            for (integer i = 0; i < MASKW; ++i) begin
                if (wmask[i]) begin
                    mem[ONE_PORT ? raddr : waddr][i * LANEW +: LANEW] <= wdata[i * LANEW +: LANEW];
                end
            end
        end
        if (read) begin
            rdata_r <= mem[raddr];
        end
    end

    assign rdata = rdata_r;

endmodule
