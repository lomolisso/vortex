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

// Flip-flop storage behind VX_ram: small memories, and large ones that state it.
// A module of its own, so that a netlist shows how many bits it holds.

`TRACING_OFF
module VX_ram_flops #(
    parameter DATAW = 1,
    parameter SIZE  = 1,
    parameter MASKW = 1,
    parameter ADDRW = `LOG2UP(SIZE)
) (
    input  wire             clk,
    input  wire             write,
    input  wire [MASKW-1:0] wmask,
    input  wire [ADDRW-1:0] waddr,
    input  wire [DATAW-1:0] wdata,
    input  wire [ADDRW-1:0] raddr,
    output wire [DATAW-1:0] rdata
);
    localparam LANEW = DATAW / MASKW;

    reg [DATAW-1:0] ram [0:SIZE-1];

    always @(posedge clk) begin
        if (write) begin
            for (integer i = 0; i < MASKW; ++i) begin
                if (wmask[i]) begin
                    ram[waddr][i * LANEW +: LANEW] <= wdata[i * LANEW +: LANEW];
                end
            end
        end
    end

    assign rdata = ram[raddr];

endmodule
`TRACING_ON
