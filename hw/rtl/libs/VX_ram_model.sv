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

// SRAM behind VX_ram in simulation and on an FPGA. On an ASIC its place is taken by
// VX_ram_array, which hw/syn/sram/ram_table.py writes from the macro table.
// A read that meets a write to the same word has no defined result here either:
// VX_ram does not let this model's answer out.

`TRACING_OFF
module VX_ram_model #(
    parameter DATAW    = 1,
    parameter SIZE     = 1,
    parameter MASKW    = 1,
    parameter ONE_PORT = 0,
    parameter ADDRW    = `LOG2UP(SIZE)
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

    `USE_BLOCK_BRAM reg [DATAW-1:0] ram [0:SIZE-1];
    reg [DATAW-1:0] rdata_r;

    wire [ADDRW-1:0] waddr_w = (ONE_PORT != 0) ? raddr : waddr;

    always @(posedge clk) begin
        if (write) begin
            for (integer i = 0; i < MASKW; ++i) begin
                if (wmask[i]) begin
                    ram[waddr_w][i * LANEW +: LANEW] <= wdata[i * LANEW +: LANEW];
                end
            end
        end
        if (read && ~((ONE_PORT != 0) && write)) begin
            rdata_r <= ram[raddr];
        end
    end

    if (ONE_PORT != 0) begin : g_one_port
        `UNUSED_VAR (waddr)
    end

    assign rdata = rdata_r;

endmodule
`TRACING_ON
