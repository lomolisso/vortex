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

// The SM's ingress link, cycle for cycle sm_port_ref::SmIngressRef: UNITS
// sectors arrive per cycle and pay for the reply at the head, which leaves
// once paid and accepted. What a cycle has left over prepays the next reply;
// an idle link keeps nothing.
module VX_sm_ingress #(
    parameter SECT_W = 1,
    parameter UNITS  = 4
) (
    input wire              clk,
    input wire              reset,

    input wire              valid,
    input wire [SECT_W-1:0] sectors,    // 0: the reply carries no data
    output wire             pass,
    input wire              ready
);
    localparam BANK_W = SECT_W + `CLOG2(UNITS) + 1;

    reg [BANK_W-1:0] bank_r, bank_n;
    wire [BANK_W-1:0] limit = BANK_W'(sectors) + BANK_W'(UNITS - 1);

    always @(*) begin
        bank_n = valid ? bank_r : '0;
        if (valid && (sectors != '0)) begin
            bank_n = (bank_n + BANK_W'(UNITS) > limit) ? limit : (bank_n + BANK_W'(UNITS));
        end
    end

    assign pass = valid && (bank_n >= BANK_W'(sectors)) && ready;

    always @(posedge clk) begin
        if (reset) begin
            bank_r <= '0;
        end else begin
            bank_r <= bank_n - (pass ? BANK_W'(sectors) : '0);
        end
    end

endmodule
