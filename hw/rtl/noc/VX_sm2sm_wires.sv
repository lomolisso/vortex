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

// The wire stages of N links between the SMs, flits one way and credits back.
module VX_sm2sm_wires import VX_sm2sm_pkg::*; #(
    parameter N      = 1,
    parameter STAGES = 0
) (
    input  wire                   clk,
    input  wire                   reset,

    input  sm2sm_flit_t [N-1:0]   in_flit,
    output sm2sm_credit_t [N-1:0] in_credit,

    output sm2sm_flit_t [N-1:0]   out_flit,
    input  sm2sm_credit_t [N-1:0] out_credit
);
    for (genvar i = 0; i < N; ++i) begin : g_link
        VX_link_wires #(
            .DATAW   ($bits(sm2sm_flit_t) - 1),
            .CLASSES (SM2SM_CLASSES),
            .STAGES  (STAGES)
        ) wires (
            .clk        (clk),
            .reset      (reset),
            .in_valid   (in_flit[i].valid),
            .in_data    (in_flit[i][$bits(sm2sm_flit_t)-2:0]),
            .out_valid  (out_flit[i].valid),
            .out_data   (out_flit[i][$bits(sm2sm_flit_t)-2:0]),
            .in_credit  (out_credit[i]),
            .out_credit (in_credit[i])
        );
    end

endmodule
