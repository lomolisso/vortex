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

// Packets of several links into one stream: in turns, and a packet stays
// until its last flit is taken.
module VX_part_merge #(
    parameter DATAW  = 1,
    parameter INPUTS = 1
) (
    input  wire                         clk,
    input  wire                         reset,

    input  wire [INPUTS-1:0]            in_valid,
    input  wire [INPUTS-1:0]            in_tail,
    input  wire [INPUTS-1:0][DATAW-1:0] in_data,
    output wire [INPUTS-1:0]            in_ready,

    output wire                         out_valid,
    output wire                         out_tail,
    output wire [DATAW-1:0]             out_data,
    input  wire                         out_ready
);
    if (INPUTS > 1) begin : g_merge
        localparam IDX_W = `CLOG2(INPUTS);

        reg             locked_r;
        reg [IDX_W-1:0] index_r;
        wire [IDX_W-1:0] next;
        wire             any;

        VX_rr_arbiter #(
            .NUM_REQS (INPUTS)
        ) arbiter (
            .clk          (clk),
            .reset        (reset),
            .requests     (in_valid),
            .grant_index  (next),
            `UNUSED_PIN   (grant_onehot),
            .grant_valid  (any),
            .grant_ready  (~locked_r)
        );

        wire [IDX_W-1:0] index = locked_r ? index_r : next;

        assign out_valid = locked_r ? in_valid[index_r] : any;
        assign out_tail  = in_tail[index];
        assign out_data  = in_data[index];

        for (genvar i = 0; i < INPUTS; ++i) begin : g_ready
            assign in_ready[i] = out_valid && out_ready && (index == IDX_W'(i));
        end

        // A packet offered is a packet chosen, so the output keeps its value.
        always @(posedge clk) begin
            if (reset) begin
                locked_r <= 1'b0;
            end else if (out_valid) begin
                locked_r <= ~(out_ready && out_tail);
            end
            index_r <= index;
        end
    end else begin : g_one
        `UNUSED_VAR ({clk, reset})
        assign out_valid = in_valid[0];
        assign out_tail  = in_tail[0];
        assign out_data  = in_data[0];
        assign in_ready[0] = out_ready;
    end

endmodule
