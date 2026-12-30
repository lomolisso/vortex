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

// The first request at or after `first`, in a circle. Whoever asks keeps the
// pointer.
`TRACING_OFF
module VX_l2_pick #(
    parameter N  = 1,
    parameter NW = `LOG2UP(N)
) (
    input  wire [N-1:0]  requests,
    input  wire [NW-1:0] first,
    output wire          valid,
    output wire [N-1:0]  onehot,
    output wire [NW-1:0] index
);
    if (N == 1) begin : g_one
        `UNUSED_VAR (first)
        assign valid  = requests[0];
        assign onehot = requests;
        assign index  = '0;
    end else begin : g_many
        wire [N-1:0] from = {N{1'b1}} << first;
        wire [N-1:0] onehot_from, onehot_all;
        wire valid_from;

        VX_priority_encoder #(
            .N (N)
        ) pick_from (
            .data_in    (requests & from),
            .onehot_out (onehot_from),
            .valid_out  (valid_from),
            `UNUSED_PIN (index_out)
        );

        VX_priority_encoder #(
            .N (N)
        ) pick_all (
            .data_in    (requests),
            .onehot_out (onehot_all),
            .valid_out  (valid),
            `UNUSED_PIN (index_out)
        );

        assign onehot = valid_from ? onehot_from : onehot_all;

        VX_onehot_encoder #(
            .N (N)
        ) encoder (
            .data_in  (onehot),
            .data_out (index),
            `UNUSED_PIN (valid_out)
        );
    end

endmodule
`TRACING_ON
