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
`include "VX_define.vh"

`ifndef SW_INPUTS
`define SW_INPUTS 4
`endif
`ifndef SW_OUTPUTS
`define SW_OUTPUTS 4
`endif
`ifndef SW_BLOCKS
`define SW_BLOCKS 1
`endif
`ifndef SW_COPIES
`define SW_COPIES 1
`endif
`ifndef SW_DEPTH
`define SW_DEPTH 16
`endif
`ifndef SW_SRAM
`define SW_SRAM 0
`endif
`ifndef SW_MAX_LEN
`define SW_MAX_LEN 5
`endif
`ifndef SW_CREDITS
`define SW_CREDITS 4
`endif

// VX_noc_switch alone. The low bits of a flit are its output; with SW_COPIES the bench
// names the outputs of each beside it.
module VX_noc_switch_top (
    input  wire         clk,
    input  wire         reset,
    output wire [31:0]  inputs,
    output wire [31:0]  outputs,
    output wire [31:0]  blocks,
    output wire [31:0]  copies,
    output wire [31:0]  depth,
    output wire [31:0]  sram,
    output wire [31:0]  max_len,
    output wire [31:0]  credits,

    input  wire [31:0]  in_valid,
    input  wire [31:0]  in_tail,
    input  wire [31:0][31:0] in_data,
    input  wire [31:0][31:0] in_outs,
    output wire [31:0]  in_credit,

    output wire [31:0]  out_valid,
    output wire [31:0]  out_head,
    output wire [31:0]  out_tail,
    output wire [31:0][31:0] out_data,
    input  wire [31:0]  out_credit,
    output wire         empty
);
    localparam NI   = `SW_INPUTS;
    localparam NO   = `SW_OUTPUTS;
    localparam OUTW = (`SW_COPIES > 1) ? NO : `LOG2UP(NO);

    assign inputs  = NI;
    assign outputs = NO;
    assign blocks  = `SW_BLOCKS;
    assign copies  = `SW_COPIES;
    assign depth   = `SW_DEPTH;
    assign sram    = `SW_SRAM;
    assign max_len = `SW_MAX_LEN;
    assign credits = `SW_CREDITS;

    wire [NI-1:0][31:0]     arr_data;
    wire [NI-1:0][OUTW-1:0] arr_out;
    for (genvar i = 0; i < NI; ++i) begin : g_arrive
        if (`SW_COPIES > 1) begin : g_several
            assign arr_out[i] = OUTW'(in_outs[i]);
        end else begin : g_one
            assign arr_out[i] = OUTW'(arr_data[i]);
        end
        `UNUSED_VAR (arr_data[i])
    end

    wire [NI-1:0]       credit;
    wire [NO-1:0]       valid, head, tail;
    wire [NO-1:0][31:0] data;
    assign in_credit = 32'(credit);
    assign out_valid = 32'(valid);
    assign out_head  = 32'(head);
    assign out_tail  = 32'(tail);
    assign out_data  = (32 * 32)'(data);
    `UNUSED_VAR ({in_valid, in_tail, in_data, in_outs, out_credit})

    VX_noc_switch #(
        .INSTANCE_ID ("switch"),
        .DATAW       (32),
        .NUM_IN      (NI),
        .NUM_OUT     (NO),
        .BLOCKS      (`SW_BLOCKS),
        .COPIES      (`SW_COPIES),
        .DEPTH       (`SW_DEPTH),
        .SRAM        (`SW_SRAM),
        .MAX_LEN     (`SW_MAX_LEN),
        .OUT_CREDITS (`SW_CREDITS)
    ) dut (
        .clk        (clk),
        .reset      (reset),
        .in_valid   (in_valid[NI-1:0]),
        .in_tail    (in_tail[NI-1:0]),
        .in_data    (in_data[NI-1:0]),
        .in_credit  (credit),
        `UNUSED_PIN (in_credit_out),
        `UNUSED_PIN (arr_valid),
        .arr_data   (arr_data),
        .arr_out    (arr_out),
        .arr_sub    ('0),
        .arr_need   ('0),
        .sub_sharer ('0),
        .out_valid  (valid),
        .out_head   (head),
        .out_tail   (tail),
        .out_data   (data),
        .out_credit (out_credit[NO-1:0]),
        .out_credit_from ('0),
        .place_back  ('0),
        .place_group ('0),
        .place_push  ('0),
        `UNUSED_PIN (left_valid),
        `UNUSED_PIN (left_data),
        .empty      (empty)
    );

endmodule
