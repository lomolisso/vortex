// Copyright © 2019-2023
// Licensed under the Apache License, Version 2.0.

`include "VX_platform.vh"

// VX_stream_arb shapes for the lockstep check against SimX's arbiters. The
// shapes and policies are listed again, in the same order, in main.cpp. Without
// output buffers a transfer shows in the cycle it is granted.
module VX_stream_arb_model_top #(
    parameter NUM_CFGS = 14
) (
    input  wire        clk,
    input  wire        reset,
    input  wire [15:0] valid_in  [NUM_CFGS],
    input  wire [15:0] ready_out [NUM_CFGS],
    output wire [15:0] ready_in  [NUM_CFGS],
    output wire [15:0] valid_out [NUM_CFGS]
);
    localparam int CFG_NI [NUM_CFGS] = '{2, 3, 4, 7, 12, 4, 8, 5, 6, 16,   4, 8,   8, 16};
    localparam int CFG_NO [NUM_CFGS] = '{1, 1, 1, 1,  1, 2, 2, 2, 3,  4,   1, 2,   1,  1};

    for (genvar c = 0; c < NUM_CFGS; ++c) begin : g_cfgs
        localparam NI = CFG_NI[c];
        localparam NO = CFG_NO[c];
        wire [NI-1:0] ready_in_w;
        wire [NO-1:0] valid_out_w;
        if (c < 10) begin : g_rr
            VX_stream_arb #(.NUM_INPUTS (NI), .NUM_OUTPUTS (NO), .DATAW (1), .ARBITER ("R")) dut (
                .clk (clk), .reset (reset), .valid_in (valid_in[c][NI-1:0]), .data_in ('0), .ready_in (ready_in_w),
                .valid_out (valid_out_w), .ready_out (ready_out[c][NO-1:0]), `UNUSED_PIN (data_out), `UNUSED_PIN (sel_out)
            );
        end else if (c < 12) begin : g_prio
            VX_stream_arb #(.NUM_INPUTS (NI), .NUM_OUTPUTS (NO), .DATAW (1), .ARBITER ("P")) dut (
                .clk (clk), .reset (reset), .valid_in (valid_in[c][NI-1:0]), .data_in ('0), .ready_in (ready_in_w),
                .valid_out (valid_out_w), .ready_out (ready_out[c][NO-1:0]), `UNUSED_PIN (data_out), `UNUSED_PIN (sel_out)
            );
        end else if (c == 12) begin : g_issue_rr
            VX_stream_arb #(.NUM_INPUTS (NI), .NUM_OUTPUTS (NO), .DATAW (1), .ARBITER ("R"), .STICKY (1), .MAX_FANOUT (0)) dut (
                .clk (clk), .reset (reset), .valid_in (valid_in[c][NI-1:0]), .data_in ('0), .ready_in (ready_in_w),
                .valid_out (valid_out_w), .ready_out (ready_out[c][NO-1:0]), `UNUSED_PIN (data_out), `UNUSED_PIN (sel_out)
            );
        end else begin : g_issue_matrix
            VX_stream_arb #(.NUM_INPUTS (NI), .NUM_OUTPUTS (NO), .DATAW (1), .ARBITER ("M"), .STICKY (1), .MAX_FANOUT (0)) dut (
                .clk (clk), .reset (reset), .valid_in (valid_in[c][NI-1:0]), .data_in ('0), .ready_in (ready_in_w),
                .valid_out (valid_out_w), .ready_out (ready_out[c][NO-1:0]), `UNUSED_PIN (data_out), `UNUSED_PIN (sel_out)
            );
        end
        assign ready_in[c]  = 16'(ready_in_w);
        assign valid_out[c] = 16'(valid_out_w);
        `UNUSED_VAR (valid_in[c])
        `UNUSED_VAR (ready_out[c])
    end
endmodule
