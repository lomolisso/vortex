`include "VX_platform.vh"

module VX_stream_arb_fair_top #(
    parameter NUM_CFGS = 34
) (
    input  wire        clk,
    input  wire        reset,
    input  wire        drain,
    output wire [NUM_CFGS-1:0]       idle,
    output wire [NUM_CFGS-1:0][31:0] delivered,
    output wire [NUM_CFGS-1:0][31:0] errors,
    output wire [NUM_CFGS-1:0][31:0] longest,
    output wire [NUM_CFGS-1:0][31:0] unstable
);
    // Known limit, printed and not checked: an input select with several outputs has one
    // arbiter for all of them, which moves on when any output accepts. With outputs that
    // are ready in turn, an input waits as long as that pattern lasts (4 x 2: 1121 cycles).
    // inputs, outputs, MAX_FANOUT, arbiter (0 R, 1 M, 2 C, 3 P), STICKY, OUT_BUF
    localparam int CFG_NI [NUM_CFGS] = '{ 13,  17,  25,  65,  15,  12,   2,   3, 100, 105,  33,  49,  65,  29,   5,   4,   7,  53,  17,  34,  17,  21,  13,   5,  25,   1,   1,   4,   4,   3,   2,   1,   2,   1};
    localparam int CFG_NO [NUM_CFGS] = '{  1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   4,   4,   4,   2,   2,   2,   3,   3,   1,   2,   1,   1,   1,   1,   2,  13,  65,  49,  65,  53,   5,   3,  29,   1};
    localparam int CFG_MF [NUM_CFGS] = '{  8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   4,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   8,   4,   8,   8,   8,   8};
    localparam int CFG_AR [NUM_CFGS] = '{  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   1,   2,   3,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   0};
    localparam int CFG_ST [NUM_CFGS] = '{  0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   1,   1,   0,   0,   0,   0,   0,   0,   0,   0,   0};
    localparam int CFG_OB [NUM_CFGS] = '{  0,   2,   3,   0,   3,   1,   0,   2,   3,   3,   3,   3,   3,   2,   3,   3,   2,   3,   3,   3,   3,   3,   3,   0,   3,   3,   2,   3,   3,   3,   3,   0,   2,   3};
    for (genvar c = 0; c < NUM_CFGS; ++c) begin : g_cfgs
        VX_stream_arb_fair_tb #(
            .NUM_INPUTS  (CFG_NI[c]),
            .NUM_OUTPUTS (CFG_NO[c]),
            .MAX_FANOUT  (CFG_MF[c]),
            .ARBITER     (CFG_AR[c] == 0 ? "R" : (CFG_AR[c] == 1 ? "M" : (CFG_AR[c] == 2 ? "C" : "P"))),
            .STICKY      (CFG_ST[c]),
            .OUT_BUF     (CFG_OB[c]),
            .FAIR        (CFG_AR[c] != 3 && CFG_ST[c] == 0 && (CFG_NO[c] == 1 || CFG_NO[c] >= CFG_NI[c])),
            .SEED        (c + 1)
        ) tb (
            .clk (clk), .reset (reset), .drain (drain),
            .idle (idle[c]), .delivered (delivered[c]), .errors (errors[c]),
            .longest (longest[c]), .unstable (unstable[c])
        );
    end
endmodule
