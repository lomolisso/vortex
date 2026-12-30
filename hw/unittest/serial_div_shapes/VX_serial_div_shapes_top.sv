`include "VX_platform.vh"

// The divider at the widths and lane counts the cores use, and small ones.
module VX_serial_div_shapes_top (
    input  wire              clk,
    input  wire              reset,
    output wire [6:0][31:0]  checked,
    output wire [6:0][31:0]  errors,
    output wire [6:0][31:0]  steps
);
    localparam integer CFG_WIDTH [7] = '{8, 8, 32, 32, 64, 64, 33};
    localparam integer CFG_LANES [7] = '{1, 3,  1,  4,  1,  8,  2};

    for (genvar c = 0; c < 7; ++c) begin : g_cfgs
        VX_serial_div_shapes_tb #(
            .WIDTH (CFG_WIDTH[c]),
            .LANES (CFG_LANES[c]),
            .SEED  (c + 1)
        ) tb (
            .clk     (clk),
            .reset   (reset),
            .checked (checked[c]),
            .errors  (errors[c]),
            .steps   (steps[c])
        );
    end
endmodule
