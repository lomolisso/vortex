// VX_clockgate_asic as the NanGate 15 nm integrated clock gate.
module VX_clockgate_asic (
    input  wire clk_in,
    input  wire en,
    output wire clk_out
);
    CLKGATETST_X1 icg (
        .CLK (clk_in),
        .E   (en),
        .TE  (1'b0),
        .Q   (clk_out)
    );
endmodule
