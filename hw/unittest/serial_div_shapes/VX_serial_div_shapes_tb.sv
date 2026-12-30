`include "VX_platform.vh"

// One VX_serial_div shape against the RISC-V rules for DIV, DIVU, REM and
// REMU, computed here on wider signed numbers. Every lane has its own
// operands; a new strobe follows the end of the last one at once or after a
// pause. Up to 8 bits all operand pairs are run, above that random and corner
// operands.
/* verilator lint_off UNUSEDSIGNAL */
module VX_serial_div_shapes_tb #(
    parameter WIDTH = 32,
    parameter LANES = 1,
    parameter SEED  = 1
) (
    input  wire        clk,
    input  wire        reset,
    output wire [31:0] checked,
    output wire [31:0] errors,
    output wire [31:0] steps
);
    localparam XW = WIDTH + 2;

    function automatic logic [31:0] hash32(input logic [31:0] x);
        logic [31:0] h;
        h = x ^ (x >> 16);
        h = h * 32'h7feb352d;
        h = h ^ (h >> 15);
        h = h * 32'h846ca68b;
        return h ^ (h >> 16);
    endfunction

    function automatic logic [WIDTH-1:0] operand(input logic [31:0] k);
        logic [95:0] r;
        r = {hash32(k), hash32(k ^ 32'h5a5a1234), hash32(k + 32'h01000193)};
        case (r[90:88])
        3'd0: return '0;
        3'd1: return WIDTH'(1);
        3'd2: return '1;
        3'd3: return {1'b1, {(WIDTH-1){1'b0}}};
        3'd4: return {1'b0, {(WIDTH-1){1'b1}}};
        3'd5: return WIDTH'(r[63:0]) >> (r[87:80] % 8'(WIDTH));
        default: return WIDTH'(r[63:0]);
        endcase
    endfunction

    reg [31:0] op;          // operation number
    reg [31:0] checked_r, errors_r, steps_r, count;
    reg strobe, waiting;
    reg is_signed;
    reg [LANES-1:0][WIDTH-1:0] n, d;
    wire [LANES-1:0][WIDTH-1:0] q, r;
    wire busy;

    VX_serial_div #(
        .WIDTHN (WIDTH), .WIDTHD (WIDTH), .WIDTHQ (WIDTH), .WIDTHR (WIDTH), .LANES (LANES)
    ) dut (
        .clk (clk), .reset (reset), .strobe (strobe), .busy (busy), .is_signed (is_signed),
        .numer (strobe ? n : ~n), .denom (strobe ? d : ~d),     // operands count at the strobe only
        .quotient (q), .remainder (r)
    );

    logic [LANES-1:0] bad;
    for (genvar i = 0; i < LANES; ++i) begin : g_check
        wire signed [XW-1:0] a = is_signed ? XW'($signed(n[i])) : XW'({2'b0, n[i]});
        wire signed [XW-1:0] b = is_signed ? XW'($signed(d[i])) : XW'({2'b0, d[i]});
        logic signed [XW-1:0] eq, er;
        always_comb begin
            if (d[i] == '0) begin
                eq = '1; er = a;
            end else begin
                eq = a / b; er = a % b;     // the signed overflow wraps to the minimum, remainder 0
            end
        end
        assign bad[i] = (q[i] != eq[WIDTH-1:0]) || (r[i] != er[WIDTH-1:0]);
    end

    always @(posedge clk) begin
        strobe <= 0;
        if (reset) begin
            op <= '0; checked_r <= '0; errors_r <= '0; steps_r <= '0; count <= '0;
            strobe <= 0; waiting <= 0; is_signed <= 0; n <= '0; d <= '0;
        end else if (~waiting) begin
            if (hash32(op + count * 32'd31) % 4 != 0) begin
                strobe    <= 1;
                waiting   <= 1;
                count     <= '0;
                op        <= op + 1;
                is_signed <= (WIDTH <= 8) ? op[2*WIDTH] : (hash32(op ^ 32'(SEED)) % 2 == 0);
                for (integer i = 0; i < LANES; ++i) begin
                    if (WIDTH <= 8) begin   // every pair, another one in every lane
                        n[i] <= WIDTH'(op) + WIDTH'(37 * i);
                        d[i] <= WIDTH'(op >> WIDTH) ^ WIDTH'(i);
                    end else begin
                        n[i] <= operand(op * 32'd64 + 32'(2 * i) + 32'(SEED) * 32'd977);
                        d[i] <= operand(op * 32'd64 + 32'(2 * i + 1) + 32'(SEED) * 32'd977);
                    end
                end
            end else begin
                count <= count + 1;
            end
        end else if (~strobe) begin
            if (busy) begin
                count <= count + 1;
            end else begin
                waiting   <= 0;
                count     <= '0;
                steps_r   <= count;
                checked_r <= checked_r + 1;
                if (bad != '0) begin
                    errors_r <= errors_r + 1;
                    if (errors_r < 8)
                        $display("%0d bits, %0d lanes: signed=%b n=%h d=%h q=%h r=%h bad lanes %b", WIDTH, LANES, is_signed, n, d, q, r, bad);
                end
            end
        end
    end

    assign checked = checked_r;
    assign errors  = errors_r;
    assign steps   = steps_r;
endmodule
/* verilator lint_on UNUSEDSIGNAL */
