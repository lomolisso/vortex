`include "VX_platform.vh"

// Top of queue_walk.cpp: one deep queue with its control state brought out.
// WHOLE=0 is VX_fifo_ram alone, which also takes depths too small to be an SRAM.

module queue_walk #(
    parameter DATAW    = 32,
    parameter DEPTH    = 8,
    parameter LATENCY  = 1,
    parameter INTERVAL = 1,
    parameter ROW      = 2 * INTERVAL,
    parameter WHOLE    = 0
) (
    input  wire         clk,
    input  wire         reset,
    input  wire         push,
    input  wire         pop,
    input  wire [31:0]  data_in,
    output wire [31:0]  data_out,
    output wire         data_ok,  // the bits above 32 repeat the lower ones
    output wire [15:0]  size,
    output wire [3:0]   flags,    // alm_full, alm_empty, full, empty
    output wire [127:0] state,
    output wire [31:0]  depth,
    output wire         whole
);
    wire [DATAW-1:0] in, out;
    for (genvar i = 0; i < DATAW; ++i) begin : g_in
        assign in[i] = data_in[i % 32] ^ 1'((i / 32) % 2);
    end
    wire [DATAW-1:0] again;
    for (genvar i = 0; i < DATAW; ++i) begin : g_again
        assign again[i] = data_out[i % 32] ^ 1'((i / 32) % 2);
    end
    assign data_out = 32'(out);
    assign data_ok  = (out == again);
    assign depth    = DEPTH;
    assign whole    = (WHOLE != 0);

    if (WHOLE != 0) begin : g_queue
        wire [`CLOG2(DEPTH+1)-1:0] size_w;
        VX_fifo_queue #(
            .DATAW (DATAW), .DEPTH (DEPTH), .ALM_FULL (DEPTH - 3), .ALM_EMPTY (2), .RAM_LATENCY (LATENCY), .RAM_INTERVAL (INTERVAL)
        ) dut (
            .clk (clk), .reset (reset), .push (push), .pop (pop), .data_in (in), .data_out (out),
            .empty (flags[0]), .full (flags[1]), .alm_empty (flags[2]), .alm_full (flags[3]), .size (size_w)
        );
        assign size  = 16'(size_w);
        // a queue that is not in an SRAM has no such instance and does not build
        assign state = 128'(dut.g_sram.fifo_ram.rows_r);
    end else begin : g_ram
        VX_fifo_ram #(
            .DATAW (DATAW), .DEPTH (DEPTH), .LATENCY (LATENCY), .INTERVAL (INTERVAL), .ROW (ROW)
        ) dut (
            .clk (clk), .reset (reset), .push (push), .pop (pop), .data_in (in), .data_out (out)
        );
        assign size  = '0;
        assign flags = '0;
        // positions count only for reads on their way
        wire [LATENCY-1:0][7:0] pos;
        for (genvar i = 0; i < LATENCY; ++i) begin : g_pos
            assign pos[i] = dut.flight_r[i] ? 8'(dut.flight_pos_r[i]) : '0;
        end
        assign state = 128'({dut.ready, dut.flight_r, pos, 8'(dut.tail_cnt_r), 8'(dut.head_cnt_r),
                             16'(dut.rows_r), 16'(dut.rd_row_r), 16'(dut.wr_row_r)});
    end

endmodule
