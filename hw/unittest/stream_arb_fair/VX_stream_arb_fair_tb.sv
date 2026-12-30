`include "VX_platform.vh"

// Fairness and stability of one VX_stream_arb: inputs with random duty cycles
// (some always valid), outputs that stall. Checks: an input that waits is
// served within a bound that follows from the number of requesters, a stalled
// valid output keeps its data and select, nothing is lost, reordered or
// delivered twice.
/* verilator lint_off UNUSEDSIGNAL */
module VX_stream_arb_fair_tb #(
    parameter NUM_INPUTS  = 1,
    parameter NUM_OUTPUTS = 1,
    parameter MAX_FANOUT  = 8,
    parameter `STRING ARBITER = "R",
    parameter STICKY      = 0,
    parameter OUT_BUF     = 0,
    parameter FAIR        = 1,
    parameter SEED        = 1
) (
    input  wire        clk,
    input  wire        reset,
    input  wire        drain,
    output wire        idle,
    output wire [31:0] delivered,
    output wire [31:0] errors,
    output wire [31:0] longest,
    output wire [31:0] unstable
);
    localparam DATAW     = 32;
    localparam NUM_REQS  = (NUM_INPUTS > NUM_OUTPUTS) ? `CDIV(NUM_INPUTS, NUM_OUTPUTS) : `CDIV(NUM_OUTPUTS, NUM_INPUTS);
    localparam SEL_COUNT = `MIN(NUM_INPUTS, NUM_OUTPUTS);
    localparam SEL_W     = `UP(`CLOG2(NUM_REQS));
    // Round robin: every requester of an output is served once per round; a
    // tree rounds over MAX_FANOUT inputs times its slices, and up to two
    // packets per tree level are already buffered. Outputs are ready half of
    // the time in the slow phases, and a phase may stall one output 16 cycles.
    localparam ROUND     = (NUM_REQS <= MAX_FANOUT + MAX_FANOUT / 2) ? NUM_REQS : MAX_FANOUT * `CDIV(NUM_REQS, MAX_FANOUT);
    localparam LIMIT     = 8 * (ROUND + 8) + 64;

    function automatic logic [31:0] hash32(input logic [31:0] x);
        logic [31:0] h;
        h = x ^ (x >> 16);
        h = h * 32'h7feb352d;
        h = h ^ (h >> 15);
        h = h * 32'h846ca68b;
        return h ^ (h >> 16);
    endfunction

    reg [31:0] cycle;
    wire [2:0] phase = 3'(hash32(32'(cycle[31:10]) + 32'(SEED) * 32'd131));
    wire [31:0] victim = hash32(32'(cycle[31:10]) * 32'd77 + 32'(SEED)) % 32'(NUM_INPUTS);

    reg  [NUM_INPUTS-1:0]            valid_in;
    reg  [NUM_INPUTS-1:0][23:0]      seq_in;
    wire [NUM_INPUTS-1:0][DATAW-1:0] data_in;
    wire [NUM_INPUTS-1:0]            ready_in;
    wire [NUM_OUTPUTS-1:0]            valid_out;
    wire [NUM_OUTPUTS-1:0][DATAW-1:0] data_out;
    logic [NUM_OUTPUTS-1:0]           ready_out;
    wire [SEL_COUNT-1:0][SEL_W-1:0]   sel_out;

    for (genvar i = 0; i < NUM_INPUTS; ++i) begin : g_in
        assign data_in[i] = {8'(i), seq_in[i]};
    end

    always_comb begin
        for (integer o = 0; o < NUM_OUTPUTS; ++o) begin
            logic [31:0] h;
            h = hash32(cycle * 32'd977 + 32'd7919 * 32'(o + 1024) + 32'(SEED));
            case (phase[1:0])
            2'd0: ready_out[o] = 1'b1;
            2'd1: ready_out[o] = h[0];
            2'd2: ready_out[o] = cycle[0] ^ o[0];                    // in step with a two-requester round
            2'd3: ready_out[o] = h[0] | (cycle[8:4] != 5'(o));
            endcase
        end
    end

    VX_stream_arb #(
        .NUM_INPUTS  (NUM_INPUTS),
        .NUM_OUTPUTS (NUM_OUTPUTS),
        .DATAW       (DATAW),
        .ARBITER     (ARBITER),
        .STICKY      (STICKY),
        .MAX_FANOUT  (MAX_FANOUT),
        .OUT_BUF     (OUT_BUF)
    ) dut (
        .clk (clk), .reset (reset),
        .valid_in (valid_in), .data_in (data_in), .ready_in (ready_in),
        .valid_out (valid_out), .data_out (data_out), .ready_out (ready_out),
        .sel_out (sel_out)
    );

    reg [NUM_INPUTS-1:0][31:0]  waited;
    reg [NUM_OUTPUTS-1:0]            stall_r;
    reg [NUM_OUTPUTS-1:0][DATAW-1:0] data_r;
    reg [31:0] errors_r, longest_r, unstable_r;

    always @(posedge clk) begin
        if (reset) begin
            cycle <= '0; valid_in <= '0; seq_in <= '0; waited <= '0;
            stall_r <= '0; data_r <= '0; errors_r <= '0; longest_r <= '0; unstable_r <= '0;
        end else begin
            logic [31:0] e, u, l;
            e = errors_r; u = unstable_r; l = longest_r;
            cycle <= cycle + 1;
            for (integer i = 0; i < NUM_INPUTS; ++i) begin
                logic [31:0] h;
                logic next;
                h = hash32(cycle * 32'd977 + 32'd7919 * 32'(i) + 32'(SEED));
                case (phase[2:1])
                2'd0: next = 1'b1;                                   // everyone, always
                2'd1: next = (32'(i) == victim) || (h[2:0] != 0);    // a steady one among busy ones
                2'd2: next = (32'(i) != victim) || h[4];             // a shy one among steady ones
                2'd3: next = (h[2:0] == 0);                          // light load
                endcase
                if (valid_in[i] && ready_in[i]) begin
                    seq_in[i] <= seq_in[i] + 1;
                end
                if (~valid_in[i] || ready_in[i]) begin
                    valid_in[i] <= next && ~drain;
                end
                if (valid_in[i] && ~ready_in[i]) begin
                    waited[i] <= waited[i] + 1;
                    if (waited[i] + 1 > l) l = waited[i] + 1;
                    if (FAIR != 0 && waited[i] == LIMIT) begin
                        e = e + 1;
                        $display("cycle %0d: %m %0dx%0d fanout %0d arbiter %s: input %0d waits for %0d cycles", cycle, NUM_INPUTS, NUM_OUTPUTS, MAX_FANOUT, ARBITER, i, LIMIT);
                    end
                end else begin
                    waited[i] <= '0;
                end
            end
            for (integer o = 0; o < NUM_OUTPUTS; ++o) begin
                stall_r[o] <= valid_out[o] && ~ready_out[o];
                data_r[o]  <= data_out[o];
                if (stall_r[o] && (~valid_out[o] || data_out[o] != data_r[o])) begin
                    u = u + 1;
                    if (`TO_OUT_BUF_SIZE(OUT_BUF) != 0) begin
                        e = e + 1;
                        if (unstable_r == 0)
                            $display("cycle %0d: %m %0dx%0d: output %0d changed while stalled", cycle, NUM_INPUTS, NUM_OUTPUTS, o);
                    end
                end
            end
            errors_r <= e; unstable_r <= u; longest_r <= l;
        end
    end

    /* verilator lint_off BLKSEQ */
    /* verilator lint_off WIDTH */
    integer delivered_b, err_b;
    logic [31:0]  cnt_b  [NUM_INPUTS];
    logic [255:0] seen_b [NUM_INPUTS];
    // delivery: exact per-input order for an input select, a set for an output select
    always @(posedge clk) begin
        if (~reset) begin
            for (integer o = 0; o < NUM_OUTPUTS; ++o) begin
                if (valid_out[o] && ready_out[o]) begin
                    // blocking bookkeeping: several outputs may deliver one input's packets in a cycle
                    logic [7:0]  src;
                    logic [23:0] sq;
                    {src, sq} = data_out[o];
                    delivered_b = delivered_b + 1;
                    if (32'(src) >= NUM_INPUTS) err_b = err_b + 1;
                    else begin
                        cnt_b[src] = cnt_b[src] + 1;
                        if (sq >= seq_in[src] + 24'(valid_in[src])) err_b = err_b + 1;
                        if (NUM_INPUTS >= NUM_OUTPUTS) begin
                            if (sq != cnt_b[src][23:0] - 24'd1) err_b = err_b + 1;
                            if (32'(src) % NUM_OUTPUTS != o) err_b = err_b + 1;
                            if (NUM_REQS > 1 && 32'(sel_out[o % SEL_COUNT]) != 32'(src) / NUM_OUTPUTS) err_b = err_b + 1;
                        end else begin
                            if (32'(src) != o % NUM_INPUTS) err_b = err_b + 1;
                            if (seen_b[src][sq[7:0]] == sq[8]) err_b = err_b + 1;  // twice
                            seen_b[src][sq[7:0]] = sq[8];
                        end
                    end
                end
            end
        end else begin
            delivered_b = 0; err_b = 0;
            for (integer i = 0; i < NUM_INPUTS; ++i) begin cnt_b[i] = '0; seen_b[i] = '1; end
        end
    end
    /* verilator lint_on WIDTH */
    /* verilator lint_on BLKSEQ */

    logic all_done;
    always_comb begin
        all_done = (valid_in == '0) && (valid_out == '0);
        for (integer i = 0; i < NUM_INPUTS; ++i) all_done = all_done && (cnt_b[i][23:0] == seq_in[i]) && (seq_in[i] != 0);
    end
    assign idle      = all_done;
    assign delivered = 32'(delivered_b);
    assign errors    = errors_r + 32'(err_b);
    assign longest   = longest_r;
    assign unstable  = unstable_r;
endmodule
/* verilator lint_on UNUSEDSIGNAL */
