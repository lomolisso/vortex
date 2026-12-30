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

// Storage of a deep queue in a one-port memory. The memory's row holds ROW entries,
// so one push and one pop per cycle need two row accesses every ROW cycles, whatever
// their pattern. ROW must therefore be at least twice the memory's interval.
//
//   data_in --> tail (TAILS entries) --> memory --> head (HEADS entries) --> data_out
//
// A row is any ROW consecutive entries. While the memory holds none, entries skip it:
// from data_in or the tail, one per cycle, into the head. data_out is a register and
// shows the oldest entry in every cycle in which the queue is not empty, at every
// latency. Sizes, with reads going first:
//   A row is read once the head has room for it. That may wait INTERVAL-1 cycles for
//   a write to finish and must arrive before the LATENCY+1 entries ahead of it have
//   left: HEADS = ROW + LATENCY + INTERVAL.
//   A full tail row may wait INTERVAL cycles for a read before it: TAILS = ROW + INTERVAL.
// Both sizes hold in every reachable state and are the smallest that do.

`TRACING_OFF
module VX_fifo_ram #(
    parameter DATAW    = 32,
    parameter DEPTH    = 128,
    parameter LATENCY  = 1,
    parameter INTERVAL = 1,
    parameter ROW      = 2 * INTERVAL
) (
    input  wire             clk,
    input  wire             reset,
    input  wire             push,
    input  wire             pop,
    input  wire [DATAW-1:0] data_in,
    output wire [DATAW-1:0] data_out
);
    localparam ROWS  = DEPTH / ROW;
    localparam HEADS = ROW + LATENCY + INTERVAL;
    localparam TAILS = ROW + INTERVAL;
    localparam ADDRW = `CLOG2(ROWS);
    localparam HCNTW = `CLOG2(HEADS+1);
    localparam TCNTW = `CLOG2(TAILS+1);

    if (ROW < 2 * INTERVAL) begin : g_too_slow
        VX_fifo_ram_refuses_less_than_one_push_and_pop_per_cycle refused ();
    end
    if ((LATENCY < 1) || !`IS_POW2(ROW) || !`IS_POW2(DEPTH) || (ROWS < 2)) begin : g_bad_parameter
        VX_fifo_ram_refuses_bad_parameter refused ();
    end

    reg [HEADS-1:0][DATAW-1:0] head_r;
    reg [TAILS-1:0][DATAW-1:0] tail_r;
    reg [HCNTW-1:0] head_cnt_r;  // entries in the head and on their way there
    reg [TCNTW-1:0] tail_cnt_r;
    reg [ADDRW:0]   rows_r;      // rows in the memory that no read was issued for
    reg [ADDRW-1:0] rd_row_r, wr_row_r;

    // An entry pushed into and popped from an empty queue in one cycle leaves no trace.
    wire none   = (head_cnt_r == 0);
    wire pop_w  = pop && ~none;
    wire push_w = push && ~(pop && none);

    wire ready;
    wire direct = (rows_r == 0);
    wire room   = (head_cnt_r != HCNTW'(HEADS));
    wire rd     = ~direct && (head_cnt_r <= HCNTW'(HEADS - ROW)) && ready;
    wire move   = direct && room && (tail_cnt_r != 0);
    wire thru   = direct && room && (tail_cnt_r == 0) && push_w;
    wire wr     = (tail_cnt_r >= TCNTW'(ROW)) && ~(direct && room) && ~rd && ready;

    wire                  arrive;
    wire [HCNTW-1:0]      arrive_pos; // of the row's first entry
    wire [ROW*DATAW-1:0]  row_data;

    always @(posedge clk) begin
        if (reset) begin
            head_cnt_r <= '0;
            tail_cnt_r <= '0;
            rows_r     <= '0;
            rd_row_r   <= '0;
            wr_row_r   <= '0;
        end else begin
            head_cnt_r <= head_cnt_r - HCNTW'(pop_w) + (rd ? HCNTW'(ROW) : HCNTW'(move || thru));
            tail_cnt_r <= tail_cnt_r + TCNTW'(push_w && ~thru) - (wr ? TCNTW'(ROW) : TCNTW'(move));
            rows_r     <= rows_r + (ADDRW+1)'(wr) - (ADDRW+1)'(rd);
            rd_row_r   <= rd_row_r + ADDRW'(rd);
            wr_row_r   <= wr_row_r + ADDRW'(wr);
        end
    end

    // tail: the oldest entry is entry 0

    wire [TCNTW-1:0] tail_pos = tail_cnt_r - (wr ? TCNTW'(ROW) : TCNTW'(move));
    for (genvar i = 0; i < TAILS; ++i) begin : g_tail
        wire [DATAW-1:0] by_one, by_row;
        if (i + 1 < TAILS) begin : g_by_one
            assign by_one = tail_r[i+1];
        end else begin : g_no_by_one
            assign by_one = tail_r[i];
        end
        if (i + ROW < TAILS) begin : g_by_row
            assign by_row = tail_r[i+ROW];
        end else begin : g_no_by_row
            assign by_row = tail_r[i];
        end
        always @(posedge clk) begin
            if (push_w && ~thru && (tail_pos == TCNTW'(i))) begin
                tail_r[i] <= data_in;
            end else if (wr) begin
                tail_r[i] <= by_row;
            end else if (move) begin
                tail_r[i] <= by_one;
            end
        end
    end

    // head: the oldest entry is entry 0

    wire [HCNTW-1:0] head_pos = head_cnt_r - HCNTW'(pop_w);
    wire [HCNTW-1:0] row_pos  = arrive_pos - HCNTW'(pop_w);
    for (genvar i = 0; i < HEADS; ++i) begin : g_head
        wire [DATAW-1:0] by_one;
        if (i + 1 < HEADS) begin : g_by_one
            assign by_one = head_r[i+1];
        end else begin : g_no_by_one
            assign by_one = head_r[i];
        end

        wire [ROW-1:0] lane_hit;
        reg [DATAW-1:0] lane_data;
        for (genvar k = 0; k < ROW; ++k) begin : g_lane_hit
            if (i >= k) begin : g_reach
                assign lane_hit[k] = arrive && (row_pos == HCNTW'(i - k));
            end else begin : g_no_reach
                assign lane_hit[k] = 1'b0;
            end
        end
        always @(*) begin
            lane_data = '0;
            for (integer k = 0; k < ROW; ++k) begin
                lane_data |= {DATAW{lane_hit[k]}} & row_data[k * DATAW +: DATAW];
            end
        end

        always @(posedge clk) begin
            if (| lane_hit) begin
                head_r[i] <= lane_data;
            end else if ((move || thru) && (head_pos == HCNTW'(i))) begin
                head_r[i] <= move ? tail_r[0] : data_in;
            end else if (pop_w) begin
                head_r[i] <= by_one;
            end
        end
    end

    assign data_out = head_r[0];

    // reads on their way

    reg [LATENCY-1:0] flight_r;
    reg [LATENCY-1:0][HCNTW-1:0] flight_pos_r;
    for (genvar i = 0; i < LATENCY; ++i) begin : g_flight
        always @(posedge clk) begin
            flight_r[i] <= ~reset && ((i == 0) ? rd : flight_r[`MAX(i-1, 0)]);
            flight_pos_r[i] <= ((i == 0) ? head_cnt_r : flight_pos_r[`MAX(i-1, 0)]) - HCNTW'(pop_w);
        end
    end
    assign arrive     = flight_r[LATENCY-1];
    assign arrive_pos = flight_pos_r[LATENCY-1];

    wire wr_ready;
    `UNUSED_VAR (wr_ready)

    VX_ram #(
        .DATAW    (ROW * DATAW),
        .SIZE     (ROWS),
        .PORTS    ("1RW"),
        .LATENCY  (LATENCY),
        .INTERVAL (INTERVAL),
        .STORE    ("SRAM")
    ) ram (
        .clk      (clk),
        .reset    (reset),
        .read     (rd),
        .raddr    (rd_row_r),
        .rd_ready (ready),
        .rdata    (row_data),
        .write    (wr),
        .wmask    (1'b1),
        .waddr    (wr_row_r),
        .wdata    (tail_r[ROW-1:0]),
        .wr_ready (wr_ready)
    );

    `RUNTIME_ASSERT(~(push_w && ~thru && (tail_pos == TCNTW'(TAILS))), ("%t: *** %m: tail overflow", $time))
    `RUNTIME_ASSERT(~(arrive && pop_w && (arrive_pos == 0)), ("%t: *** %m: row arrives after its first entry was popped", $time))
    `RUNTIME_ASSERT(~(wr && (rows_r == (ADDRW+1)'(ROWS))), ("%t: *** %m: memory overflow", $time))
    `RUNTIME_ASSERT(~none || (direct && (tail_cnt_r == 0)), ("%t: *** %m: head empty before the queue", $time))

endmodule
`TRACING_ON
