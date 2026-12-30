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

// One deep queue against a reference queue. The bench drives the same pushes and
// pops into all of them. The oldest entry must be there in every cycle in which the
// queue is not empty: a queue that cannot keep the rate shows wrong data.

module queue_check #(
    parameter DATAW    = 32,
    parameter DEPTH    = 128,
    parameter OUT_REG  = 0,
    parameter LATENCY  = 1,
    parameter INTERVAL = 1
) (
    input  wire        clk,
    input  wire        reset,
    input  wire        push,
    input  wire        pop,
    output reg  [31:0] errors,
    output reg  [31:0] compared
);
    localparam ADDRW = `CLOG2(DEPTH);

    reg [DATAW-1:0] data_in;
    wire [DATAW-1:0] data_out;
    wire empty, full;
    wire [ADDRW:0] size;

    VX_fifo_queue #(
        .DATAW (DATAW), .DEPTH (DEPTH), .OUT_REG (OUT_REG), .RAM_LATENCY (LATENCY), .RAM_INTERVAL (INTERVAL)
    ) dut (
        .clk (clk), .reset (reset), .push (push), .pop (pop), .data_in (data_in), .data_out (data_out),
        .empty (empty), `UNUSED_PIN (alm_empty), .full (full), `UNUSED_PIN (alm_full), .size (size)
    );

    reg [DATAW-1:0] shadow [0:DEPTH-1];
    reg [ADDRW:0] rd_ptr, wr_ptr;
    wire [ADDRW:0] held = wr_ptr - rd_ptr;
    wire wrong = (size != held) || (empty != (held == 0)) || (full != (32'(held) == DEPTH))
              || ((held != 0) && (data_out != shadow[rd_ptr[ADDRW-1:0]]));

    always @(posedge clk) begin
        for (integer i = 0; i < DATAW; ++i) begin
            data_in[i] <= 1'($urandom);
        end
        if (reset) begin
            rd_ptr   <= '0;
            wr_ptr   <= '0;
            errors   <= '0;
            compared <= '0;
        end else begin
            if (push) begin
                shadow[wr_ptr[ADDRW-1:0]] <= data_in;
            end
            wr_ptr   <= wr_ptr + (ADDRW+1)'(push);
            rd_ptr   <= rd_ptr + (ADDRW+1)'(pop);
            compared <= compared + 32'(held != 0);
            if (wrong) begin
                if (errors < 5) begin
                    $display("%m: held %0d size %0d, out %h, expected %h", held, size, data_out, shadow[rd_ptr[ADDRW-1:0]]);
                end
                errors <= errors + 1;
            end
        end
    end

endmodule
