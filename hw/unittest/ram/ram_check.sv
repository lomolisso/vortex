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

// One VX_ram against a reference array, one bank per checker.
// Latency: rdata is compared in every cycle, so data a cycle early or late is an error.
// Rate: with `mode` RATE accesses are offered in every cycle; the bench compares counts.

module ram_check #(
    parameter DATAW    = 32,
    parameter SIZE     = 64,
    parameter MASKW    = 1,
    parameter `STRING PORTS = "1R1W",
    parameter LATENCY  = 1,
    parameter INTERVAL = 1,
    parameter `STRING COLLISION = "X",
    parameter `STRING STORE = "AUTO"
) (
    input  wire        clk,
    input  wire        reset,
    input  wire [2:0]  mode,
    output reg  [31:0] errors,
    output reg  [31:0] reads,
    output reg  [31:0] writes,
    output reg  [31:0] hits
);
    localparam ADDRW = `LOG2UP(SIZE);
    localparam LANEW = DATAW / MASKW;
    localparam ONE   = (PORTS == "1RW");
    localparam MODE_FILL = 0, MODE_NEAR = 2, MODE_RATE = 3, MODE_SPARSE = 4;

    typedef enum logic [1:0] {KNOWN, UNKNOWN, ENDED} kind_t;
    typedef struct packed {
        logic             valid;
        kind_t            kind;
        logic [DATAW-1:0] old_word;
        logic [DATAW-1:0] new_word;
    } expect_t;

    reg want_rd, want_wr;
    reg [MASKW-1:0] wmask;
    reg [ADDRW-1:0] raddr, waddr, fill_addr;
    reg [DATAW-1:0] wdata;
    wire [DATAW-1:0] rdata;
    wire rd_ready, wr_ready;
    wire write = want_wr && wr_ready;
    wire read  = want_rd && rd_ready && ~(ONE && write);

    VX_ram #(
        .DATAW (DATAW), .SIZE (SIZE), .MASKW (MASKW), .PORTS (PORTS),
        .LATENCY (LATENCY), .INTERVAL (INTERVAL), .COLLISION (COLLISION), .STORE (STORE)
    ) dut (
        .clk (clk), .reset (reset),
        .read (read), .raddr (raddr), .rd_ready (rd_ready), .rdata (rdata),
        .write (write), .wmask (wmask), .waddr (waddr), .wdata (wdata), .wr_ready (wr_ready)
    );

    reg [DATAW-1:0] shadow [0:SIZE-1];
    expect_t now, due, last_r;
    expect_t [3:1] pipe_r;

    wire hit = read && write && (raddr == waddr);
    wire [DATAW-1:0] merged;
    for (genvar i = 0; i < MASKW; ++i) begin : g_merged
        assign merged[i * LANEW +: LANEW] = wmask[i] ? wdata[i * LANEW +: LANEW] : shadow[waddr][i * LANEW +: LANEW];
    end

    wire expect_t arrives = (LATENCY == 0) ? now : pipe_r[`MAX(LATENCY, 1)];

    always @(*) begin
        now.valid    = read || (ONE && write);
        now.old_word = (hit && (COLLISION == "NEW")) ? merged : shadow[raddr];
        now.new_word = merged;
        now.kind     = (ONE && write) ? ENDED : ((hit && (COLLISION == "X")) ? UNKNOWN : KNOWN);
        due = arrives.valid ? arrives : last_r;
        if (due.kind == ENDED) begin
            due.old_word = last_r.old_word;
        end
    end

    wire wrong = (due.kind == KNOWN)   ? (rdata != due.old_word)
               : (due.kind == UNKNOWN) ? ((rdata == due.old_word) || (rdata == due.new_word))
                                       : (rdata == due.old_word);

    function automatic [ADDRW-1:0] pick(input near);
        pick = ADDRW'($urandom_range(near ? 3 : SIZE - 1));
    endfunction

    always @(posedge clk) begin
        pipe_r <= {pipe_r[2:1], now};
        if (arrives.valid) begin
            last_r <= due;
        end
        // an asynchronous read holds nothing
        if (due.valid && wrong && ((LATENCY != 0) || read)) begin
            if (errors < 5) begin
                $display("%m: kind %0d, read %h, old %h, new %h", due.kind, rdata, due.old_word, due.new_word);
            end
            errors <= errors + 1;
        end
        reads  <= reads + 32'(read);
        writes <= writes + 32'(write);
        hits   <= hits + 32'(hit);
        if (write) begin
            shadow[waddr] <= merged;
            fill_addr <= (32'(fill_addr) == SIZE - 1) ? '0 : fill_addr + ADDRW'(1);
        end

        want_rd <= (mode == MODE_RATE) ? 1'b1 : ((mode == MODE_SPARSE) ? ($urandom_range(7) == 0) : ($urandom_range(3) != 0));
        want_wr <= (mode == MODE_RATE) ? ~ONE : ((mode == MODE_SPARSE) ? ($urandom_range(15) == 0) : ($urandom_range(3) == 0));
        raddr   <= pick(mode == MODE_NEAR);
        waddr   <= pick(mode == MODE_NEAR);
        for (integer i = 0; i < MASKW; ++i) begin
            wmask[i] <= (MASKW == 1) || 1'($urandom);
        end
        for (integer i = 0; i < DATAW; ++i) begin
            wdata[i] <= 1'($urandom);
        end
        if (mode == MODE_FILL) begin
            want_rd <= 1'b0;
            want_wr <= 1'b1;
            wmask   <= '1;
            waddr   <= write ? ((32'(fill_addr) == SIZE - 1) ? '0 : fill_addr + ADDRW'(1)) : fill_addr;
        end
        if (reset) begin
            pipe_r    <= '0;
            last_r    <= '0;
            errors    <= '0;
            reads     <= '0;
            writes    <= '0;
            hits      <= '0;
            fill_addr <= '0;
            waddr     <= '0;
            want_rd   <= 1'b0;
            want_wr   <= 1'b0;
        end
    end

endmodule
