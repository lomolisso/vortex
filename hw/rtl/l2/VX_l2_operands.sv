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
`include "VX_define.vh"

// Operands of one lane: the data of stores and atomics, a sector with its byte
// enables in each place, and the receivers of a pushed read. Two banks with one
// port each, so a sector can come in while another is read. What cannot be
// written now is not granted and stays at its input.
module VX_l2_operands import VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter DATAW = NOC_SECTOR_SIZE + NOC_SECTOR_BITS
) (
    input  wire                     clk,
    input  wire                     reset,

    // in the order in which the inputs are served
    input  wire [1:0]               want,
    input  wire [1:0][DATAW-1:0]    wdata,
    output wire [1:0]               grant,
    output wire [1:0][L2_OPERW-1:0] place,

    // gives the place back; the data come L2_OPER_LATENCY cycles later
    input  wire                     read,
    input  wire [L2_OPERW-1:0]      read_place,
    output wire [DATAW-1:0]         rdata,

    output wire [1:0]               ram_reads,
    output wire [1:0]               ram_writes
);
    localparam SIZE  = L2_OPERANDS / 2;
    localparam ADDRW = `LOG2UP(SIZE);

    `STATIC_ASSERT(L2_OPERANDS >= 4, ("invalid parameter"))

    wire [1:0]            free_valid, take;
    wire [1:0][ADDRW-1:0] free_index;

    wire read_bank = read_place[0];
    wire [1:0] reads = 2'(read) << read_bank;

    // the bank after the one used last comes first
    reg  turn;
    wire [1:0] open     = free_valid & ~reads;
    wire       bank0    = open[turn] ? turn : ~turn;
    assign     grant[0] = want[0] && (| open);
    wire       turn1    = grant[0] ? ~bank0 : turn;
    wire [1:0] open1    = open & ~(2'(grant[0]) << bank0);
    wire       bank1    = open1[turn1] ? turn1 : ~turn1;
    assign     grant[1] = want[1] && (| open1);

    always @(posedge clk) begin
        if (reset) begin
            turn <= 1'b0;
        end else begin
            turn <= grant[1] ? ~bank1 : turn1;
        end
    end

    assign place[0] = {free_index[bank0], bank0};
    assign place[1] = {free_index[bank1], bank1};

    wire [1:0] from1;   // the second input writes this bank
    wire [1:0][DATAW-1:0] ram_wdata, ram_rdata;
    wire [1:0][ADDRW-1:0] ram_raddr;

    for (genvar b = 0; b < 2; ++b) begin : g_banks
        assign from1[b]     = grant[1] && (bank1 == 1'(b));
        assign take[b]      = from1[b] || (grant[0] && (bank0 == 1'(b)));
        assign ram_wdata[b] = from1[b] ? wdata[1] : wdata[0];
        assign ram_raddr[b] = read_place[1 +: ADDRW];

        VX_l2_free #(
            .SIZE (SIZE)
        ) free_places (
            .clk   (clk),
            .reset (reset),
            .take  (take[b]),
            .give  (SIZE'(reads[b]) << read_place[1 +: ADDRW]),
            .valid (free_valid[b]),
            .index (free_index[b])
        );
    end

    VX_ram #(
        .DATAW   (DATAW),
        .SIZE    (SIZE),
        .PORTS   ("1RW"),
        .BANKS   (2),
        .LATENCY (L2_OPER_LATENCY)
    ) operands (
        .clk      (clk),
        .reset    (reset),
        .read     (reads),
        .raddr    (ram_raddr),
        `UNUSED_PIN (rd_ready),
        .rdata    (ram_rdata),
        .write    (take),
        .wmask    (2'b11),
        .waddr    (free_index),
        .wdata    (ram_wdata),
        `UNUSED_PIN (wr_ready)
    );

    reg [L2_OPER_LATENCY:1] bank_r;
    always @(posedge clk) begin
        bank_r[1] <= read_bank;
        for (integer k = 2; k <= L2_OPER_LATENCY; ++k) begin
            bank_r[k] <= bank_r[k-1];
        end
    end
    assign rdata = ram_rdata[bank_r[L2_OPER_LATENCY]];

    assign ram_reads  = reads;
    assign ram_writes = take;

endmodule
