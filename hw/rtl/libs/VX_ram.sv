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

// The memory wrapper. A memory states its shape, ports, banks, latency, interval
// and what a read returns that meets a write to the same word.
//
//   PORTS      "1RW":  one access per bank at a time, to waddr if it is a write.
//              "1R1W": a read and a write at a time.
//   BANKS      independent memories; nothing is arbitrated here.
//   LATENCY    cycles from a read to its data. 1: straight from the memory. 2: a
//              register behind it. 3: also a register in front of it, for writes
//              too. 0: asynchronous read, flip-flops only.
//   INTERVAL   cycles from one access of a port to the next one. `ready` is low
//              when a port cannot take an access; an access made then is an error.
//   COLLISION  "X":   unknown data, in the whole word of that bank: ways or fields
//                     that must survive a write to another one are separate banks.
//              "NEW": the word being written, from a bypass. SRAM: whole words only.
//              "OLD": the word before the write. Flip-flops only, no SRAM promises it.
//   STORE      "AUTO": SRAM if RAM_IS_LARGE, else flip-flops. "SRAM", "FLOPS": stated.
//
// rdata stays until the data of the next access: with "1RW" a write ends it too.
// A combination that cannot be built refers to a module that does not exist, whose
// name says why. That stops every tool, $error does not.

`TRACING_OFF
module VX_ram #(
    parameter DATAW    = 32,
    parameter SIZE     = 64,
    parameter MASKW    = 1,
    parameter `STRING PORTS = "1R1W",
    parameter BANKS    = 1,
    parameter LATENCY  = 1,
    parameter INTERVAL = 1,
    parameter `STRING COLLISION = "X",
    parameter `STRING STORE = "AUTO",
    parameter ADDRW    = `LOG2UP(SIZE)
) (
    input  wire                        clk,
    input  wire                        reset,

    input  wire [BANKS-1:0]            read,
    input  wire [BANKS-1:0][ADDRW-1:0] raddr,
    output wire [BANKS-1:0]            rd_ready,
    output wire [BANKS-1:0][DATAW-1:0] rdata,

    input  wire [BANKS-1:0]            write,
    input  wire [BANKS-1:0][MASKW-1:0] wmask,
    input  wire [BANKS-1:0][ADDRW-1:0] waddr,
    input  wire [BANKS-1:0][DATAW-1:0] wdata,
    output wire [BANKS-1:0]            wr_ready
);
    localparam ONE_PORT = (PORTS == "1RW");
    localparam SRAM     = (STORE == "SRAM") || ((STORE == "AUTO") && `RAM_IS_LARGE(SIZE, DATAW));
    localparam LANEW    = DATAW / MASKW;

    if ((LANEW * MASKW != DATAW)
     || (LATENCY < 0) || (LATENCY > 3)
     || (INTERVAL < 1) || (INTERVAL > 2)
     || !((PORTS == "1RW") || (PORTS == "1R1W"))
     || !((COLLISION == "X") || (COLLISION == "NEW") || (COLLISION == "OLD"))
     || !((STORE == "AUTO") || (STORE == "SRAM") || (STORE == "FLOPS"))
     || (ONE_PORT && (COLLISION != "X"))
     || ((LATENCY == 0) && (ONE_PORT || (INTERVAL != 1)))) begin : g_bad_parameter
        VX_ram_refuses_bad_parameter refused ();
    end
    if (SRAM && (LATENCY == 0)) begin : g_async_sram
        VX_ram_refuses_asynchronous_read_of_sram refused ();
    end
    if (SRAM && (COLLISION == "OLD")) begin : g_old_sram
        VX_ram_refuses_old_data_from_sram refused ();
    end
    if (SRAM && (COLLISION == "NEW") && (MASKW != 1)) begin : g_new_masked
        VX_ram_refuses_new_data_of_masked_sram refused ();
    end

    for (genvar b = 0; b < BANKS; ++b) begin : g_banks

        // interval

        if (INTERVAL > 1) begin : g_interval
            reg rd_busy_r, wr_busy_r;
            always @(posedge clk) begin
                rd_busy_r <= ~reset && ((read[b] && rd_ready[b]) || (ONE_PORT && write[b] && wr_ready[b]));
                wr_busy_r <= ~reset && ((write[b] && wr_ready[b]) || (ONE_PORT && read[b] && rd_ready[b]));
            end
            assign rd_ready[b] = ~rd_busy_r;
            assign wr_ready[b] = ~wr_busy_r;
        end else begin : g_no_interval
            assign rd_ready[b] = 1'b1;
            assign wr_ready[b] = 1'b1;
        end

        // access register

        wire rd, wr;
        wire [MASKW-1:0] mask;
        wire [ADDRW-1:0] ra, wa;
        wire [DATAW-1:0] wd;

        // the memory's one address, if it has one
        wire [ADDRW-1:0] raddr_w = (ONE_PORT && write[b]) ? waddr[b] : raddr[b];

        if (LATENCY == 3) begin : g_in_reg
            reg rd_r, wr_r;
            reg [MASKW-1:0] mask_r;
            reg [ADDRW-1:0] ra_r, wa_r;
            reg [DATAW-1:0] wd_r;
            always @(posedge clk) begin
                rd_r <= ~reset && read[b];
                wr_r <= ~reset && write[b];
                if (read[b] || write[b]) begin
                    ra_r <= raddr_w;
                end
                if (write[b]) begin
                    wa_r   <= waddr[b];
                    mask_r <= wmask[b];
                    wd_r   <= wdata[b];
                end
            end
            assign rd   = rd_r;
            assign wr   = wr_r;
            assign mask = mask_r;
            assign ra   = ra_r;
            assign wa   = wa_r;
            assign wd   = wd_r;
        end else begin : g_no_in_reg
            assign rd   = read[b];
            assign wr   = write[b];
            assign mask = wmask[b];
            assign ra   = raddr_w;
            assign wa   = waddr[b];
            assign wd   = wdata[b];
        end

        wire hit = rd && wr && (ra == wa);

        // storage; q is the word read in the last cycle, or now with LATENCY 0

        wire [DATAW-1:0] q, q_known;

        if (SRAM) begin : g_sram
        `ifdef ASIC
            VX_ram_array #(
        `else
            VX_ram_model #(
        `endif
                .DATAW    (DATAW),
                .SIZE     (SIZE),
                .MASKW    (MASKW),
                .ONE_PORT (ONE_PORT)
            ) ram_array (
                .clk   (clk),
                .read  (rd),
                .write (wr),
                .wmask (mask),
                .raddr (ra),
                .waddr (wa),
                .wdata (wd),
                .rdata (q)
            );

            if (COLLISION == "NEW") begin : g_bypass
                reg hit_r;
                reg [DATAW-1:0] wd_r;
                always @(posedge clk) begin
                    if (rd) begin
                        hit_r <= hit;
                    end
                    if (hit) begin
                        wd_r <= wd;
                    end
                end
                assign q_known = hit_r ? wd_r : q;
            end else begin : g_no_bypass
                assign q_known = q;
            end
        end else begin : g_flops
            wire [DATAW-1:0] stored, word;
            VX_ram_flops #(
                .DATAW (DATAW),
                .SIZE  (SIZE),
                .MASKW (MASKW)
            ) ram_flops (
                .clk   (clk),
                .write (wr),
                .wmask (mask),
                .waddr (wa),
                .wdata (wd),
                .raddr (ra),
                .rdata (stored)
            );

            for (genvar i = 0; i < MASKW; ++i) begin : g_lanes
                wire take = (COLLISION == "NEW") && wr && mask[i] && (ra == wa);
                assign word[i * LANEW +: LANEW] = take ? wd[i * LANEW +: LANEW] : stored[i * LANEW +: LANEW];
            end

            if (LATENCY == 0) begin : g_async
                assign q = word;
            end else begin : g_sync
                reg [DATAW-1:0] word_r;
                always @(posedge clk) begin
                    if (rd) begin
                        word_r <= word;
                    end
                end
                assign q = word_r;
            end
            assign q_known = q;
        end

        // unknown data

        wire [DATAW-1:0] q_out;

    `ifdef SIMULATION
        // Two-state simulation has no X. Here an unknown bit is wrong where the old and the
        // new word agree and random where they differ, so neither can be relied on.
        // After a write to a one-port memory it is the opposite of the last word read.
        wire lost = (hit && (COLLISION == "X")) || (ONE_PORT && wr);
        reg [31:0] noise_r;
        wire [DATAW-1:0] differs;
        wire [MASKW-1:0] mask_q;
        wire [DATAW-1:0] wd_q, written;
        wire unknown;
        always @(posedge clk) begin
            if (reset) begin
                noise_r <= 32'h2545F491 ^ (32'(b) * 32'h9E3779B9);
            end else if (hit) begin
                noise_r <= {noise_r[30:0], noise_r[31] ^ noise_r[21] ^ noise_r[1] ^ noise_r[0]};
            end
        end
        if (LATENCY == 0) begin : g_unknown_now
            assign unknown = lost;
            assign mask_q = mask;
            assign wd_q   = wd;
        end else begin : g_unknown
            reg unknown_r;
            reg [DATAW-1:0] wd_r;
            reg [MASKW-1:0] mask_r;
            always @(posedge clk) begin
                if (reset) begin
                    unknown_r <= 1'b0;
                end else if (rd || (ONE_PORT && wr)) begin
                    unknown_r <= lost;
                end
                if (rd) begin
                    wd_r   <= wd;
                    mask_r <= mask & {MASKW{wr}};
                end
            end
            assign unknown = unknown_r;
            assign mask_q = mask_r;
            assign wd_q   = wd_r;
        end
        // On whole words: with a statement per bit this was most of a model's C++.
        for (genvar i = 0; i < MASKW; ++i) begin : g_written
            assign written[i * LANEW +: LANEW] = LANEW'($signed(mask_q[i]));
        end
        assign differs = written & (wd_q ^ q);
        if (ONE_PORT) begin : g_q_ended
            reg [DATAW-1:0] seen_r;
            always @(posedge clk) begin
                if (~unknown) begin
                    seen_r <= q_known;
                end
            end
            `UNUSED_VAR (noise_r)
            `UNUSED_VAR (differs)
            assign q_out = unknown ? ~seen_r : q_known;
        end else begin : g_q_mixed
            wire [DATAW-1:0] noise = DATAW'({(DATAW / 32 + 1){noise_r}});
            assign q_out = unknown ? ((differs & noise) | ~(differs | q)) : q_known;
        end
    `else
        assign q_out = q_known;
    `endif

        // output register

        if (LATENCY >= 2) begin : g_out_reg
            reg rd_r;
            reg [DATAW-1:0] out_r;
            always @(posedge clk) begin
                rd_r <= ~reset && rd;
                if (rd_r) begin
                    out_r <= q_out;
                end
            end
        `ifdef SIMULATION
            // the register would hold over a write, but only at this latency
            reg wr_r, ended_r;
            always @(posedge clk) begin
                wr_r <= ~reset && ONE_PORT && wr;
                ended_r <= ~reset && ((ended_r && ~rd_r) || wr_r);
            end
            assign rdata[b] = ended_r ? ~out_r : out_r;
        `else
            assign rdata[b] = out_r;
        `endif
        end else begin : g_no_out_reg
            assign rdata[b] = q_out;
        end

    `ifdef RAM_STATS
        VX_ram_stats #(
            .DATAW    (DATAW),
            .SIZE     (SIZE),
            .MASKW    (MASKW),
            .PORTS    (PORTS),
            .BANK     (b),
            .BANKS    (BANKS),
            .LATENCY  (LATENCY),
            .INTERVAL (INTERVAL),
            .SRAM     (32'(SRAM))
        ) stats (
            .clk   (clk),
            .reset (reset),
            .read  (rd),
            .write (wr),
            .wmask (mask)
        );
    `endif

        `RUNTIME_ASSERT(~(ONE_PORT && read[b] && write[b]), ("%t: *** %m bank%0d: read and write in one cycle of a one-port memory", $time, b))
        `RUNTIME_ASSERT(~read[b] || rd_ready[b], ("%t: *** %m bank%0d: read inside the interval", $time, b))
        `RUNTIME_ASSERT(~write[b] || wr_ready[b], ("%t: *** %m bank%0d: write inside the interval", $time, b))
        `RUNTIME_ASSERT(~read[b] || (32'(raddr[b]) < SIZE), ("%t: *** %m bank%0d: read address %0d of %0d", $time, b, raddr[b], SIZE))
        `RUNTIME_ASSERT(~write[b] || (32'(waddr[b]) < SIZE), ("%t: *** %m bank%0d: write address %0d of %0d", $time, b, waddr[b], SIZE))
    end

endmodule
`TRACING_ON
