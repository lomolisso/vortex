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

// The reservations of a lane. A station holds one, of a line of its sets, and
// refuses it to other harts, else nobody's store-conditional may ever succeed.
//
// Each time a hart takes the station all harts are dealt new tickets. The one
// with the lowest of those that have failed since is marked, and only it may
// take the station next; the hart that had it is the last. It takes a free one
// when it has failed once more, by then most others have failed too. It takes a
// held one when it has failed 15 times more, because the holder may have left. A
// holder that reads again instead of storing gives the station up.
//
// The tickets are random because a fixed order can fall into step with the
// harts: a few fast ones then take the station whenever a slow one would be next.
//
// The marked hart may have left too. It loses its mark when the lane counts
// 2^span failures without one of its own. The span grows each time, and so
// exceeds what one try takes however many harts there are.
//
// A station is open to anybody again when the hart it served has seen nobody
// else fail since it was marked.
// The C++ form is sim/simx/mem/l2_reserve.h.
module VX_l2_reserve #(
    parameter HARTW    = 1,
    parameter ADDRW    = 1,
    parameter STATIONS = 1,
    parameter STATW    = `LOG2UP(STATIONS)
) (
    input  wire             clk,
    input  wire             reset,

    // A load-reserved, a store-conditional or another store takes its place in
    // the order of the requests to its line.
    input  wire             valid,
    input  wire             is_lr,
    input  wire             is_sc,
    input  wire [STATW-1:0] at,
    input  wire [ADDRW-1:0] addr,
    input  wire [HARTW-1:0] hart,
    output wire             sc_fail
);
    localparam FAILW = 4;       // all ones: failures that take a held station
    localparam FIRST = 3;       // the shortest span
    localparam SPANS = 24;      // width of the count of failures
    localparam SPANW = `CLOG2(SPANS);
    localparam DRAWW = 32;
    localparam TICKW = 10;

    `STATIC_ASSERT(HARTW + TICKW <= DRAWW, ("the draw is too narrow for the number of a hart"))

    typedef struct packed {
        logic             valid;
        logic [ADDRW-1:0] addr;
        logic [HARTW-1:0] hart;     // the holder, or the last one
        logic [DRAWW-1:0] deal;     // the draw when it took the station
        logic             marked;
        logic [HARTW-1:0] mark;
        logic [TICKW-1:0] ticket;   // of the marked hart
        logic             alone;    // nobody else has failed since the mark was set
        logic [FAILW-1:0] fails;    // of marked harts since the last one was served, but the first
        logic [SPANW-1:0] span;     // 2^span failures of the lane end the mark
        logic [1:0]       age;      // how often they have passed since the marked hart failed
    } station_t;

    station_t [STATIONS-1:0] stations;
    logic [SPANS-1:0] failures;
    logic [DRAWW-1:0] draw;     // steps with every failure, comes back after 2^32 - 1

    station_t st, st_n;
    assign st = stations[at];

    wire own       = st.valid && (st.hart == hart);
    wire same_line = st.valid && (st.addr == addr);
    wire is_marked = st.marked && (st.mark == hart);
    wire is_open   = ~st.valid && ~st.marked;
    wire is_due    = is_marked && (st.valid ? (& st.fails) : (| st.fails));
    wire is_over   = (st.age == 2'd2);

    // Each bit is the parity of a random half of the number's bits, so tickets
    // are spread evenly also for harts with numbers alike.
    wire [TICKW-1:0] ticket;
    for (genvar i = 0; i < TICKW; ++i) begin : g_ticket
        assign ticket[i] = (^ (hart & st.deal[i +: HARTW])) ^ st.deal[DRAWW-1-i];
    end

    // Whether this hart comes before the marked one.
    wire is_before = (hart != st.hart)
                  && ((st.mark == st.hart) || (ticket < st.ticket));

    assign sc_fail = is_sc && ~(same_line && own);

    // The low bits of the count that are all ones pass over with this failure.
    logic [STATIONS-1:0][1:0] older;
    for (genvar i = 0; i < STATIONS; ++i) begin : g_older
        wire passes = & (failures | ({SPANS{1'b1}} << stations[i].span));
        assign older[i] = stations[i].age + 2'(passes && (stations[i].age != 2'd2));
    end

    always @(*) begin
        st_n = st;
        if (is_lr) begin
            if (own && st.marked && ~is_marked) begin
                st_n.valid = 1'b0;
            end else if (own || is_open || is_due) begin
                st_n.valid = 1'b1;
                st_n.addr  = addr;
                st_n.hart  = hart;
                if (~own) begin
                    st_n.deal = draw;
                end
            end
            if (is_due && ~own) begin
                st_n.fails = '0;
                st_n.age   = '0;
            end
        end else if (is_sc) begin
            st_n.valid = st.valid && ~own;
            if (~sc_fail) begin
                st_n.marked = st.marked && ~(is_marked && st.alone);
            end else if (is_marked) begin
                st_n.fails = st.fails + FAILW'(st.fails != '1);
                st_n.age   = '0;
            end else if (~st.marked || is_over || is_before) begin
                st_n.marked = 1'b1;
                st_n.mark   = hart;
                st_n.ticket = ticket;
                st_n.alone  = 1'b1;
                st_n.age    = '0;
                if (~st.marked) begin
                    st_n.span = SPANW'(FIRST);
                end else if (is_over) begin
                    st_n.span = st.span + SPANW'(st.span != SPANW'(SPANS-1));
                end
                if (~st.marked || is_over) begin
                    st_n.fails = '0;
                end
            end else begin
                st_n.alone = 1'b0;
                st_n.age   = older[at];
            end
        end else begin
            st_n.valid = st.valid && ~same_line;
        end
    end

    always @(posedge clk) begin
        if (valid) begin
            for (integer i = 0; i < STATIONS; ++i) begin
                if (sc_fail) begin
                    stations[i].age <= older[i];
                end
            end
            stations[at] <= st_n;
            failures     <= failures + SPANS'(sc_fail);
            if (sc_fail) begin
                draw <= (draw >> 1) ^ (draw[0] ? DRAWW'(32'h80200003) : '0);
            end
        end
        if (reset) begin
            for (integer i = 0; i < STATIONS; ++i) begin
                stations[i].valid  <= 1'b0;
                stations[i].hart   <= '0;
                stations[i].deal   <= '0;
                stations[i].marked <= 1'b0;
            end
            failures <= '0;
            draw     <= DRAWW'(1);
        end
    end

endmodule
