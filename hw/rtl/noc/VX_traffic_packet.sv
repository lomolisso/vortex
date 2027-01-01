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

// Counts the request packets that an L2 slice takes, as VX_traffic_line does for lines, in
// simulators built with TRAFFIC_STATS only. A packet counts when its last flit is taken;
// one that only passes on its way to another partition counts there.

`ifdef TRAFFIC_STATS
`include "dpi_traffic.vh"
`TRACING_OFF
module VX_traffic_packet import VX_noc_pkg::*; #(
    parameter `STRING LEVEL  = "",
    parameter `STRING CLIENT = "",
    parameter `STRING PLACE  = "",
    parameter SLICE          = 0    // over the GPU
) (
    input wire           clk,
    input wire           reset,
    input wire           fire,
    input wire           head,
    input wire           tail,
    input noc_req_flit_t flit
);
    noc_req_hdr_t hdr;
    assign hdr = flit.hdr;
    `UNUSED_VAR (hdr)
    `UNUSED_VAR (flit)

    localparam PARTITION = SLICE / NOC_PART_SLICES;
    wire here = (32'(hdr.home.part) == 32'(PARTITION));

    wire has_mask = noc_has_mask_flit(hdr.op, hdr.bytes);

    // The mask flit leads its packet.
    reg [NOC_LINE_SIZE-1:0] mask_r;
    always @(posedge clk) begin
        if (fire && head) begin
            mask_r <= NOC_LINE_SIZE'(flit.data);
        end
    end

    wire [NOC_LINE_SIZE-1:0] mask = has_mask ? mask_r
        : noc_byte_mask(hdr.smask, noc_has_payload(hdr.op) ? hdr.bytes : NOC_BYTES_SECTORS, hdr.aux.first, hdr.aux.last);

    int cls;
    always @(*) begin
        case (hdr.op)
        NOC_RD, NOC_RD_PUSH: cls = 0;
        NOC_WR:              cls = 1;
        NOC_AT, NOC_AT_RET:  cls = 2;
        default:             cls = 3;
        endcase
    end

    int unit_id;
    initial unit_id = dpi_traffic_open(LEVEL, CLIENT, PLACE);

    always @(posedge clk) begin
        if (~reset && fire && tail && here && unit_id >= 0) begin
            dpi_traffic_packet(unit_id, cls, mask, NOC_LINE_SIZE, SLICE, (hdr.rqst.part != hdr.home.part) ? 1 : 0);
        end
    end
endmodule
`TRACING_ON
`endif
