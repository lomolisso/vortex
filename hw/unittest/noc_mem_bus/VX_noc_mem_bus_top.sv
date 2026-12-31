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

`ifndef MEM_BYTES
`define MEM_BYTES 64
`endif

// VX_noc_mem_bus with the fields of its packets and of its bus as ports.
module VX_noc_mem_bus_top import VX_gpu_pkg::*, VX_noc_pkg::*; (
    input  wire         clk,
    input  wire         reset,

    input  wire         req_valid,
    input  wire         req_head,
    input  wire         req_tail,
    input  wire         req_write,
    input  wire [63:0]  req_addr,   // in lines
    input  wire [3:0]   req_smask,
    input  wire [11:0]  req_tag,
    input  wire [127:0] req_byteen,
    input  wire [1023:0] req_data,
    output wire         req_ready,

    output wire         rsp_valid,
    output wire [3:0]   rsp_op,
    output wire [11:0]  rsp_tag,
    output wire [3:0]   rsp_smask,
    output wire [1023:0] rsp_data,
    input  wire         rsp_ready,

    output wire         bus_valid,
    output wire         bus_write,
    output wire         bus_io,
    output wire [63:0]  bus_addr,   // in blocks
    output wire [127:0] bus_byteen,
    output wire [1023:0] bus_data,
    output wire [31:0]  bus_tag,
    input  wire         bus_ready,

    input  wire         back_valid,
    input  wire [31:0]  back_tag,
    input  wire [1023:0] back_data,
    output wire         back_ready
);
    localparam VALUEW = 12 + 4 + 2;

    VX_mem_bus_if #(
        .DATA_SIZE (`MEM_BYTES),
        .TAG_WIDTH (UUID_WIDTH + VALUEW)
    ) bus_if();

    noc_req_hdr_t  hdr;
    noc_rsp_hdr_t  rsp_hdr;
    mem_bus_attr_t attr;
    wire [`MEM_BYTES*8-1:0] data_out;

    always @(*) begin
        hdr = '0;
        hdr.op    = req_write ? NOC_WR : NOC_RD;
        hdr.addr  = NOC_ADDR_WIDTH'(req_addr);
        hdr.smask = req_smask;
        hdr.tag   = NOC_TAG_WIDTH'(req_tag);
    end

    VX_noc_mem_bus #(
        .INSTANCE_ID ("mem_bus"),
        .MEM_BYTES   (`MEM_BYTES),
        .TAG_WIDTH   (UUID_WIDTH + VALUEW)
    ) dut (
        .clk        (clk),
        .reset      (reset),
        .req_valid  (req_valid),
        .req_head   (req_head),
        .req_tail   (req_tail),
        .req_hdr    (hdr),
        .req_byteen (req_byteen[`MEM_BYTES-1:0]),
        .req_data   (req_data[`MEM_BYTES*8-1:0]),
        .req_uuid   ('0),
        .req_ready  (req_ready),
        .rsp_valid  (rsp_valid),
        .rsp_hdr    (rsp_hdr),
        .rsp_data   (data_out),
        .rsp_ready  (rsp_ready),
        .mem_bus_if (bus_if)
    );

    assign attr       = bus_if.req_data.attr;
    assign rsp_op     = rsp_hdr.op;
    assign rsp_tag    = 12'(rsp_hdr.tag);
    assign rsp_smask  = rsp_hdr.smask;
    assign rsp_data   = 1024'(data_out);
    assign bus_valid  = bus_if.req_valid;
    assign bus_write  = bus_if.req_data.rw;
    assign bus_io     = attr.is_addr_io;
    assign bus_addr   = 64'(bus_if.req_data.addr);
    assign bus_byteen = 128'(bus_if.req_data.byteen);
    assign bus_data   = 1024'(bus_if.req_data.data);
    assign bus_tag    = 32'(bus_if.req_data.tag.value);
    assign bus_if.req_ready          = bus_ready;
    assign bus_if.rsp_valid          = back_valid;
    assign bus_if.rsp_data.data      = back_data[`MEM_BYTES*8-1:0];
    assign bus_if.rsp_data.tag.uuid  = '0;
    assign bus_if.rsp_data.tag.value = VALUEW'(back_tag);
    assign back_ready                = bus_if.rsp_ready;

    `UNUSED_VAR (rsp_hdr)
    `UNUSED_VAR (attr)
    `UNUSED_VAR (req_addr)
    `UNUSED_VAR (req_byteen)
    `UNUSED_VAR (req_data)
    `UNUSED_VAR (back_tag)
    `UNUSED_VAR (back_data)
    `UNUSED_VAR (bus_if.req_data.tag)
endmodule
