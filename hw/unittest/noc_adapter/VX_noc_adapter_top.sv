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

// One VX_noc_mem_path per row of CASES, all driven at once: port width, ports
// per requester and link settings differ. Each port's bus is on 64-bit fields
// (main.cpp names them) and a line of data.
module VX_noc_adapter_top import VX_gpu_pkg::*; #(
    localparam NUM_CASES  = 8,
    localparam MAX_PORTS  = 4,
    localparam NUM_BUSES  = NUM_CASES * MAX_PORTS,
    localparam NUM_FIELDS = 15,
    localparam NUM_SET    = 7
) (
    input  wire                                       clk,
    input  wire                                       reset,

    output wire [NUM_CASES-1:0][NUM_SET-1:0][15:0]    settings,
    output wire [2:0][31:0]                           info,

    input  wire [NUM_BUSES-1:0]                       in_valid,
    input  wire [NUM_BUSES-1:0][NUM_FIELDS-1:0][63:0] in_field,
    input  wire [NUM_BUSES-1:0][1023:0]               in_data,
    output wire [NUM_BUSES-1:0]                       in_ready,

    output wire [NUM_BUSES-1:0]                       out_valid,
    output wire [NUM_BUSES-1:0][NUM_FIELDS-1:0][63:0] out_field,
    output wire [NUM_BUSES-1:0][1023:0]               out_data,
    input  wire [NUM_BUSES-1:0]                       out_ready,

    input  wire [NUM_BUSES-1:0]                       l2_rsp_valid,
    input  wire [NUM_BUSES-1:0][1:0][63:0]            l2_rsp_tag,     // {uuid, value}
    input  wire [NUM_BUSES-1:0][1023:0]               l2_rsp_data,
    output wire [NUM_BUSES-1:0]                       l2_rsp_ready,

    output wire [NUM_BUSES-1:0]                       sm_rsp_valid,
    output wire [NUM_BUSES-1:0][1:0][63:0]            sm_rsp_tag,
    output wire [NUM_BUSES-1:0][1023:0]               sm_rsp_data,
    input  wire [NUM_BUSES-1:0]                       sm_rsp_ready,

    output wire [NUM_CASES-1:0]                       busy
);
    typedef logic [15:0] num_t;

    localparam CASE_CORES = `MIN(2, NUM_TOTAL_CORES);

    function automatic logic [NUM_SET-1:0][15:0] row(
        input num_t size, input num_t ports, input num_t ser, input num_t stages, input num_t clk_div, input num_t clk_mul, input num_t cid
    );
        row = {cid, clk_mul, clk_div, stages, ser, ports, size};
    endfunction

    // the first row is case 0, so the highest element
    localparam [NUM_CASES-1:0][NUM_SET-1:0][15:0] CASES = {
        row( 64, 1, 1, 0, 1, 1, num_t'(NUM_TOTAL_CORES - CASE_CORES)),
        row( 64, 2, 1, 0, 1, 1, 0),
        row( 64, 4, 2, 3, 1, 1, 0),
        row( 32, 1, 4, 1, 1, 1, 0),
        row(128, 2, 1, 7, 1, 1, 0),
        row( 64, 1, 1, 1, 2, 1, 0),
        row( 64, 2, 2, 2, 1, 2, 0),
        row( 32, 4, 1, 0, 1, 1, 0)
    };

    assign info = {32'(NUM_TOTAL_CORES), 32'(SOCKET_MEM_ARB_TAG_WIDTH - UUID_WIDTH), 32'(UUID_WIDTH)};

    for (genvar c = 0; c < NUM_CASES; ++c) begin : g_cases
        localparam [NUM_SET-1:0][15:0] CASE = CASES[NUM_CASES-1-c];
        localparam SIZE  = 32'(CASE[0]);
        localparam PORTS = 32'(CASE[1]);
        assign settings[c] = CASE;

        VX_mem_bus_if #(
            .DATA_SIZE (SIZE),
            .TAG_WIDTH (SOCKET_MEM_ARB_TAG_WIDTH)
        ) sm_bus_if[PORTS]();

        VX_mem_bus_if #(
            .DATA_SIZE (SIZE),
            .TAG_WIDTH (L2_TAG_WIDTH)
        ) l2_bus_if[PORTS]();

        VX_noc_mem_path #(
            .INSTANCE_ID   (`SFORMATF(("case%0d", c))),
            .NUM_PORTS     (PORTS),
            .DATA_SIZE     (SIZE),
            .TAG_IN_WIDTH  (SOCKET_MEM_ARB_TAG_WIDTH),
            .TAG_OUT_WIDTH (L2_TAG_WIDTH),
            .CORE_BASE     (32'(CASE[6])),
            .CORES         (CASE_CORES),
            .SER           (32'(CASE[2])),
            .STAGES        (32'(CASE[3])),
            .CLK_DIV       (32'(CASE[4])),
            .CLK_MUL       (32'(CASE[5]))
        ) path (
            .clk       (clk),
            .reset     (reset),
            .sm_bus_if (sm_bus_if),
            .l2_bus_if (l2_bus_if),
            .busy      (busy[c])
        );

        for (genvar p = 0; p < MAX_PORTS; ++p) begin : g_ports
            localparam B = c * MAX_PORTS + p;
            if (p < PORTS) begin : g_used
                wire [NUM_FIELDS-1:0][63:0] f;
                assign f = in_field[B];

                mem_bus_attr_t in_attr;
                always @(*) begin
                    in_attr = '0;
                    in_attr.is_flush         = f[2][0];
                    in_attr.is_fence         = f[3][0];
                    in_attr.is_addr_io       = f[4][0];
                    in_attr.amo.amo_valid    = f[5][0];
                    in_attr.amo.amo_op       = amo_op_e'(f[6]);
                    in_attr.amo.amo_unsigned = f[7][0];
                `ifdef VX_CFG_EXT_ZACAS_ENABLE
                    in_attr.amo.amo_cmp      = `VX_CFG_XLEN'(f[8]);
                `endif
                    in_attr.amo.hart_id      = HART_ID_WIDTH'(f[9]);
                end
                `UNUSED_VAR (f)
                `UNUSED_VAR (in_data[B])
                `UNUSED_VAR (l2_rsp_data[B])
                `UNUSED_VAR (l2_rsp_tag[B])

                assign sm_bus_if[p].req_valid          = in_valid[B];
                assign sm_bus_if[p].req_data.rw        = f[0][0];
                assign sm_bus_if[p].req_data.addr      = ($bits(sm_bus_if[p].req_data.addr))'(f[1]);
                assign sm_bus_if[p].req_data.data      = in_data[B][SIZE*8-1:0];
                assign sm_bus_if[p].req_data.byteen    = SIZE'({f[13], f[12]});
                assign sm_bus_if[p].req_data.attr      = in_attr;
                assign sm_bus_if[p].req_data.tag.value = ($bits(sm_bus_if[p].req_data.tag.value))'(f[10]);
                assign sm_bus_if[p].req_data.tag.uuid  = UUID_WIDTH'(f[11]);
                assign in_ready[B] = sm_bus_if[p].req_ready;

                assign sm_rsp_valid[B] = sm_bus_if[p].rsp_valid;
                assign sm_rsp_tag[B]   = {64'(sm_bus_if[p].rsp_data.tag.uuid), 64'(sm_bus_if[p].rsp_data.tag.value)};
                assign sm_rsp_data[B]  = 1024'(sm_bus_if[p].rsp_data.data);
                assign sm_bus_if[p].rsp_ready = sm_rsp_ready[B];

                // Whatever else the attributes hold must stay 0.
                mem_bus_attr_t out_attr, rest;
                assign out_attr = l2_bus_if[p].req_data.attr;
                always @(*) begin
                    rest = out_attr;
                    rest.is_flush   = 1'b0;
                    rest.is_fence   = 1'b0;
                    rest.is_addr_io = 1'b0;
                    rest.amo.amo_valid    = 1'b0;
                    rest.amo.amo_op       = amo_op_e'('0);
                    rest.amo.amo_unsigned = 1'b0;
                `ifdef VX_CFG_EXT_ZACAS_ENABLE
                    rest.amo.amo_cmp      = '0;
                `endif
                    rest.amo.hart_id      = '0;
                end

                assign out_valid[B] = l2_bus_if[p].req_valid;
                assign out_data[B]  = 1024'(l2_bus_if[p].req_data.data);
                assign l2_bus_if[p].req_ready = out_ready[B];

                wire [127:0] out_byteen = 128'(l2_bus_if[p].req_data.byteen);
                assign out_field[B][0]  = 64'(l2_bus_if[p].req_data.rw);
                assign out_field[B][1]  = 64'(l2_bus_if[p].req_data.addr);
                assign out_field[B][2]  = 64'(out_attr.is_flush);
                assign out_field[B][3]  = 64'(out_attr.is_fence);
                assign out_field[B][4]  = 64'(out_attr.is_addr_io);
                assign out_field[B][5]  = 64'(out_attr.amo.amo_valid);
                assign out_field[B][6]  = 64'(out_attr.amo.amo_op);
                assign out_field[B][7]  = 64'(out_attr.amo.amo_unsigned);
            `ifdef VX_CFG_EXT_ZACAS_ENABLE
                assign out_field[B][8]  = 64'(out_attr.amo.amo_cmp);
            `else
                assign out_field[B][8]  = '0;
            `endif
                assign out_field[B][9]  = 64'(out_attr.amo.hart_id);
                assign out_field[B][10] = 64'(l2_bus_if[p].req_data.tag.value);
                assign out_field[B][11] = 64'(l2_bus_if[p].req_data.tag.uuid);
                assign out_field[B][12] = out_byteen[63:0];
                assign out_field[B][13] = out_byteen[127:64];
                assign out_field[B][14] = 64'(| rest);

                assign l2_bus_if[p].rsp_valid          = l2_rsp_valid[B];
                assign l2_bus_if[p].rsp_data.data      = l2_rsp_data[B][SIZE*8-1:0];
                assign l2_bus_if[p].rsp_data.tag.value = ($bits(l2_bus_if[p].rsp_data.tag.value))'(l2_rsp_tag[B][0]);
                assign l2_bus_if[p].rsp_data.tag.uuid  = UUID_WIDTH'(l2_rsp_tag[B][1]);
                assign l2_rsp_ready[B] = l2_bus_if[p].rsp_ready;
            end else begin : g_unused
                assign in_ready[B]     = 1'b0;
                assign out_valid[B]    = 1'b0;
                assign out_field[B]    = '0;
                assign out_data[B]     = '0;
                assign l2_rsp_ready[B] = 1'b0;
                assign sm_rsp_valid[B] = 1'b0;
                assign sm_rsp_tag[B]   = '0;
                assign sm_rsp_data[B]  = '0;
                `UNUSED_VAR ({in_valid[B], in_field[B], in_data[B], out_ready[B], l2_rsp_valid[B], l2_rsp_tag[B], l2_rsp_data[B], sm_rsp_ready[B]})
            end
        end
    end

endmodule
