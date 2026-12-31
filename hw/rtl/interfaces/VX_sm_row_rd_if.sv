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

// Row read of an SM's shared memory: one row address per 16-byte column.
//
// Replies come in request order, a fixed number of cycles after the request is
// taken, and cannot be refused: the master has a place for every reply it asks for.

interface VX_sm_row_rd_if import VX_gpu_pkg::*; #(
    parameter TAG_WIDTH = 1
) ();

    logic                                             req_valid;
    logic                                             req_ready;
    logic [SM_SRAM_ROW_COLS-1:0][SM_SRAM_ROW_W-1:0]   req_row;
    logic [TAG_WIDTH-1:0]                             req_tag;

    logic                                             rsp_valid;
    logic [SM_SRAM_ROW_COLS-1:0][SM_SRAM_COL_BYTES*8-1:0] rsp_data;
    logic [TAG_WIDTH-1:0]                             rsp_tag;

    modport master (
        output req_valid,
        input  req_ready,
        output req_row,
        output req_tag,
        input  rsp_valid,
        input  rsp_data,
        input  rsp_tag
    );

    modport slave (
        input  req_valid,
        output req_ready,
        input  req_row,
        input  req_tag,
        output rsp_valid,
        output rsp_data,
        output rsp_tag
    );

endinterface
