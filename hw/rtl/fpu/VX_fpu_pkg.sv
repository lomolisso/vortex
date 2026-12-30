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

`ifndef VX_FPU_PKG_VH
`define VX_FPU_PKG_VH

`include "VX_define.vh"

package VX_fpu_pkg;

    import VX_gpu_pkg::*;

    typedef struct packed {
        logic is_normal;
        logic is_zero;
        logic is_subnormal;
        logic is_inf;
        logic is_nan;
        logic is_quiet;
        logic is_signaling;
    } fclass_t;

    typedef struct packed {
        logic NV; // 4-Invalid
        logic DZ; // 3-Divide by zero
        logic OF; // 2-Overflow
        logic UF; // 1-Underflow
        logic NX; // 0-Inexact
    } fflags_t;

    // Float formats of a conversion, numbered as in dpi_float.cpp
    localparam FPU_FMT_BITS = 2;
    localparam FPU_FMT_F32  = 2'd0;
    localparam FPU_FMT_F64  = 2'd1;
    localparam FPU_FMT_F16  = 2'd2;

    // One side of an INST_FPU_F2F is F32, fmt[1] names the other one.
    function automatic logic [FPU_FMT_BITS-1:0] f2f_other_fmt(input logic is_half);
        return is_half ? FPU_FMT_F16 : FPU_FMT_F64;
    endfunction

    function automatic logic [FPU_FMT_BITS-1:0] f2f_src_fmt(input logic [INST_FMT_BITS-1:0] fmt);
        return fmt[0] ? FPU_FMT_F32 : f2f_other_fmt(fmt[1]);
    endfunction

    function automatic logic [FPU_FMT_BITS-1:0] f2f_dst_fmt(input logic [INST_FMT_BITS-1:0] fmt);
        return fmt[0] ? f2f_other_fmt(fmt[1]) : FPU_FMT_F32;
    endfunction

    `DECL_EXECUTE_T (fpu, `VX_CFG_NUM_FPU_LANES);

endpackage

`endif // VX_FPU_PKG_VH
