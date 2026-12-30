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

// The atomic unit of a slice: one sector per cycle, elements of 4 or 8 bytes,
// each with the byte enable of its first byte. A compare-and-swap has its
// comparand in the other half of the sector. The old value is what the bank
// gives, or the result of an atomic that started some cycles before this one
// and has not reached the bank. The result comes FL cycles after its operands,
// also that of an integer operation. The next atomic takes a value from a
// register: an integer one a cycle later, a float one FL + 1 cycles later.
module VX_l2_atomic import VX_gpu_pkg::*, VX_noc_pkg::*, VX_l2_pkg::*; #(
    parameter BANKS = 1,
    parameter KEEP  = 4,                        // results that may be asked for
    parameter FL    = L2_FLOAT_LATENCY
) (
    input  wire                       clk,
    input  wire                       reset,

    input  wire                       valid,
    input  wire [4:0]                 aop,
    input  wire [1:0]                 esize,
    input  noc_ekind_e                ekind,
    input  wire                       sc_fail,
    // for each 8 bytes the same: one of these two has a bit set
    input  wire [NOC_SECTOR_SIZE/8-1:0][BANKS-1:0] from_bank,
    input  wire [NOC_SECTOR_SIZE/8-1:0][KEEP:1]    from_unit, // so many cycles after its operands
    input  wire [BANKS-1:0][NOC_SECTOR_BITS-1:0] old_in,
    input  wire [NOC_SECTOR_SIZE-1:0] bytes,
    input  wire [NOC_SECTOR_BITS-1:0] rhs,

    output wire [NOC_SECTOR_BITS-1:0] ret_data, // a cycle later
    output wire [NOC_SECTOR_BITS-1:0] result    // FL cycles later
);
    localparam E    = NOC_SECTOR_SIZE / 8;      // elements of 8 bytes
    localparam LAST = `MAX(KEEP, FL);

    // what an atomic gives, k cycles after its operands; a float one's from FL + 1 on
    reg  [LAST:1][NOC_SECTOR_BITS-1:0] value_r;

    logic [NOC_SECTOR_BITS-1:0] old_word;
    always @(*) begin
        old_word = '0;
        for (integer e = 0; e < E; ++e) begin
            for (integer b = 0; b < BANKS; ++b) begin
                old_word[64*e +: 64] |= old_in[b][64*e +: 64] & {64{from_bank[e][b]}};
            end
            for (integer k = 1; k <= KEEP; ++k) begin
                old_word[64*e +: 64] |= value_r[k][64*e +: 64] & {64{from_unit[e][k]}};
            end
        end
    end

    `UNUSED_VAR (bytes) // elements have 4 or 8 bytes, all or none of them written

    wire [NOC_SECTOR_BITS-1:0] cmp = {rhs[0 +: NOC_SECTOR_BITS/2], rhs[NOC_SECTOR_BITS/2 +: NOC_SECTOR_BITS/2]};
    wire       is_sc       = (aop == 5'(AMO_OP_SC));
    wire       is_float    = (ekind == NOC_ELEM_FLOAT) || (ekind == NOC_ELEM_BFLOAT);
    wire       is_unsigned = (ekind == NOC_ELEM_UNSIGNED);
    wire       wide        = (esize == 2'd2);
    wire [1:0] width       = wide ? 2'd3 : 2'd2;

    amo_op_e op;
    assign op = amo_op_e'(aop[$bits(amo_op_e)-1:0]);
    `RUNTIME_ASSERT(~valid || (5'(op) == aop), ("no such atomic in this configuration"))

    logic [NOC_SECTOR_BITS-1:0] new_word, ret_word;
    wire  [E-1:0][63:0] alu_new;        // of 8 bytes, or the lower 4
    wire  [E-1:0][31:0] alu_high;       // the upper 4
    wire  [E-1:0][1:0]  enable;

    for (genvar e = 0; e < E; ++e) begin : g_alus
        wire [63:0] high_new;
        assign enable[e] = {bytes[8*e+4] && ~wide, bytes[8*e]};

        VX_amo_alu #(
            .DATA_WIDTH (64)
        ) alu (
            .op          (op),
            .is_unsigned (is_unsigned),
            .width       (width),
            .old_word    (old_word[64*e +: 64]),
            .rhs         (rhs[64*e +: 64]),
            .cmp         (cmp[64*e +: 64]),
            `UNUSED_PIN (mbar_flip),
            `UNUSED_PIN (mbar_err),
            .new_word    (alu_new[e]),
            `UNUSED_PIN (ret_word)
        );

        VX_amo_alu #(
            .DATA_WIDTH (32)
        ) alu_upper (
            .op          (op),
            .is_unsigned (is_unsigned),
            .width       (2'd2),
            .old_word    ({32'd0, old_word[64*e+32 +: 32]}),
            .rhs         ({32'd0, rhs[64*e+32 +: 32]}),
            .cmp         ({32'd0, cmp[64*e+32 +: 32]}),
            `UNUSED_PIN (mbar_flip),
            `UNUSED_PIN (mbar_err),
            .new_word    (high_new),
            `UNUSED_PIN (ret_word)
        );
        assign alu_high[e] = high_new[31:0];
        `UNUSED_VAR (high_new[63:32])
    end

    always @(*) begin
        new_word = old_word;
        ret_word = old_word;
        for (integer e = 0; e < E; ++e) begin
            if (enable[e][0]) begin
                if (wide) begin
                    new_word[64*e +: 64] = alu_new[e];
                    ret_word[64*e +: 64] = is_sc ? 64'(sc_fail) : old_word[64*e +: 64];
                end else begin
                    new_word[64*e +: 32] = alu_new[e][31:0];
                    ret_word[64*e +: 32] = is_sc ? 32'(sc_fail) : old_word[64*e +: 32];
                end
            end
            if (enable[e][1]) begin
                new_word[64*e+32 +: 32] = alu_high[e];
                ret_word[64*e+32 +: 32] = is_sc ? 32'(sc_fail) : old_word[64*e+32 +: 32];
            end
        end
        // a float operation puts its elements in when it is done
        if (sc_fail || is_float) begin
            new_word = old_word;
        end
    end

    logic [NOC_SECTOR_BITS-1:0] float_word;     // the value at FL with the float results in it
    reg   [NOC_SECTOR_BITS-1:0] ret_r;
    always @(posedge clk) begin
        ret_r      <= ret_word;
        value_r[1] <= new_word;
        for (integer k = 2; k <= LAST; ++k) begin
            value_r[k] <= (k == FL + 1) ? float_word : value_r[k-1];
        end
    end
    assign ret_data = ret_r;
    assign result   = float_word;

`ifdef VX_CFG_EXT_FPAMO_ENABLE
    reg [FL:1]               float_r, wide_r;
    reg [FL:1][E-1:0][1:0]   enable_r;
    always @(posedge clk) begin
        float_r[1]  <= valid && is_float;
        wide_r[1]   <= wide;
        enable_r[1] <= enable;
        for (integer k = 2; k <= FL; ++k) begin
            float_r[k]  <= float_r[k-1];
            wide_r[k]   <= wide_r[k-1];
            enable_r[k] <= enable_r[k-1];
        end
        if (reset) begin
            float_r <= '0;
        end
    end

    wire [E-1:0][63:0] fpu_new, fpu_high;
    for (genvar e = 0; e < E; ++e) begin : g_fpus
        VX_amo_fpu #(
            .LATENCY (FL)
        ) fpu (
            .clk      (clk),
            .reset    (reset),
            .op       (op),
            .width    (width),
            .old_word (old_word[64*e +: 64]),
            .rhs      (rhs[64*e +: 64]),
            .new_word (fpu_new[e])
        );
        VX_amo_fpu #(
            .LATENCY (FL)
        ) fpu_upper (
            .clk      (clk),
            .reset    (reset),
            .op       (op),
            .width    (2'd2),
            .old_word ({32'd0, old_word[64*e+32 +: 32]}),
            .rhs      ({32'd0, rhs[64*e+32 +: 32]}),
            .new_word (fpu_high[e])
        );
        `UNUSED_VAR (fpu_high[e][63:32])
    end

    always @(*) begin
        float_word = value_r[FL];
        for (integer e = 0; e < E; ++e) begin
            if (float_r[FL] && enable_r[FL][e][0]) begin
                if (wide_r[FL]) begin
                    float_word[64*e +: 64] = fpu_new[e];
                end else begin
                    float_word[64*e +: 32] = fpu_new[e][31:0];
                end
            end
            if (float_r[FL] && enable_r[FL][e][1]) begin
                float_word[64*e+32 +: 32] = fpu_high[e][31:0];
            end
        end
    end
`else
    assign float_word = value_r[FL];
    `RUNTIME_ASSERT(~(valid && is_float), ("no float atomics in this configuration"))
`endif

    `RUNTIME_ASSERT(~valid || (esize == 2'd1) || (esize == 2'd2), ("elements of %0d bytes", 2 << esize))

endmodule
