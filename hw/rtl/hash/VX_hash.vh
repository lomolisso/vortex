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

// Constants of the home and slice functions, included in the body of the modules of this folder.
// sw/common/vx_hash.h is the same code in C++ and explains the rules.

    localparam HASH_LINE_SHIFT = 7;  // 128-byte lines
    localparam HASH_LINE_BITS  = 30; // line address bits in value 1: 128 GB of memory
    localparam HASH_SEL_MAX    = 9;  // partition and slice bits

    typedef logic [HASH_LINE_BITS-1:0][HASH_SEL_MAX-1:0] hash_cols_t;

    typedef struct packed {
        logic                                        valid;
        logic [HASH_SEL_MAX-1:0][HASH_LINE_BITS-1:0] sel; // parity masks over the line: slice bits, then home bits
        logic [HASH_SEL_MAX-1:0][4:0]                own; // address bits that home and slice restore, ascending
        logic [HASH_SEL_MAX-1:0][HASH_SEL_MAX-1:0]   inv; // value 2: address bit own[i] from the select bits
    } hash_t;

    // Value 2: the slice adds (line >> hash_step_lsb) * hash_step
    function automatic integer hash_step(input integer slice_bits);
        case (slice_bits)
        0, 1:    return 1;
        2, 3:    return 3;
        4, 5:    return 7;
        default: return 27;
        endcase
    endfunction

    function automatic integer hash_step_lsb(input integer select_bits);
        return (select_bits + 2 > 10) ? select_bits + 2 : 10;
    endfunction

    // Lowest address bit that the home restores
    function automatic integer hash_home_lsb(input integer slice_bits, input integer granule);
        return (granule < slice_bits) ? slice_bits : granule;
    endfunction

    // Bits [lsb, lsb + n) of columns i-n+1 ... i are independent; for n = 1, not both zero in
    // columns i-1 and i.
    function automatic logic hash_spread(input hash_cols_t col, input integer i, input integer lsb, input integer n);
        logic [HASH_SEL_MAX-1:0][HASH_SEL_MAX-1:0] v;
        logic [HASH_SEL_MAX-1:0] low;
        logic ok;
        v = '0;
        if (n == 1) begin
            v[0] = col[i];
            if (i != 0) begin
                v[0] = v[0] | col[i-1];
            end
            ok = v[0][lsb];
        end else begin
            for (integer k = 0; k < n; ++k) begin
                v[k] = (col[i-k] >> lsb) & HASH_SEL_MAX'((1 << n) - 1);
            end
            ok = 1'b1;
            for (integer k = 0; k < n; ++k) begin
                low = v[k] & (~v[k] + HASH_SEL_MAX'(1));
                if (low == 0) begin
                    ok = 1'b0;
                end
                for (integer j = k + 1; j < n; ++j) begin
                    if ((v[j] & low) != 0) begin
                        v[j] = v[j] ^ v[k];
                    end
                end
            end
        end
        return ok;
    endfunction

    // Value 1, {found, columns}
    function automatic logic [$bits(hash_cols_t):0] hash_columns(input integer lp, input integer lm, input integer ls,
                                                                 input integer home_lsb, input logic [31:0] seed);
        hash_cols_t col;
        logic [HASH_SEL_MAX-1:0] c, smask, mmask, nmask;
        logic [31:0] rnd;
        logic found, both;
        smask = HASH_SEL_MAX'((1 << ls) - 1);
        mmask = HASH_SEL_MAX'((1 << lm) - 1);
        nmask = HASH_SEL_MAX'((1 << (lp + ls)) - 1);
        col = '0;
        found = 1'b0;
        for (integer attempt = 0; attempt < 64 && !found; ++attempt) begin
            rnd = ((seed << 6) + 32'(attempt) + 32'd1) * 32'h9e3779b1;
            found = 1'b1;
            for (integer i = 0; i < HASH_LINE_BITS && found; ++i) begin
                rnd = rnd ^ (rnd << 13);
                rnd = rnd ^ (rnd >> 17);
                rnd = rnd ^ (rnd << 5);
                both = (lp != 0) && (i + 1 >= home_lsb + lp);
                found = 1'b0;
                for (integer k = 0; k < (1 << (lp + ls)) && !found; ++k) begin
                    c = (rnd[16 +: HASH_SEL_MAX] ^ HASH_SEL_MAX'(k)) & nmask;
                    if (i < ls) begin
                        c = HASH_SEL_MAX'(1 << i) | ((i < lm) ? '0 : (c & mmask));
                    end else if (i < home_lsb) begin
                        c = c & smask;
                    end else if (i < home_lsb + lp) begin
                        c = (c & smask) | HASH_SEL_MAX'(1 << (ls + i - home_lsb));
                    end
                    col[i] = c;
                    found = 1'b1;
                    if (ls != 0 && i + 1 >= ls && !(ls == 1 && both)) begin
                        found = hash_spread(col, i, 0, ls);
                    end
                    if (found && lm >= 2 && i + 1 >= lm) begin
                        found = hash_spread(col, i, 0, lm);
                    end
                    if (found && lp >= 2 && both) begin
                        found = hash_spread(col, i, ls, lp);
                    end
                    if (found && both) begin
                        found = hash_spread(col, i, 0, lp + ls);
                    end
                end
            end
        end
        return {found, col};
    endfunction

    // The H100's masks over the line address: MP, slice in the MP, home partition
    function automatic logic [HASH_LINE_BITS-1:0] hash_h100_sel(input logic [1:0] field, input logic [1:0] i);
        case ({field, i})
        4'b0000: return HASH_LINE_BITS'(37'h0a45551100 >> HASH_LINE_SHIFT);
        4'b0001: return HASH_LINE_BITS'(37'h05fdef2400 >> HASH_LINE_SHIFT);
        4'b0010: return HASH_LINE_BITS'(37'h1b12264800 >> HASH_LINE_SHIFT);
        4'b0100: return HASH_LINE_BITS'(37'h1ae4f92800 >> HASH_LINE_SHIFT);
        4'b0101: return HASH_LINE_BITS'(37'h13ca4f4000 >> HASH_LINE_SHIFT);
        4'b0110: return HASH_LINE_BITS'(37'h1d1fbda400 >> HASH_LINE_SHIFT);
        4'b1000: return HASH_LINE_BITS'(37'h1cbd6ab000 >> HASH_LINE_SHIFT);
        4'b1001: return HASH_LINE_BITS'(37'h1f0ac7000 >> HASH_LINE_SHIFT);
        default: return HASH_LINE_BITS'(37'h1ac333000 >> HASH_LINE_SHIFT);
        endcase
    endfunction

    // `granule`: log2 of the lines that share a home partition in value 1
    function automatic hash_t hash_make(input integer partitions, input integer mps, input integer slices_per_mp,
                                        input integer home_kind, input integer slice_kind,
                                        input integer granule, input logic [31:0] seed);
        hash_t t;
        hash_cols_t col;
        logic [HASH_SEL_MAX-1:0][HASH_LINE_BITS-1:0] a;
        logic [HASH_SEL_MAX-1:0][HASH_SEL_MAX-1:0] u;
        logic [$bits(hash_cols_t):0] found;
        logic [HASH_LINE_BITS-1:0] ra;
        logic [HASH_SEL_MAX-1:0] ru;
        integer lp, lm, ls, n, home_lsb, kind, rank, p, limit;

        lp = $clog2(partitions);
        lm = $clog2(mps);
        ls = lm + $clog2(slices_per_mp);
        n  = lp + ls;
        t  = '0;
        col = '0;
        home_lsb = (home_kind == 0) ? ls : hash_home_lsb(ls, granule);
        t.valid = (lp <= 3) && (lm <= 3) && (ls - lm <= 3) && (home_lsb + n <= HASH_LINE_BITS);
        if (t.valid && (home_kind == 1 || slice_kind == 1)) begin
            found = hash_columns(lp, lm, ls, hash_home_lsb(ls, granule), seed);
            t.valid = found[$bits(hash_cols_t)];
            col = found[$bits(hash_cols_t)-1:0];
        end
        if (t.valid) begin
            for (integer s = 0; s < n; ++s) begin
                kind = (s < ls) ? slice_kind : home_kind;
                if (kind == 1) begin
                    for (integer i = 0; i < HASH_LINE_BITS; ++i) begin
                        t.sel[s][i] = col[i][s];
                    end
                end else if (kind == 2) begin
                    t.sel[s] = (s < lm) ? hash_h100_sel(2'd0, 2'(s))
                             : (s < ls) ? hash_h100_sel(2'd1, 2'(s - lm))
                                        : hash_h100_sel(2'd2, 2'(s - ls));
                end else begin
                    t.sel[s] = HASH_LINE_BITS'(1) << s;
                end
                t.own[s] = 5'((s < ls) ? s : home_lsb + s - ls);
            end
        end
        // Value 2: Gauss-Jordan over the lowest address bits whose columns are independent
        if (t.valid && (home_kind == 2 || slice_kind == 2)) begin
            a = t.sel;
            u = '0;
            for (integer s = 0; s < n; ++s) begin
                u[s][s] = 1'b1;
            end
            limit = (slice_kind == 2) ? hash_step_lsb(n) : HASH_LINE_BITS;
            rank = 0;
            for (integer i = 0; i < limit; ++i) begin
                p = n;
                for (integer s = n - 1; s >= rank; --s) begin
                    if (a[s][i]) begin
                        p = s;
                    end
                end
                if (p != n) begin
                    ra = a[p];
                    ru = u[p];
                    a[p] = a[rank];
                    u[p] = u[rank];
                    a[rank] = ra;
                    u[rank] = ru;
                    for (integer s = 0; s < n; ++s) begin
                        if (s != rank && a[s][i]) begin
                            a[s] = a[s] ^ ra;
                            u[s] = u[s] ^ ru;
                        end
                    end
                    t.own[rank] = 5'(i);
                    rank = rank + 1;
                end
            end
            t.inv = u;
            t.valid = (rank == n) && (home_kind <= 2) && (slice_kind <= 2);
        end
        return t;
    endfunction
