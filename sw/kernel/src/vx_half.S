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

// The compiler's helpers for _Float16, which it calls because the target has no
// half-precision arithmetic: the same names as in the compiler's own run-time
// library, which stands behind this one on the link line.

// float __extendhfsf2(_Float16): the caller passes the half in fa0 with any
// bits above it, so it is NaN-boxed here.
.section .text.__extendhfsf2, "ax", @progbits
.type __extendhfsf2, @function
.global __extendhfsf2
__extendhfsf2:
    fmv.x.w t0, fa0
    lui     t1, 0xffff0
    or      t0, t0, t1
    fmv.w.x fa0, t0
    .insn r 0x53, 0, 0x20, fa0, fa0, f2     # fcvt.s.h fa0, fa0
    ret
.size __extendhfsf2, .-__extendhfsf2

// _Float16 __truncsfhf2(float), to nearest even
.section .text.__truncsfhf2, "ax", @progbits
.type __truncsfhf2, @function
.global __truncsfhf2
__truncsfhf2:
    .insn r 0x53, 0, 0x22, fa0, fa0, f0     # fcvt.h.s fa0, fa0, rne
    ret
.size __truncsfhf2, .-__truncsfhf2
