#!/usr/bin/env python3
"""Hand-made kernels for ci/join_check.py: what it must refuse and what it must let through.
Right shapes that the check is allowed to refuse (code moved or renamed behind one copy) and
the FP status bits, which it does not follow, are left out.

Every kernel has one split whose two paths end in their own copy of the vx_join. The
expected answer follows from the warp's rule alone: the lanes that came through the first
copy go on behind the second one, so what stands behind only one copy is lost for them.

  cases.py BIN_DIR JOIN_CHECK VXBIN [name...]
"""

import os
import re
import subprocess
import sys
import tempfile

SPLIT, JOIN = ".insn r 0x0b,2,0,t0,a0,x0", ".insn r 0x0b,3,0,x0,t0,x0"
BAR, PRED = ".insn r 0x0b,4,0,x0,a2,a3", ".insn r 0x0b,5,0,x0,a4,a5"
SPLIT2, JOIN2 = ".insn r 0x0b,2,0,t1,a2,x0", ".insn r 0x0b,3,0,x0,t1,x0"
TMC = ".insn r 0x0b,0,0,x0,a3,x0"
# The prefix UPFX makes the next instruction read UR15 or UR14 in place of its second source.
U15, U14 = ".insn r 0x0b,1,5,x0,x15,x0; ", ".insn r 0x0b,1,5,x0,x14,x0; "
SUMS = U15 + "add a4,a2,x0; " + U14 + "add a5,a2,x0; "
PACK, GETW3 = ".insn r 0x0b,1,4,fa0,a2,a3", ".insn r 0x2b,6,3,a5,a2,x3"

HELPERS = """
  .globl f
  .type f,@function
f: sw a0,0(a1)
  ret
  .size f,.-f
  .globl g
  .type g,@function
g: sw a0,4(a1)
  ret
  .size g,.-g
"""


def kernel(a, b, tail="", name="kernel", armb="", typed=True):
    head = "  .globl %s\n%s%s:\n" % (name, "  .type %s,@function\n" % name if typed else "", name)
    return head + """  %s
  beqz a0,1f
  .globl %s_ja
%s_ja: %s
  %s
  j 2f
1: %s
  .globl %s_jb
%s_jb: %s
  %s
2: %s
  ret
""" % (SPLIT, name, name, JOIN, a, armb, name, name, JOIN, b, tail) + ("  .size %s,.-%s\n" % (name, name) if typed else "")


def loop(body, count="a3"):
    return "mv a5,%s; 7: %s; addi a5,a5,-1; bnez a5,7b" % (count, body)


ST = "sw a2,0(a1)"
# name: (code behind the first copy, behind the second copy, common code behind both)
REFUSE = {
    "store": (ST, "", ""),
    "store_second_copy": ("", ST, ""),
    "store_value": (ST, "sw a3,0(a1)", ""),
    "store_place": (ST, "sw a2,4(a1)", ""),
    "store_width": (ST, "sh a2,0(a1)", ""),
    "store_order": ("sw a2,0(a1); sw a3,0(a1)", "sw a3,0(a1); sw a2,0(a1)", ""),
    "load": ("lw a2,0(a3)", "", ST),
    "load_past_store": ("lw a4,0(a1); sw a2,0(a1)", "sw a2,0(a1); lw a4,0(a1)", "sw a4,8(a1)"),
    "int": ("addi a2,a2,1", "", ST),
    "fp": ("fadd.s fa0,fa0,fa1", "", "fsw fa0,0(a1)"),
    "fp_madd": ("fmadd.s fa0,fa0,fa1,fa2", "fmadd.s fa0,fa0,fa1,fa3", "fsw fa0,0(a1)"),
    "fp_rounding": ("fadd.s fa0,fa0,fa1,rtz", "fadd.s fa0,fa0,fa1,rne", "fsw fa0,0(a1)"),
    "amo": ("amoadd.w zero,a2,(a1)", "", ""),
    "amo_result": ("amoadd.w a4,a2,(a1)", "amoadd.w a4,a3,(a1)", "sw a4,0(a1)"),
    "amo_order": ("amoadd.w.aq zero,a2,(a1)", "amoadd.w zero,a2,(a1)", ""),
    "cas_compare": (".insn r 0x2f,2,0x14,a4,a1,a3", "mv a4,a2; .insn r 0x2f,2,0x14,a4,a1,a3", ""),
    "st_async_high": ("mv a5,a2; .insn r 0x5b,4,4,a6,a1,a4", ".insn r 0x5b,4,4,a6,a1,a4", ""),
    "wgmma_fragment": ("flw ft3,0(a3)", "", ".insn r 0x0b,1,2,x0,x0,x2"),
    "wgmma_a": ("flw fs8,0(a3)", "", ".insn r 0x0b,1,2,x0,x0,x2; flw fs8,0(a2)"),
    "wgmma_descriptor": ("addi a1,a1,8", "", ".insn r 0x0b,1,2,x0,x0,x2"),
    "wmma_fragment": ("flw fa2,0(a3)", "", ".insn r 0x0b,0,2,x0,x0,x0"),
    "ray_window": ("fadd.s ft3,ft3,ft3", "", ".insn r 0x2b,7,0,a4,a2,x0"),
    # The rd field is an FP register, a uniform register or the first of several registers.
    "packed_load_order": ("fadd.s fa0,fa1,fa1; " + PACK, PACK + "; fadd.s fa0,fa1,fa1", "fsw fa0,0(a1)"),
    "packed_load_int": ("addi a0,a0,1", "", PACK + "; sw a0,0(a1)"),
    "uniform_move_int": ("addi a7,a7,1", "", ".insn r 0x0b,0,6,a7,a2,x0; sw a7,0(a1)"),
    "window_second": ("li a7,0; " + GETW3, GETW3 + "; li a7,0", "sw a7,0(a1)"),
    "csr_read": ("csrr a2,0xcc0", "", ST),
    "csr_read_time": ("csrr a4,cycle; sw a2,0(a1)", "sw a2,0(a1); csrr a4,cycle", "sw a4,4(a1)"),
    "csr_write": ("csrw frm,a2", "", ""),
    "fence": ("fence rw,rw", "", ""),
    "barrier": (BAR, "", ""),
    "barrier_id": (BAR, "mv a2,a4; " + BAR, ""),
    "barrier_before_store": (BAR + "; " + ST, ST + "; " + BAR, ""),
    "tmc": (TMC, "", ""),
    "pred_loop": ("8: sw a2,0(a1); addi a4,a4,-1; " + PRED + "; bnez a4,8b", "", ""),
    "custom_op": (".insn r 0x2b,6,3,x0,a2,x0", "", ""),
    "custom_operand": (".insn r 0x2b,6,3,x0,a2,x0", "mv a2,a3; .insn r 0x2b,6,3,x0,a2,x0", ""),
    "tex_lod": ("mv a6,a5; .insn r4 0x2b,5,0,a7,a2,a3,a6", ".insn r4 0x2b,5,0,a7,a2,a3,a6", "sw a7,0(a1)"),
    "gather_value": ("mv a6,a5; .insn r4 0x2b,0,0,a7,a2,a3,a6", ".insn r4 0x2b,0,0,a7,a2,a3,a6", "sw a7,0(a1)"),
    "om_colour": ("mv a6,a5; .insn r4 0x2b,3,0,x0,a2,a3,a6", ".insn r4 0x2b,3,0,x0,a2,a3,a6", ""),
    "loop_one_side": (loop(ST), "", ""),
    "loop_body": (loop("sw a5,0(a1)"), loop("sw a2,0(a1)"), ""),
    "loop_count": (loop("sw a5,0(a1)"), loop("sw a5,0(a1)", "a4"), ""),
    "nested_store": (SPLIT2 + "; beqz a2,3f; sw a3,0(a1); 3: " + JOIN2, SPLIT2 + "; beqz a2,3f; 3: " + JOIN2, ""),
    "nested_one_side": (SPLIT2 + "; beqz a2,3f; sw a3,0(a1); 3: " + JOIN2, "", ""),
    "branch_condition": ("bne a2,a3,3f; sw a2,0(a1); 3:", "beq a2,a3,3f; sw a2,0(a1); 3:", ""),
    "call_one_side": ("addi sp,sp,-16; sd ra,0(sp); call f; ld ra,0(sp); addi sp,sp,16", "", ""),
    "call_argument": ("li a0,1; tail f", "li a0,2; tail f", ""),
    "tail_call": ("li a0,1; tail f", "li a0,1; tail g", ""),
    "return_value": ("li a0,1", "li a0,2", ""),
    "uniform_register": (U15 + "add a4,a2,x0", U14 + "add a4,a2,x0", "sw a4,0(a1)"),
    "uniform_sum": (SUMS + "sw a4,0(a1)", SUMS + "sw a5,0(a1)", ""),
    "uniform_place": (U15 + "add a4,a2,x0; add a5,a2,x0", "add a4,a2,x0; " + U15 + "add a5,a2,x0", "sw a4,0(a1); sw a5,4(a1)"),
}
ACCEPT = {
    "same_store": (ST, ST, ""),
    "same_loop": (loop("sw a5,0(a1)"), loop("sw a5,0(a1)"), ""),
    "same_barrier": (BAR, BAR, ST),
    "same_uniform_sum": (SUMS + "sw a4,0(a1)",) * 2 + ("",),
    "same_tmc": (TMC + "; " + ST, TMC + "; " + ST, ""),
    "same_pred_loop": ("8: sw a2,0(a1); addi a4,a4,-1; " + PRED + "; bnez a4,8b",) * 2 + ("",),
    "same_nested": (SPLIT2 + "; beqz a2,3f; sw a3,0(a1); 3: " + JOIN2,) * 2 + ("",),
    "same_custom": (".insn r 0x2b,6,3,x0,a2,x0",) * 2 + ("",),
    "dead_packed_load": ("fadd.s fa0,fa1,fa1", "", PACK + "; fsw fa0,0(a1)"),
    "dead_window": ("addi a7,a7,1", "", GETW3 + "; sw a7,0(a1)"),
    "same_tail_call": ("li a0,1; tail f",) * 2 + ("",),
    "same_call": ("addi sp,sp,-16; sd ra,0(sp); call f; ld ra,0(sp); addi sp,sp,16",) * 2 + ("",),
    "other_registers": ("addi a4,a2,1; sw a4,0(a1)", "addi a5,a2,1; sw a5,0(a1)", ""),
    "other_registers_amo": ("mv a4,a2; amoadd.w zero,a4,(a1)", "mv a5,a2; amoadd.w zero,a5,(a1)", ""),
    "branch_turned": ("bne a2,a3,3f; sw a2,0(a1); 3:", "beq a2,a3,3f; j 4f; 3: sw a2,0(a1); 4:", ""),
    "independent_order": ("addi a4,a2,1; addi a5,a3,1", "addi a5,a3,1; addi a4,a2,1", "sw a4,0(a1); sw a5,4(a1)"),
}


# Text and data lie next to each other, as in a real kernel. Without a base, lld leaves the file header at 0x10000.
def build(bins, d, name, text, base=("--image-base=0x80000000",)):
    s, o, e = (os.path.join(d, name + x) for x in (".s", ".o", ".elf"))
    with open(s, "w") as f:
        f.write("  .text\n  .globl _start\n_start:\n" + text + "  .data\n  .dword 0\n")
    subprocess.check_call([bins + "/clang", "--target=riscv64-unknown-elf", "-march=rv64imafd", "-mabi=lp64d", "-c", s, "-o", o])
    subprocess.check_call([bins + "/ld.lld", *base, "-Ttext=0x80001000", "-e", "_start", "--defsym=_edata=0x80003000", "--defsym=_end=0x80003000", o, "-o", e])
    nm = subprocess.check_output([bins + "/llvm-nm", e]).decode()
    return e, {l.split()[2]: int(l.split()[0], 16) for l in nm.splitlines()}


def run(*cmd):
    p = subprocess.run([sys.executable] + list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode()


def main(d):
    bins, check, vxbin, only = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    bad, n = 0, 0
    todo = [(k, kernel(*v), 1, "kernel") for k, v in REFUSE.items()] + [(k, kernel(*v), 0, None) for k, v in ACCEPT.items()]
    # Other shapes: three copies, the second of two kernels, a split inside a loop.
    third = kernel(ST, ST + "; j 2f").replace("1: ", "1: bnez a3,5f", 1).replace("2: ", "5: .globl kernel_jc\nkernel_jc: %s\n  sw a3,0(a1)\n2: " % JOIN, 1)
    todo += [("third_copy", third, 1, "kernel"),
             ("second_kernel", kernel(ST, ST) + kernel(ST, "", "", "other"), 1, "other"),
             ("two_kernels", kernel(ST, ST) + kernel("", "", ST, "other"), 0, None),
             ("inside_loop", kernel(ST, "", "").replace("kernel:\n", "kernel:\n0:\n", 1).replace("2: ", "2: addi a2,a2,-1; bnez a2,0b", 1), 1, "kernel")]
    # Not decided, exit 2: each round of a loop opens the same split once more.
    todo += [("split_in_loop", kernel("", "", "5: %s; bnez a2,5b; %s" % (SPLIT2, JOIN2)), 2, None)]
    for name, text, want, where in todo:
        if only and name not in only:
            continue
        n += 1
        elf, sym = build(bins, d, name, text + HELPERS)
        rc, out = run(check, elf)
        ok = rc == want
        if ok and where:
            split = "split 0x%x" % sym[where]
            joins = [hex(sym[s]) for s in sym if s.startswith(where + "_j")]
            line = [l for l in out.splitlines() if l.strip().startswith(where + ":") and split in l]
            ok = bool(line) and sum(j in line[0] for j in joins) >= 2
        bad += not ok
        print("%-4s %-24s exit %d, expected %d  %s" % ("ok" if ok else "BAD", name, rc, want,
              " / ".join(l.strip().replace(elf, "") for l in out.splitlines()[-1:])))
    # The build step itself: no kernel file for a refused kernel or one with a hole of 2 GB, one for a good kernel.
    if not only:
        os.environ["OBJCOPY"] = bins + "/llvm-objcopy"
        build(bins, d, "far_header", kernel(ST, ST) + HELPERS, ())
        for name, want in (("store", 1), ("same_store", 0), ("far_header", 1)):
            out = os.path.join(d, name + ".vxbin")
            rc, text = run(vxbin, os.path.join(d, name + ".elf"), out)
            size = os.path.getsize(out) if os.path.exists(out) else 0
            ok = (rc != 0 and size == 0) if want else (rc == 0 and 0 < size < 1 << 16)
            bad, n = bad + (not ok), n + 1
            print("%-4s vxbin.py %-15s exit %d %s" % ("ok" if ok else "BAD", name, rc, text.splitlines()[-1:]))
    print("join_check: %d kernels, %d with a wrong answer" % (n, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="join_check.") as d:
        sys.exit(main(d))
