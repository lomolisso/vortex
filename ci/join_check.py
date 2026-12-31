#!/usr/bin/env python3
"""Checks linked kernels for path-specific code behind a vx_join.

A diverged warp runs the first side of a vx_split up to a vx_join, then the other side
up to its own copy of that join, and goes on behind the second copy with all lanes. The
code behind the first copy never runs for the lanes that came through it. So the code
behind every copy of one split's join must have the same effect; the compiler breaks this
when it duplicates a join and then moves instructions of one side over it.

For each split the copies of its join are found by a walk over the stack of open splits.
Two copies are compared by symbolic execution of both continuations in step: same stores,
calls, warp instructions and branches, and equal live registers where the paths meet.

  join_check.py [-v] kernel.elf...     exit 1: a difference was found; 2: not checked
"""

import struct
import sys

X, F = 0, 32
ALL = (1 << 64) - 1


def bits(regs):
    m = 0
    for r in regs:
        m |= 1 << r
    return m


SP, RA = 1 << 2, 1 << 1
XARGS, FARGS = list(range(10, 18)), [F + r for r in range(10, 18)]
CALLER = bits([1] + list(range(5, 8)) + list(range(10, 18)) + list(range(28, 32)) +
              [F + r for r in list(range(0, 8)) + list(range(10, 18)) + list(range(28, 32))])
CALLEE = bits([2, 3, 4, 8, 9] + list(range(18, 28)) + [F + 8, F + 9] + [F + r for r in range(18, 28)])
RETVAL = bits([10, 11, F + 10, F + 11])

MARKS = {0: "vx_tmc", 1: "vx_wspawn", 2: "vx_split", 3: "vx_join", 4: "vx_barrier", 5: "vx_pred", 6: "vx_bar_async", 7: "vx_wsync"}


class Unsupported(Exception):
    pass


def sext(v, n):
    return v - (1 << n) if v >> (n - 1) & 1 else v


def custom(op, f3, f7, rd, rs1, rs2, rs3):
    """Registers that a Vortex instruction reads and writes, as in sim/simx/decode.cpp and the
    micro-operations made from it; None for an unknown one. Uniform registers are not followed:
    the instructions that write or name them are compared in order, and Compare.straight()
    gives the instruction behind a prefix (UPFX) a value of its own."""
    window = range(F, F + 8)
    if op == 0x0b:
        if f7 == 1:  # votes, shuffles
            return [rs1, rs2], [rd]
        if f7 == 2 and f3 == 0:  # wmma: accumulators, fragments of A and B
            return [*window, *range(F + 10, F + 18), *range(F + 24, F + 32)], window
        if f7 == 2 and f3 == 1:  # wgmma: accumulators, A as descriptor or fragment, descriptor of B
            acc = range(F, F + min(8 << (rs2 >> 1 & 3), 32))
            return [*acc, 11, *([10] if rs2 & 8 else range(F + 24, F + 28))], acc
        if f7 == 2 and f3 in (3, 4) or f7 == 5 or 8 <= f7 < 24 or f7 == 28:
            return [], []
        if f7 == 3:  # copy engine; f3 6: the bulk-group operations, 7: rs2 is the operation
            return [] if f3 == 6 else [rs1] if f3 == 7 else [rs1, rs2], []
        if f7 == 4:  # packed loads
            return [rs1, rs2], [rd + F]
        if f7 == 6:  # moves between a register and a uniform one
            return [rs1] if f3 == 0 else [], [rd] if f3 == 1 else []
        if f7 in (24, 25):  # reductions into a uniform register
            return [rs1], []
        if f7 == 26:  # elect; f3 1: into a uniform register
            return [rs1], [rd] if f3 == 0 else []
        if f7 == 27:  # match
            return [rs1, rs2], [rd]
    elif op == 0x2b:
        sub = f7 & 3
        if f3 in (0, 5):  # vx_wgather, vx_tex
            return [rs1, rs2, rs3], [rd]
        if f3 == 3:  # vx_om_export
            return [rs1, rs2, rs3], []
        if f3 == 6 and sub == 0:  # vx_rt_cb_ret
            return [rs1, rs2 + F, rs3], []
        if f3 == 6 and sub > 1:  # window reads: the rs2 field counts the registers
            bank = F if sub == 2 else 0
            return [rs1], [bank + r for r in range(rd, min(rd + max(rs2 & 15, 1), 32))]
        if f3 == 7 and sub < 2:  # ray trace, wait
            return [rs1, *window] if sub == 0 else [rs1], [rd]
    elif op == 0x5b:
        if f7 >= 4:  # st.async, red.async: rd is the mbarrier; 16 bytes come from a register pair
            return [rs1, rs2, rd] + ([rs2 | 1] if f3 == 4 else []), []
        if f7 == 3:  # cp.async
            return [rs1, rs2, rd] if f3 in (2, 3, 4) else [rs1] if f3 in (5, 6) else [], []
        return ([], []) if f3 == 7 else ([rs1, rs2], [rd])  # fences; mbarriers
    elif op == 0x7b:
        return [rs1, rs2], [rd]
    return None


class Insn:
    """kind: op (pure), load, effect, jump, branch, call, icall, ijump, ret, stop."""
    __slots__ = ("pc", "w", "kind", "rd", "dst", "src", "key", "target", "mark")

    def __init__(self, pc, w):
        self.pc, self.w, self.rd, self.dst, self.target, self.mark = pc, w, None, None, None, None
        op, rd, f3, rs1, rs2, f7 = w & 0x7f, w >> 7 & 31, w >> 12 & 7, w >> 15 & 31, w >> 20 & 31, w >> 25
        self.src, self.kind, key = [], "op", (op, f3)
        if op in (0x37, 0x17):  # lui, auipc
            v = sext(w >> 12, 20) << 12
            self.rd, key = rd, ("const", v + pc if op == 0x17 else v)
        elif op == 0x6f:
            imm = (w >> 31) << 20 | (w >> 12 & 0xff) << 12 | (w >> 20 & 1) << 11 | (w >> 21 & 0x3ff) << 1
            self.target = pc + sext(imm, 21)
            self.kind = "jump" if rd == 0 else "call"
        elif op == 0x67:
            self.src = [rs1]
            self.target = sext(w >> 20, 12)
            self.kind = "icall" if rd else "ret" if rs1 == 1 and self.target == 0 else "ijump"
        elif op == 0x63:
            imm = (w >> 31) << 12 | (w >> 7 & 1) << 11 | (w >> 25 & 0x3f) << 5 | (w >> 8 & 15) << 1
            self.kind, self.src, self.target = "branch", [rs1, rs2], pc + sext(imm, 13)
        elif op in (0x03, 0x07):
            self.kind, self.rd, self.src, key = "load", rd + (F if op == 7 else 0), [rs1], (op, f3, w >> 20)
        elif op in (0x23, 0x27):
            self.kind, self.src, key = "effect", [rs1, rs2 + (F if op == 0x27 else 0)], (op, f3, f7 << 5 | rd)
        elif op in (0x13, 0x1b):
            self.rd, self.src, key = rd, [rs1], (op, f3, w >> 20)
        elif op in (0x33, 0x3b):
            self.rd, self.src, key = rd, [rs1, rs2], (op, f3, f7)
        elif op in (0x43, 0x47, 0x4b, 0x4f):
            self.rd, self.src, key = rd + F, [rs1 + F, rs2 + F, (w >> 27) + F], (op, f3, f7 & 3)
        elif op == 0x53:
            f5 = f7 >> 2
            self.rd = rd + (0 if f5 in (0x14, 0x18, 0x1c) else F)
            self.src = [rs1 + (0 if f5 in (0x1a, 0x1e) else F)]
            if f5 in (0x08, 0x0b, 0x18, 0x1a, 0x1c, 0x1e):
                key = (op, f3, f7, rs2)
            else:
                self.src.append(rs2 + F)
                key = (op, f3, f7)
        elif op == 0x73:
            if f3 == 0:
                self.kind, key = "effect", (op, w >> 7)
            elif f3 in (2, 3) and rs1 == 0:
                self.kind, self.rd, key = "load", rd, (op, w >> 20)
            else:
                self.kind, self.rd, key = "effect", rd, (op, f3, w >> 20) + ((rs1,) if f3 > 3 else ())
                self.src = [] if f3 > 3 else [rs1]
        elif op == 0x0f:
            self.kind, key = "effect", (op, w >> 7)
        elif op == 0x2f:
            self.kind, self.rd, self.src, key = "effect", rd, [rs1, rs2], (op, f3, f7)
            if f7 >> 2 == 5 and f3 in (2, 3):  # amocas reads rd
                self.src.append(rd)
        elif op in (0x0b, 0x2b, 0x5b, 0x7b):
            self.kind, self.rd, self.src = "effect", rd, [rs1, rs2]
            key = (op, f3, f7)
            if op == 0x0b and f7 == 0:
                self.mark = MARKS[f3]
                if f3 != 2 and f3 != 6:
                    self.rd = None
                if f3 == 2:
                    self.src, key = [rs1], key + (rs2,)
                elif f3 == 5:
                    key += (rd,)
                elif f3 == 6:
                    key += (rd == 0,)
                elif f3 == 0 and rs1 == 0:
                    self.kind = "stop"  # no lane is left
                elif f3 in (0, 3):
                    self.src = [rs1]
            else:
                regs = custom(op, f3, f7, rd, rs1, rs2, w >> 27)
                if regs is None:
                    raise Unsupported("instruction 0x%x at 0x%x" % (w, pc))
                self.rd, key = None, key + (rd, rs1, rs2)
                self.src, self.dst = list(regs[0]), [r for r in regs[1] if r]
        else:
            raise Unsupported("instruction 0x%x at 0x%x" % (w, pc))
        if self.rd == 0:
            self.rd = None
        if self.dst is None:
            self.dst = [self.rd] if self.rd else []
        self.key = key


class Elf:
    def __init__(self, path):
        d = open(path, "rb").read()
        if d[:4] != b"\x7fELF" or d[4] != 2:
            raise Unsupported("not a 64-bit ELF file")
        shoff, = struct.unpack_from("<Q", d, 40)
        size, num, _ = struct.unpack_from("<HHH", d, 58)
        sec = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * size) for i in range(num)]
        self.text = [(s[3], d[s[4]:s[4] + s[5]]) for s in sec if s[1] == 1 and s[2] & 4]
        self.funcs = {}
        for s in sec:
            if s[1] != 2:
                continue
            st = sec[s[6]]
            for o in range(s[4], s[4] + s[5], 24):
                name, info, _, shndx, value, sz = struct.unpack_from("<IBBHQQ", d, o)
                if info & 15 == 2 and sz and shndx:
                    e = d.index(b"\0", st[4] + name)
                    self.funcs[value] = (sz, d[st[4] + name:e].decode())

    def body(self, addr):
        size = self.funcs[addr][0]
        for base, data in self.text:
            if base <= addr < base + len(data):
                out, pc = {}, addr
                while pc < addr + size:
                    w, = struct.unpack_from("<I", data + b"\0\0", pc - base)
                    if w & 3 != 3:
                        raise Unsupported("compressed instruction at 0x%x" % pc)
                    out[pc] = Insn(pc, w)
                    pc += 4
                return out
        raise Unsupported("no code at 0x%x" % addr)


class Function:
    def __init__(self, elf, addr, livein):
        self.addr, self.name, self.code = addr, elf.funcs[addr][1], elf.body(addr)
        self.livein = livein
        self.live = self._liveness()

    def succ(self, i):
        if i.kind == "ijump":  # a hand-written slide of nops ends behind the slide wherever it is entered
            n = self.code.get(i.pc + 4)
            return [n.pc] if n and n.w == 0x13 else []
        if i.kind in ("ret", "stop"):
            return []
        if i.kind == "jump":
            return [i.target] if i.target in self.code else []
        nxt = [i.pc + 4] if i.pc + 4 in self.code else []
        return ([i.target] if i.target in self.code else []) + nxt if i.kind == "branch" else nxt

    def usedef(self, i):
        use = bits(i.src) & ~1
        if i.kind in ("call", "icall"):
            return use | (self.livein(i.target) if i.kind == "call" else bits(XARGS + FARGS) | SP), CALLER
        if i.kind == "ret":
            return CALLEE | RETVAL | RA, 0
        if i.kind == "ijump":
            return ALL & ~1, 0
        if i.kind == "jump" and i.target not in self.code:
            return self.livein(i.target) | CALLEE | RA, 0
        return use, bits(i.dst)

    def _liveness(self):
        live, ud = dict.fromkeys(self.code, 0), {pc: self.usedef(i) for pc, i in self.code.items()}
        order, changed = sorted(self.code, reverse=True), True
        while changed:
            changed = False
            for pc in order:
                out = 0
                for s in self.succ(self.code[pc]):
                    out |= live[s]
                use, d = ud[pc]
                v = use | out & ~d
                if v != live[pc]:
                    live[pc], changed = v, True
        return live


class Differ(Exception):
    pass


class Compare:
    """Runs the code behind two copies of a join in step."""

    def __init__(self, fn):
        self.fn, self.ids, self.where = fn, {}, None

    def id(self, key):
        return self.ids.setdefault(key, len(self.ids))

    def const(self, v):
        n = self.id(("const", v))
        self.consts[n] = v
        return n

    def value(self, i, regs, memver):
        a = [regs[r] for r in i.src]
        if i.key[0] == "const":
            return self.const(i.key[1])
        if i.w & 0x707f in (0x13, 0x1b):  # addi, addiw: constants and moves
            imm = sext(i.w >> 20, 12)
            if imm == 0 and i.w & 0x7f == 0x13:
                return a[0]
            if i.src[0] == 0:
                return self.const(imm)
            k = self.consts.get(a[0])
            if k is not None and k and k & 0xfff == 0:
                return self.const(k + imm)
        if i.w & 0x7f == 0x53 and i.w >> 27 == 4 and i.w >> 12 & 7 == 0 and a[0] == a[1]:
            return a[0]  # fmv
        if i.w & 0xfe00707f in (0x33, 0x7033, 0x6033, 0x4033, 0x02000033, 0x3b, 0x0200003b):
            a.sort()
        return self.id((i.key, tuple(a), memver if i.kind == "load" else -1))

    def straight(self, pc, regs):
        """Runs up to the next instruction that decides where the warp goes."""
        effects, memver, n, regs = [], 0, 0, list(regs)
        prefix = None   # a uniform-register prefix (UPFX) changes what the next instruction reads
        while True:
            i = self.fn.code.get(pc)
            if i is None:
                raise Differ("0x%x: runs out of the function" % pc)
            if i.kind == "jump" and i.target in self.fn.code:
                pc = i.target
            elif i.mark or i.kind in ("jump", "branch", "call", "icall", "ijump", "ret", "stop"):
                return i, regs, effects
            elif i.kind == "effect":
                e = (i.key, tuple(regs[r] for r in i.src))
                effects.append((e, pc))
                memver += 1
                prefix = (e, memver) if i.w & 0xfe00007f == 0x0a00000b else None
                for n_dst, k in enumerate(i.dst):
                    regs[k] = self.id(("result", len(effects), e, n_dst))
                pc += 4
            else:
                v = self.value(i, regs, memver)
                if prefix:
                    v = self.id(("prefixed", prefix, i.key, tuple(regs[r] for r in i.src)))
                    prefix = None
                if i.rd:
                    regs[i.rd] = v
                pc += 4
            n += 1
            if n > 100000:
                raise Differ("0x%x: endless loop" % pc)

    def rebase(self, l, r):
        """Forgets how values came about, keeps which of them are equal and the constants."""
        names, out = {}, ([], [])
        for side, regs in zip(out, (l, r)):
            for v in regs:
                if v in self.constid:
                    side.append(("c", self.constid[v]))
                else:
                    side.append(("v", names.setdefault(v, len(names))))
        return tuple(out[0]), tuple(out[1])

    def run(self, p, q):
        self.consts = {}
        start = tuple(("v", r) if r else ("c", 0) for r in range(64))
        todo, seen = [(p, q, start, start)], set()
        while todo:
            p, q, sl, sr = item = todo.pop()
            if item in seen:
                continue
            seen.add(item)
            if len(seen) > 20000:
                raise Differ("0x%x / 0x%x: too many states, not decided" % (p, q))
            self.ids, self.consts = {}, {}

            def load(s):
                out = []
                for k, v in s:
                    out.append(self.const(v) if k == "c" else self.id((k, v)))
                return out
            i, l, el = self.straight(p, load(sl))
            j, r, er = self.straight(q, load(sr))
            for (a, pa), (b, pb) in zip(el, er):
                if a != b:
                    raise Differ("0x%x / 0x%x: different %s" % (pa, pb, "effect"))
            if len(el) != len(er):
                raise Differ("0x%x / 0x%x: %d stores or other effects against %d" % (i.pc, j.pc, len(el), len(er)))
            if i.pc == j.pc:
                bad = [k for k in range(1, 64) if self.fn.live[i.pc] >> k & 1 and l[k] != r[k]]
                if bad:
                    raise Differ("0x%x: %s differ" % (i.pc, " ".join(reg(k) for k in bad)))
                continue
            todo.extend(self.pair(i, j, l, r))

    def pair(self, i, j, l, r):
        at = "0x%x / 0x%x: " % (i.pc, j.pc)
        if i.kind != j.kind or i.mark != j.mark:
            raise Differ(at + "%s against %s" % (i.mark or i.kind, j.mark or j.kind))
        a, b = [l[k] for k in i.src], [r[k] for k in j.src]
        nxt = [(i.pc + 4, j.pc + 4)]
        if i.kind == "branch":
            def norm(n, v):
                f3, t, f = n.w >> 12 & 7, n.target, n.pc + 4
                if f3 & 1:
                    f3, t, f = f3 ^ 1, f, t
                return (f3, tuple(sorted(v)) if f3 == 0 else tuple(v)), t, f
            ca, ta, fa = norm(i, a)
            cb, tb, fb = norm(j, b)
            if ca != cb:
                raise Differ(at + "different branch conditions")
            nxt = [(ta, tb), (fa, fb)]
        elif i.kind in ("ret", "ijump") or i.kind == "jump":
            if i.kind == "jump" and i.target != j.target or a != b:
                raise Differ(at + "different targets")
            live = self.fn.live[i.pc] & self.fn.live[j.pc]
            bad = [k for k in range(1, 64) if live >> k & 1 and l[k] != r[k]]
            if bad:
                raise Differ(at + "%s differ" % " ".join(reg(k) for k in bad))
            return []
        elif i.kind in ("call", "icall"):
            if i.target != j.target or a != b:
                raise Differ(at + "calls of different functions")
            args = self.fn.usedef(i)[0]
            bad = [k for k in range(1, 64) if args >> k & 1 and l[k] != r[k]]
            if bad:
                raise Differ(at + "arguments %s differ" % " ".join(reg(k) for k in bad))
            for k in range(1, 64):
                if CALLER >> k & 1:
                    l[k] = r[k] = self.id(("call", k))
        elif i.kind == "stop":
            return []
        else:
            if i.key != j.key or a != b:
                raise Differ(at + "different operands of %s" % i.mark)
            v = self.id(("mark", i.mark))
            if i.rd:
                l[i.rd] = v
            if j.rd:
                r[j.rd] = v
        self.constid = {n: v for n, v in self.consts.items()}
        sl, sr = self.rebase(l, r)
        return [(x, y, sl, sr) for x, y in nxt]


def reg(k):
    return "x%d" % k if k < 32 else "f%d" % (k - 32)


def joins(fn):
    """split pc -> set of the pcs where it is joined."""
    out, todo, seen, odd = {}, [(fn.addr, ())], set(), set()
    while todo:
        pc, stack = todo.pop()
        if (pc, stack) in seen:
            continue
        seen.add((pc, stack))
        if len(seen) > 2000000:
            raise Unsupported("too many paths in %s" % fn.name)
        i = fn.code[pc]
        if i.mark == "vx_split":
            if pc in stack:  # each round of such a loop opens one more split, without end
                odd.add(pc)
                continue
            stack += (pc,)
        elif i.mark == "vx_join":
            if stack:
                out.setdefault(stack[-1], set()).add(pc)
                stack = stack[:-1]
            else:
                odd.add(pc)
        elif i.kind == "ijump" and not fn.succ(i):
            odd.add(pc)
        todo.extend((s, stack) for s in fn.succ(i))
    return out, odd


def check(path):
    elf = Elf(path)
    live_memo, fns = {}, {}

    def livein(addr):
        if addr not in live_memo:
            live_memo[addr] = bits(XARGS + FARGS) | SP  # also the answer inside a recursion
            if addr in elf.funcs:
                fns[addr] = Function(elf, addr, livein)
                live_memo[addr] = (fns[addr].live[addr] | SP) & ~(CALLEE & ~SP)
        return live_memo[addr]
    found, notes, counts = [], [], [0, 0, 0]
    for addr in sorted(elf.funcs):
        size, name = elf.funcs[addr]
        code = elf.body(addr)
        if not any(i.mark in ("vx_split", "vx_join") for i in code.values()):
            continue
        fn = Function(elf, addr, livein)
        sets, odd = joins(fn)
        for pc in sorted(odd):
            what = {"vx_join": "vx_join without a vx_split",
                    "vx_split": "vx_split in a loop that goes round without its vx_join"}.get(fn.code[pc].mark, "indirect jump")
            notes.append("%s: 0x%x, %s: not checked behind it" % (name, pc, what))
        counts[0] += 1
        counts[1] += len(sets)
        for split, copies in sorted(sets.items()):
            copies = sorted(copies)
            counts[2] += len(copies) > 1
            for other in copies[1:]:
                try:
                    Compare(fn).run(copies[0] + 4, other + 4)
                except Differ as e:
                    found.append((name, split, "joins 0x%x and 0x%x: %s" % (copies[0], other, e)))
    return found, notes, counts


def main(argv):
    verbose = "-v" in argv
    paths = [a for a in argv if a != "-v"]
    rc = 0
    for path in paths:
        try:
            found, notes, n = check(path)
        except Unsupported as e:
            print("%s: CANNOT READ, not checked: %s" % (path, e))
            rc = rc or 2
            continue
        if found:
            rc = 1
        if found or verbose:
            print("%s: %d functions with splits, %d splits, %d with several joins, %d differences" % (path, n[0], n[1], n[2], len(found)))
        for name, pc, what in found:
            print("  %s: split 0x%x, %s" % (name, pc, what))
        for note in notes:
            rc = rc or 2
            print("%s: NOTE, %s" % (path, note))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
