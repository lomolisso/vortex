#!/usr/bin/env python3
"""Lists the instructions that a machine pass moves over a warp-control instruction.

Reads the output of clang -mllvm -print-after-all on stdin. A block is cut into segments at
every vx_split, vx_join, vx_pred, vx_tmc, vx_wspawn and vx_barrier; when a pass keeps the
order of these in a block but an opcode leaves one segment and appears in another, it has
crossed them. Also counts the joins that a pass adds (a duplicated join).

  clang++ ... -mllvm -print-after-all 2>&1 >/dev/null | join_passes.py NAME
Output, one line each: NAME, function, pass, block, opcode, count, marks crossed, direction.
"""
import collections
import re
import sys

HEAD = re.compile(r"\*\*\* IR Dump After (.*?) \(([^)]*)\)")
MF = re.compile(r"^# Machine code for function (.*?):")
SLOT = re.compile(r"^(?:\d+B)?\t")  # slot index, printed between numbering and allocation
BB = re.compile(r"^bb\.(\d+)")
OP = re.compile(r"^(?:[^\"]*? = )?((?:[a-z][\w-]* )*)([A-Z][A-Za-z_0-9]*)\b")
ASM = re.compile(r'INLINEASM(?:_BR)? &"((?:[^"\\]|\\.)*)"')
KIND = {"0": "tmc", "1": "wspawn", "2": "split", "3": "join", "4": "bar", "5": "pred", "6": "bar"}
SKIP = {"CFI_INSTRUCTION", "DBG_VALUE", "KILL", "IMPLICIT_DEF", "PHI", "LIFETIME_START", "LIFETIME_END"}


def parse(line):
    """(mark or None, opcode)"""
    m = ASM.search(line)
    if m:
        t = m.group(1)
        c = re.search(r"\.insn r (?:\$\d+|\$\{\d+[^}]*\}|11|0x0?b), ([0-7]), 0,", t)
        if c and re.search(r"\[imm\], 11\b|\.insn r (?:11|0x0?b),", line):
            return KIND.get(c.group(1)), "asm"
        return None, "asm:" + t[:50]
    m = OP.match(line)
    if not m:
        return None, None
    op = m.group(2)
    if op.startswith("VX_"):
        k = op[3:].lower().replace("_n", "")
        if k in ("split", "join", "pred", "tmc", "wspawn", "bar"):
            return k, op
    return None, None if op in SKIP else op


def dumps(f):
    """(pass, function, {block: (marks, [Counter per segment])})"""
    name, fn, blocks, cur = None, None, {}, None
    for line in f:
        m = HEAD.search(line)
        if m:
            if fn:
                yield name, fn, blocks
            name, fn, blocks, cur = m.group(2), None, {}, None
            continue
        m = MF.match(line)
        if m:
            if fn:
                yield name, fn, blocks
            fn, blocks, cur = m.group(1), {}, None
            continue
        if line.startswith("# End machine code"):
            if fn:
                yield name, fn, blocks
            fn, blocks, cur = None, {}, None
            continue
        if fn is None:
            continue
        line = SLOT.sub("", line)
        m = BB.match(line)
        if m:
            cur = blocks[int(m.group(1))] = ([], [collections.Counter()])
            continue
        if cur is None or not line.startswith("  "):
            continue
        mark, op = parse(line.strip())
        if mark:
            cur[0].append(mark)
            cur[1].append(collections.Counter())
        elif op and op != "successors" and op != "liveins":
            cur[1][-1][op] += 1


def main():
    app, last, total = sys.argv[1], {}, 0
    for name, fn, blocks in dumps(sys.stdin):
        old = last.get(fn)
        last[fn] = blocks
        if old is None:
            continue
        j0, j1 = (sum(b[0].count("join") for b in x.values()) for x in (old, blocks))
        if j1 != j0:
            print("%s\t%s\t%s\t-\tvx_join\t%d -> %d\tjoins\t-" % (app, fn, name, j0, j1))
        for n, (marks, segs) in blocks.items():
            if not marks or n not in old or old[n][0] != marks:
                continue
            a = old[n][1]
            for op in set().union(*a, *segs):
                d = [y[op] - x[op] for x, y in zip(a, segs)]
                gone = [k for k, v in enumerate(d) if v < 0 for _ in range(-v)]
                come = [k for k, v in enumerate(d) if v > 0 for _ in range(v)]
                moves = collections.Counter()
                for g, c in zip(gone, come):
                    moves[(",".join(marks[min(g, c):max(g, c)]), "down" if c > g else "up")] += 1
                for (over, way), cnt in sorted(moves.items()):
                    total += cnt
                    print("%s\t%s\t%s\tbb.%d\t%s\t%d\t%s\t%s" % (app, fn, name, n, op, cnt, over, way))
    print("%s\t-\tTOTAL\t-\t-\t%d\t-\t-" % (app, total))


main()
