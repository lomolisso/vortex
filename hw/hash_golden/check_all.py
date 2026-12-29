#!/usr/bin/env python3
"""Runs every check on every preset (or the presets named on the command line) and writes results.txt.

  H  bit-exact equivalence with the H100's own functions (reference/h100_hash.py) where the generalization claims it
  1  (partition, label, Lc) unique among home lines, and dense
  2  exact balance: partition, home slice, MP, set (per slice), DRAM bank (per slice), directory set (per slice)
  3  the 4 lines of a quad share home, slice, directory set and key
  4  home fixed per 4 KiB block; each partition gets exactly 1/P (from test 2)
  5  a far copy is at the same label with the same Lc and set
  6  rank rule and triangular rule
  7  stride test: slice level (frozen table, recomputed) and inside one slice (sets, banks); H100 reference
Usage: python3 -I check_all.py [preset ...]
"""
import os, sys, random, collections, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference"))
import vortex_hash as V
import stride as ST

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.txt")


def region_bytes(cfg):
    need = max(cfg.N_set, cfg.R_l * cfg.N_bank, 8 * cfg.N_dir)          # Lc values per slice for exact balance
    chunks = max(1, need >> cfg.k)
    return max(chunks << cfg.c, 64 << 20)


def check_h100_equivalence(lines):
    import h100_hash as H1
    H = V.load("h100")
    rnd = random.Random(7)
    n = 50000
    bad = collections.Counter()
    for _ in range(n):
        pa = rnd.randrange(0, 0x1745770000) & ~0x7f
        lc1 = H1.local_line(pa)
        d1 = H1.dram(pa)
        bad["home"] += H.home(pa) != H1.home(pa)
        bad["dram(row,col,bank) of the H100 Lc"] += H.dram(lc1) != (d1["row"], d1["col"], d1["bank"])
        bad["directory set of the H100 Lc"] += H.dir_set(lc1) != H1.dir_set(pa)
        bad["inner set (set mod 64) of the H100 Lc"] += (H.l2set(lc1) & 63) != (H1.set_hu(pa) & 63)
        bad["directory key"] += H.dir_key(pa) != H1.quad_key(pa)
    lines.append(f"H   equivalence with reference/h100_hash.py on {n} random framebuffer lines (0 = identical):")
    for k in ("home", "dram(row,col,bank) of the H100 Lc", "directory set of the H100 Lc",
              "inner set (set mod 64) of the H100 Lc", "directory key"):
        lines.append(f"      {k:42s} mismatches {bad[k]}")
    lines.append(f"      local bits of the h100 preset: PA{H.m.local_bits} (H100 b bits: PA[7, 9, 16])")
    lines.append("      not compared (different by design): ring slot (mod 47 vs mod 64), label, Lc numbering, superfamily (mod 5 vs 4)")
    return sum(bad.values()) == 0 and H.m.local_bits == [7, 9, 16]


def check_preset(name):
    H = V.load(name)
    c = H.cfg
    L = [f"=== preset {name}: {c.key()}  (S={c.S}, chunk 2^{c.c} B, k={c.k} local bits PA{H.m.local_bits}, g={H.m.g})"]
    ok = True
    R = region_bytes(c)
    bases = sorted({0, ((1 << c.mem_bits) // 2) & ~(R - 1), ((1 << c.mem_bits) - R) & ~(R - 1)})
    t1 = t2 = True
    rep2 = None
    for base in bases:
        lcs = collections.defaultdict(set)
        cnt = {k: collections.Counter() for k in ("part", "slice", "mp", "set", "bank", "dir")}
        nlines = R >> 7
        for i in range(nlines):
            pa = base + (i << 7)
            h, r = H.home(pa), H.ring(pa)
            p = H.place(h, r)
            lc = H.lc(pa)
            key = (h, p["label"])
            if lc in lcs[key]:
                t1 = False
            lcs[key].add(lc)
            cnt["part"][h] += 1
            cnt["slice"][key] += 1
            cnt["mp"][(h, p["mp"])] += 1
            cnt["set"][(key, H.l2set(lc))] += 1
            cnt["bank"][(key, H.dram(lc)[2])] += 1
            cnt["dir"][(key, H.dir_set(lc))] += 1
        # density: each slice's Lc values form one contiguous range
        for key, s in lcs.items():
            if max(s) - min(s) + 1 != len(s):
                t1 = False
        exp = {"part": c.P, "slice": c.P * c.S, "mp": c.P * c.M, "set": c.P * c.S * c.N_set,
               "bank": c.P * c.S * c.N_bank, "dir": c.P * c.S * c.N_dir}
        rep = []
        for k, cn in cnt.items():
            v = list(cn.values())
            exact = len(v) == exp[k] and min(v) == max(v)
            t2 &= exact
            rep.append(f"{k} {len(v)}/{exp[k]} bins, lines/bin {min(v)}..{max(v)}")
        rep2 = rep
        L.append(f"  region {R >> 20} MiB at PA 0x{base:x}: " + "; ".join(rep))
    L.append(f"1   unique + dense Lc per (partition, label) over {len(bases)} regions: {'PASS' if t1 else 'FAIL'}")
    L.append(f"2   exact balance (partition, home slice, MP, set/slice, bank/slice, dir set/slice): {'PASS' if t2 else 'FAIL'}")
    rnd = random.Random(11)
    t3 = all(len({(H.home(q + o), H.place(H.home(q + o), H.ring(q + o))["label"], H.dir_set(H.lc(q + o)),
                   H.dir_key(q + o)) for o in (0, 128, 512, 640)}) == 1
             for q in (rnd.randrange(0, 1 << c.mem_bits) & ~0x3ff for _ in range(20000)))
    L.append(f"3   20000 random quads share home, label, directory set and key: {'PASS' if t3 else 'FAIL'}")
    t4 = all(len({H.home(b + (j << 7)) for j in range(32)}) == 1
             for b in (rnd.randrange(0, 1 << c.mem_bits) & ~0xfff for _ in range(5000)))
    L.append(f"4   home fixed in 5000 random 4 KiB blocks: {'PASS' if t4 else 'FAIL'}; 1/P split: see test 2 'part'")
    t5 = True
    for _ in range(5000):
        pa = rnd.randrange(0, 1 << c.mem_bits) & ~0x7f
        h = H.home(pa)
        a = H.all(pa)
        for rd in range(c.P):
            if rd != h:
                fc = H.far_copy(pa, rd)
                t5 &= (fc["label"], fc["lc"], fc["set"]) == (a["label"], a["lc"], a["set"])
    L.append(f"5   far copy at the same label, Lc and set (5000 lines x {c.P - 1} reader partitions): {'PASS' if t5 else 'FAIL'}")
    t6 = V.rank_rule(c, H.m) and V.triangular_rule(c, H.m)
    L.append(f"6   rank rule and triangular rule: {'PASS' if t6 else 'FAIL'}")
    tab, score = ST.stride_table(H)
    L.append(f"7a  stride test, slice level (score = max worst/limit = {score}; pass if <= 1): {'PASS' if score <= 1 else 'FAIL'}")
    for (m, w), (worst, st, lim, n, old) in sorted(tab.items()):
        L.append(f"      {m:13s} window {w:5d}: worst {worst:6.3f} at stride {st} B; limit {lim} (p95 of worst of {n} random); 1.1 x single p95 = {old}")
    loc = ST.slice_local_table(H)
    t7b = all(v[0] <= v[2] for v in loc.values())
    L.append(f"7b  stride test inside one slice, {4 * c.N_set} lines per stride: {'PASS' if t7b else 'FAIL'}")
    for (m, tgt), (worst, st, lim, n, old) in sorted(loc.items()):
        L.append(f"      {m:5s} slice {tgt}: worst {worst:6.3f} at stride {st} B; limit {lim} (p95 of worst of {n} random); 1.1 x single p95 = {old}")
    ok = t1 and t2 and t3 and t4 and t5 and t6 and score <= 1 and t7b
    return name, ok, L


def main(argv):
    try:
        os.nice(10)
    except OSError:
        pass
    names = argv or list(V.PRESETS)
    out = ["vortex-hash-golden: results of check_all.py", ""]
    with mp.get_context("fork").Pool(min(len(names) + 1, 32)) as pool:
        jobs = [pool.apply_async(check_preset, (n,)) for n in names]
        href = pool.apply_async(ST.h100_reference)
        h_lines = []
        h_ok = check_h100_equivalence(h_lines)
        res = [j.get() for j in jobs]
        ref = href.get()
    out += h_lines + [f"    -> {'PASS' if h_ok else 'FAIL'}", ""]
    out.append("H100 reference stride test (94 home slices, same streams): " +
               "; ".join(f"window {w}: worst {v[0]} at stride {v[1]} B (limit {v[2]})" for w, v in ref.items()))
    out.append("")
    allok = h_ok
    for name, ok, L in res:
        out += L + [f"  -> preset {name}: {'ALL PASS' if ok else 'FAIL'}", ""]
        allok &= ok
    out.append(f"OVERALL: {'ALL PASS' if allok else 'FAIL'}")
    with open(OUT, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
