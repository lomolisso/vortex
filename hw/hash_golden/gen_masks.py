#!/usr/bin/env python3
"""Seeded mask and ring-step search; writes the frozen mask_table.json.

For each configuration:
  1. Take the H100's masks where the configuration needs no more terms than the H100 has.
  2. If it needs more (P > 2, M > 8, L > 8, N_set > 256, N_dir > 512, N_bank > 32), generate N_CAND candidate sets
     from a fixed seed. Every candidate passes the rank rule and the triangular rule.
  3. Score with the stride test (stride.py: slice level 7a and in-slice sets/banks 7b); pick the ring step g (odd)
     and the candidate with the lowest score (the 64-candidate mask scan uses 7a only, the final g scan uses both).
     Score = max over metrics and windows of worst / limit (stride.py: p95 of the worst of n random placements); pass if <= 1.
Usage: python3 -I gen_masks.py [preset ...]   (default: all presets; keeps entries of other configs in the table)
       python3 -I gen_masks.py --config P M L N_set N_dir N_bank R_l mem_bits   (one extra configuration)
Runs at most 32 worker processes under nice 10.
"""
import json, os, random, sys, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vortex_hash as V
import stride as ST

SEED = 20261115
N_CAND = 64
WORKERS = min(32, os.cpu_count() or 4)


def rand_mask(rnd, lo, hi, must=None, avoid=()):
    m = 0 if must is None else (1 << must)
    for b in range(lo, hi):
        if b not in avoid and rnd.random() < 0.5:
            m |= 1 << b
    return m


def candidate(cfg, idx):
    """Candidate idx (0 = H100 masks plus the first generated set)."""
    rnd = random.Random(SEED * 1000 + idx)
    top = cfg.mem_bits
    home, pol = ([V.HOME_H100], [1]) if cfg.lp >= 1 else ([], [])
    A, B = list(V.A_H100[:cfg.lm]), list(V.B_H100[:cfg.ll])
    # extra slice terms and home masks, kept only if they satisfy the rank rule
    while len(A) < cfg.lm:
        m = rand_mask(rnd, 8, top, avoid=V.QUAD_BITS)
        if V.gf2_rank([V.restrict(x, cfg.chunk_hashed) for x in home + A + B + [m]]) == len(home + A + B) + 1:
            A.append(m)
    while len(B) < cfg.ll:
        m = rand_mask(rnd, 8, top, avoid=V.QUAD_BITS)
        if V.gf2_rank([V.restrict(x, cfg.chunk_hashed) for x in home + A + B + [m]]) == len(home + A + B) + 1:
            B.append(m)
    while len(home) < cfg.lp:
        m = rand_mask(rnd, 12, top, must=12)            # lowest bit 12: home fixed per 4 KiB
        if V.gf2_rank([V.restrict(x, cfg.chunk_hashed) for x in home + A + B + [m]]) == len(home + A + B) + 1:
            home.append(m)
            pol.append(0)
    fsf = V.log2(cfg.N_set) - 6 if cfg.N_set >= 64 else 0
    SF = list(V.SF_H100[:fsf])
    while len(SF) < fsf:                                # superfamily bit q: only R bits > q
        SF.append(rand_mask(rnd, len(SF) + 1, V.XR_BITS))
    nd = V.log2(cfg.N_dir)
    nbits = max(17, cfg.mem_bits - 10)                  # n = Lc >> 3 spans about mem_bits - 10 bits
    DN, DP = list(V.DN_H100[:nd]), list(V.DP_H100[:nd])
    while len(DN) < nd:                                 # directory bit k: own bit k plus n bits > k
        kk = len(DN)
        DN.append(rand_mask(rnd, kk + 1, nbits, must=kk))
        DP.append(rnd.randrange(2))
    nb = V.log2(cfg.N_bank)
    rowbits = max(13, cfg.mem_bits - LINEROW(cfg))
    HB = list(V.HB_H100[:nb])
    while len(HB) < nb:
        HB.append(rand_mask(rnd, 0, rowbits) or 1)
    local = V.choose_local_bits(cfg, home, A, B)
    return V.Masks(home, pol, A, B, SF, DN, DP, HB, 1, local)


def LINEROW(cfg):
    return 7 + V.log2(cfg.R_l) + V.log2(cfg.N_bank)


def needs_generation(cfg):
    return cfg.lp > 1 or cfg.lm > 3 or cfg.ll > 3 or cfg.N_set > 256 or cfg.N_dir > 512 or cfg.N_bank > 32


def _score(args):
    cfg_d, masks_d, g, with_local = args
    cfg = V.Config(**cfg_d)
    m = V.Masks.from_json(masks_d)
    m.g = g
    H = V.Hash(cfg, m)
    tab, score = ST.stride_table(H)
    out = {f"{k[0]}@{k[1]}": v for k, v in tab.items()}
    if with_local:                                     # in-slice set/bank test (test 7b) also decides
        for (mt, tgt), v in ST.slice_local_table(H).items():
            out[f"{mt}@slice{tgt[0]}_{tgt[1]}"] = v
            score = max(score, v[0] / v[2])
    return round(score, 4), g, masks_d, out


def g_values(cfg):
    return [g for g in range(1, cfg.S, 2)][:32] if cfg.S > 1 else [1]


def search(cfg, pool):
    cfg_d = cfg.as_dict()
    base = candidate(cfg, 0)
    # step 1: choose g on candidate 0
    jobs = [(cfg_d, base.to_json(), g, not needs_generation(cfg)) for g in g_values(cfg)]
    res = sorted(pool.map(_score, jobs), key=lambda x: (x[0], x[1]))
    best_g = res[0][1]
    log = {"g_scan_candidate0": [(r[1], r[0]) for r in sorted(res, key=lambda x: x[1])]}
    if needs_generation(cfg):
        # step 2: masks with the best g
        cands = [candidate(cfg, i) for i in range(N_CAND)]
        jobs = [(cfg_d, c.to_json(), best_g, False) for c in cands]
        res2 = sorted(pool.map(_score, jobs), key=lambda x: x[0])
        log["mask_scan_scores"] = sorted(r[0] for r in res2)
        # step 3: re-scan g for the best 4 candidates
        jobs = [(cfg_d, r[2], g, True) for r in res2[:4] for g in g_values(cfg)]
        res = sorted(pool.map(_score, jobs), key=lambda x: (x[0], x[1]))
    score, g, masks_d, tab = res[0]
    masks_d = dict(masks_d)
    masks_d["g"] = g
    masks_d["meta"] = {"seed": SEED, "n_candidates": N_CAND if needs_generation(cfg) else 1, "score": score,
                       "pass": score <= 1.0}
    return {"config": cfg_d, "masks": masks_d, "stride_table": tab, "search_log": log}


def main(argv):
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        with open(V.TABLE) as f:
            table = json.load(f)
    except FileNotFoundError:
        table = {}
    if argv[:1] == ["--config"]:
        P, M, L, ns, nd, nb, rl, mb = map(int, argv[1:9])
        cfgs = [V.Config(f"custom_P{P}_M{M}_L{L}", P, M, L, ns, nd, nb, rl, mb)]
    else:
        cfgs = [V.PRESETS[n] for n in (argv or list(V.PRESETS))]
    for cfg in cfgs:                                   # random baselines first (cached; avoids concurrent writes)
        for w in ST.WINDOWS:
            for bins in (cfg.P * cfg.S, cfg.S, 94):
                ST.random_p95(bins, w); ST.random_dist(bins, w)
        for bins in (cfg.N_set, cfg.N_bank):
            ST.random_p95(bins, 4 * cfg.N_set); ST.random_dist(bins, 4 * cfg.N_set)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for cfg in cfgs:
            ent = search(cfg, pool)
            table[cfg.key()] = ent
            with open(V.TABLE, "w") as f:
                json.dump(table, f, indent=1, sort_keys=True)
            print(f"{cfg.name:8s} {cfg.key()}: g={ent['masks']['g']} score={ent['masks']['meta']['score']} "
                  f"pass={ent['masks']['meta']['pass']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
