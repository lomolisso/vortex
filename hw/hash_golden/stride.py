#!/usr/bin/env python3
"""Stride test (test 7) shared by gen_masks.py and check_all.py.

Slice level (stride_table, used by the mask search): for every stride (powers of two from 128 B, plus a few odd
strides) and window (1K and 8K lines) that fits in the configured memory, busiest / average over
  home_slice (P*S bins: home partition x label) and reader_label (S bins).
Inside one slice (slice_local_table, check only): sets and DRAM banks are per slice, so they are measured on the
lines of a strided stream that land in one slice: T = 4 x N_set lines of slice (h=0, label=0) and of slice
(h=P-1, label=S-1), busiest / average over N_set sets and over N_bank banks.
Pass rule (multiple-comparison aware): the worst ratio over the n tested strides must not exceed the p95 of the
worst of n independent random placements with the same bin count and number of lines (= the single-placement
quantile 0.95^(1/n)). A perfect random hash passes 95 % of the time. The single-placement p95 x 1.1 is also
reported, for information only (it is too strict when many strides are tested).
"""
import json, os, random

WINDOWS = (1024, 8192)
ODD_STRIDES = [m * 128 for m in (3, 5, 7, 9, 15, 17, 33)] + [3 * 4096, 5 * 4096, 3 * (1 << 17)]
MARGIN = 1.1
_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "random_baseline.json")


def strides(mem_bits, window):
    out = [1 << s for s in range(7, mem_bits) if window * (1 << s) <= (1 << mem_bits)]
    out += [s for s in ODD_STRIDES if window * s <= (1 << mem_bits)]
    return out


def random_p95(bins, window, trials=400):
    """p95 of busiest/average for uniform random placement (seeded, cached in random_baseline.json)."""
    try:
        with open(_BASE) as f:
            cache = json.load(f)
    except FileNotFoundError:
        cache = {}
    key = f"{bins}_{window}"
    if key not in cache:
        rnd = random.Random(bins * 100003 + window)
        vals = []
        for _ in range(trials):
            cnt = [0] * bins
            for _ in range(window):
                cnt[rnd.randrange(bins)] += 1
            vals.append(max(cnt) / (window / bins))
        vals.sort()
        cache[key] = round(vals[int(0.95 * trials)], 4)
        with open(_BASE, "w") as f:
            json.dump(cache, f, indent=1, sort_keys=True)
    return cache[key]


def random_dist(bins, window, trials=3000):
    """Sorted busiest/average ratios of `trials` uniform random placements (seeded, cached)."""
    try:
        with open(_BASE) as f:
            cache = json.load(f)
    except FileNotFoundError:
        cache = {}
    key = f"dist_{bins}_{window}_{trials}"
    if key not in cache:
        rnd = random.Random(bins * 7919 + window)
        vals = []
        for _ in range(trials):
            cnt = [0] * bins
            for _ in range(window):
                cnt[rnd.randrange(bins)] += 1
            vals.append(round(max(cnt) / (window / bins), 4))
        vals.sort()
        try:
            with open(_BASE) as f:
                cache = json.load(f)
        except FileNotFoundError:
            cache = {}
        cache[key] = vals
        with open(_BASE, "w") as f:
            json.dump(cache, f, sort_keys=True)
    return cache[key]


def limit(bins, window, n):
    """p95 of the worst of n random placements."""
    d = random_dist(bins, window)
    q = 0.95 ** (1.0 / max(1, n))
    return d[min(len(d) - 1, int(q * len(d)))]


def metrics_of(H):
    c = H.cfg
    return {"home_slice": c.P * c.S, "reader_label": c.S}


def keys(H, pa):
    h, r = H.home(pa), H.ring(pa)
    lab = H.place(h, r)["label"]
    return {"home_slice": (h, lab), "reader_label": lab}


def slice_local_table(H, max_scan_factor=8):
    """Per-slice set and bank balance under strides. Returns {(metric, slice): (worst, stride, limit, n_strides)}."""
    c = H.cfg
    T = 4 * c.N_set
    targets = [(0, 0), (c.P - 1, c.S - 1)]
    out = {}
    for tgt in targets:
        worst = {"set": (0.0, None), "bank": (0.0, None)}
        n_ok = 0
        for st in strides(c.mem_bits, 1) :
            if st * T * c.P * c.S > (1 << c.mem_bits) * max_scan_factor:
                continue
            got, i, lim = [], 0, T * c.P * c.S * max_scan_factor
            while len(got) < T and i < lim and i * st < (1 << c.mem_bits):
                pa = i * st
                h = H.home(pa)
                if h == tgt[0] and H.place(h, H.ring(pa))["label"] == tgt[1]:
                    got.append(H.lc(pa))
                i += 1
            if len(got) < T:
                continue
            n_ok += 1
            for m, fn, bins in (("set", H.l2set, c.N_set), ("bank", lambda lc: H.dram(lc)[2], c.N_bank)):
                d = {}
                for lc in got:
                    k = fn(lc)
                    d[k] = d.get(k, 0) + 1
                rr = max(d.values()) / (T / bins)
                if rr > worst[m][0]:
                    worst[m] = (rr, st)
        for m, bins in (("set", c.N_set), ("bank", c.N_bank)):
            out[(m, tgt)] = (round(worst[m][0], 3), worst[m][1], round(limit(bins, T, n_ok), 3), n_ok,
                             round(MARGIN * random_p95(bins, T), 3))
    return out


def stride_table(H):
    """{(metric, window): (worst_ratio, worst_stride, limit)} and the normalised score max(worst / limit)."""
    c = H.cfg
    bins = metrics_of(H)
    res, score = {}, 0.0
    for w in WINDOWS:
        worst = {m: (0.0, None) for m in bins}
        for st in strides(c.mem_bits, w):
            cnt = {m: {} for m in bins}
            for i in range(w):
                ks = keys(H, i * st)
                for m in bins:
                    d = cnt[m]
                    d[ks[m]] = d.get(ks[m], 0) + 1
            for m in bins:
                rr = max(cnt[m].values()) / (w / bins[m])
                if rr > worst[m][0]:
                    worst[m] = (rr, st)
        n = len(strides(c.mem_bits, w))
        for m in bins:
            lim = limit(bins[m], w, n)
            res[(m, w)] = (round(worst[m][0], 3), worst[m][1], round(lim, 3), n, round(MARGIN * random_p95(bins[m], w), 3))
            score = max(score, worst[m][0] / lim)
    return res, round(score, 4)


def h100_reference(mem_bits=37):
    """Worst busiest/average over the H100's 94 home slices on the same power-of-two and odd streams."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference"))
    import h100_hash as H1
    out = {}
    for w in WINDOWS:
        worst = (0.0, None)
        for st in strides(mem_bits, w):
            d = {}
            for i in range(w):
                pa = i * st
                k = (H1.home(pa), H1.ring_r(pa))
                d[k] = d.get(k, 0) + 1
            rr = max(d.values()) / (w / 94)
            if rr > worst[0]:
                worst = (rr, st)
        out[w] = (round(worst[0], 3), worst[1], round(limit(94, w, len(strides(mem_bits, w))), 3))
    return out
