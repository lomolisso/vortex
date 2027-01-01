#!/usr/bin/env python3
"""Tables of the traffic counters of the memory levels (TRAFFIC_STATS file of RTL or SimX).

  traffic_stats.py RUN                 one line per level, client and class
  traffic_stats.py RUN --launches      the same for each launch
  traffic_stats.py RUN --units         one line per unit
  traffic_stats.py SIMX RTL            both models side by side; every line outside the limits is
                                       marked, the first level that differs is named, exit code 1

docs/traffic_counters.md says what counts at each level. `bytes` covers the launches and the
write-back of the caches after them, `after` is the part of the write-back. `rate` is in bytes per
SM cycle over the middle of the launch with the most bytes: from 30 % to 80 % of them.
"""
import argparse
import sys
from collections import OrderedDict

# From the SM outwards. A level that a build has no counters for is "not built", never 0.
LEVELS = OrderedDict([
    ("sm_mem", "SM memory port"), ("l1", "L1"), ("sm_port", "SM port"), ("sm2sm", "SM to SM"),
    ("partlink", "partition link"), ("l2", "L2"), ("dram", "DRAM"),
])
CLASSES = ("read", "write", "atomic", "other")


class Cell:
    def __init__(self):
        self.accesses = self.bytes = self.wire = self.other = self.after = 0
        self.homed = False
        self.rate = self.cycles = self.halves = None


class Run:
    def __init__(self, path):
        self.shape, self.levels, self.launch = OrderedDict(), [], OrderedDict()
        self.counts, self.rates, self.slices, self.shadow = [], [], [], []
        self.channels = {}   # DRAM channel -> [bytes read, bytes written], whole sectors
        with open(path) as f:
            for line in f:
                kind, *v = line.rstrip("\n").split("\t")
                if kind == "shape":
                    self.shape[v[0]] = int(v[1])
                elif kind == "level":
                    self.levels.append(v[0])
                elif kind == "launch":
                    self.launch[int(v[0])] = int(v[1])
                elif kind == "count":
                    self.counts.append((int(v[0]), *v[1:6], *map(int, v[6:9]), v[9]))
                elif kind == "rate":
                    self.rates.append((int(v[0]), *v[1:4], int(v[4]), float(v[5]), float(v[6]), (float(v[7]), float(v[8]))))
                elif kind == "slice":
                    self.slices.append((int(v[0]), v[1], v[2], int(v[3]), float(v[4])))
                elif kind == "channel":
                    self.channels.setdefault(int(v[2]), [0, 0])[v[3] != "read"] += int(v[4])
                elif kind == "shadow":
                    self.shadow.append(tuple(map(int, v)))
                else:
                    sys.exit(f"{path}: unknown row '{kind}'")
        if not self.levels or not self.launch:
            sys.exit(f"{path}: no launch was counted")
        for level in self.levels:
            if level not in LEVELS:
                sys.exit(f"{path}: unknown level '{level}'")

    def cells(self, launch=None, units=False):
        """(level, client, class[, unit]) -> Cell, over all launches or one of them."""
        out = {}
        for n, phase, level, client, unit, cls, accesses, size, wire, other in self.counts:
            if launch is not None and n != launch:
                continue
            c = out.setdefault((level, client, cls) + ((unit,) if units else ()), Cell())
            c.accesses += accesses
            c.bytes += size
            c.wire += wire
            if phase == "after":
                c.after += size
            if other != "-":
                c.homed = True
                c.other += int(other)
        if not units:
            best = {}
            for n, level, client, cls, size, cycles, rate, halves in self.rates:
                key = (level, client, cls)
                if (launch is None or n == launch) and size > best.get(key, 0):
                    best[key] = size
                    out[key].rate, out[key].cycles, out[key].halves = rate, cycles, halves
        return OrderedDict(sorted(out.items(), key=lambda kv: order(kv[0])))

    def spread(self, level):
        """Busiest slice over the average, of the launch with the most bytes."""
        rows = [(avg, busiest) for _, phase, l, busiest, avg in self.slices if l == level and phase == "run"]
        return max(rows)[1] / max(rows)[0] if rows else None


def order(key):
    return (list(LEVELS).index(key[0]), key[1], CLASSES.index(key[2]), key[3:])


def table(head, rows, left):
    rows = [head] + [[str(x) for x in r] for r in rows]
    width = [max(len(r[i]) for r in rows) for i in range(len(head))]
    for r in rows:
        print("  ".join(x.ljust(w) if i < left else x.rjust(w) for i, (x, w) in enumerate(zip(r, width))).rstrip())


def show(run, launch, units):
    rows = []
    cells = run.cells(launch, units)
    for level, label in LEVELS.items():
        if level not in run.levels:
            rows.append([label, "not built"] + [""] * (9 + units))
        for key, c in cells.items():
            if key[0] == level:
                rows.append([label, *key[1:], c.accesses, c.bytes, c.after, c.wire,
                             f"{100 * c.other / c.bytes:.1f} %" if c.homed and c.bytes else "-",
                             "-" if c.rate is None else f"{c.rate:.2f}",
                             "-" if c.cycles is None else f"{c.cycles:.0f}", ""][:10 + units])
    head = ["level", "client", "class"] + ["unit"] * units
    table(head + ["accesses", "bytes", "after", "wire", "other part.", "rate", "over cycles"],
          [r[:10 + units] for r in rows], len(head))
    for level in ("sm_port", "l2", "dram"):
        s = run.spread(level)
        if s is not None:
            print(f"{LEVELS[level]}: busiest slice {s:.2f} times the average")


def show_shadow(run, launch):
    """What a copy of the other partitions' lines in the own L2 would have saved (SimX only)."""
    parts = sorted({r[1] for r in run.shadow})
    if not parts:
        return
    print("\nreads of other partitions' lines, had the own L2 kept them (SimX only)")
    rows = []
    for p in parts:
        t = [sum(c) for c in zip(*(r[2:] for r in run.shadow if r[1] == p and launch in (None, r[0])))]
        rows.append([f"partition {p}", *t[:4], f"{100 * t[3] / t[1]:.1f} %" if t and t[1] else "-", t[5], t[7]])
    table(["", "reads", "bytes", "hits", "bytes saved", "", "on read-only lines", "on lines written later"], rows, 1)


def off(a, b):
    """Difference in percent of the larger one."""
    return 0.0 if a == b else 100.0 * abs(a - b) / max(abs(a), abs(b))


def compare(a, b, bytes_limit=1.0, rate_limit=5.0, min_cycles=512, polls=()):
    """Rows of both runs side by side, and the levels outside the limits from the SM outwards.
    A stream of less than a tenth of the bytes of the run's largest one runs beside it for a short
    while and has no steady rate of its own: its bytes are compared, its rate is only shown.
    `polls`: (level, client) whose accesses repeat until something else is done, only shown."""
    ca, cb = a.cells(), b.cells()
    large = min(max([c.bytes for c in cells.values()] or [0]) for cells in (ca, cb)) / 10
    rows, bad = [], []
    for key in sorted(set(ca) | set(cb), key=order):
        level, client, cls = key
        if level not in a.levels or level not in b.levels:
            rows.append([LEVELS[level], client, cls] + ["-"] * 6 + ["NOT COMPARED: one model has no counters here"])
            bad.append(level)
            continue
        x, y = ca.get(key, Cell()), cb.get(key, Cell())
        # fences and flushes carry no bytes: their number is what can differ
        d = off(x.accesses, y.accesses) if cls == "other" else off(x.bytes, y.bytes)
        marks = ["BYTES"] if d > bytes_limit and cls != "other" else []
        rate = "-"
        if x.rate is not None and y.rate is not None:
            if min(x.cycles, y.cycles) < min_cycles:
                rate = "short"
            else:
                rate = f"{off(x.rate, y.rate):.1f} %"
                if off(x.rate, y.rate) > rate_limit and min(x.bytes, y.bytes) >= large:
                    marks.append("RATE")
        if key[:2] in polls:
            marks = ["polls"]
        elif marks:
            bad.append(level)
        rows.append([LEVELS[level], client, cls, x.bytes, y.bytes, f"{d:.2f} %",
                     *("-" if c.rate is None else f"{c.rate:.2f}" for c in (x, y)), rate, " ".join(marks)])
    return rows, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="FILE")
    ap.add_argument("--launches", action="store_true")
    ap.add_argument("--units", action="store_true")
    ap.add_argument("--bytes-limit", type=float, default=1.0, metavar="PERCENT")
    ap.add_argument("--rate-limit", type=float, default=5.0, metavar="PERCENT")
    ap.add_argument("--min-cycles", type=float, default=512, metavar="N", help="a shorter window has no steady rate")
    args = ap.parse_args()
    runs = [Run(p) for p in args.runs]
    if len(runs) == 1:
        run = runs[0]
        for n in (run.launch if args.launches else [None]):
            if n is not None:
                print(f"launch {n}: {run.launch[n]} cycles")
            show(run, n, args.units)
        show_shadow(run, None)
        print(f"{len(run.launch)} launches, {sum(run.launch.values())} cycles")
        return 0
    if len(runs) != 2:
        ap.error("one file, or one of each model")
    a, b = runs
    if a.shape != b.shape:
        sys.exit("not compared: the runs are of different designs: "
                 + ", ".join(k for k in a.shape if a.shape[k] != b.shape.get(k)))
    rows, bad = compare(a, b, args.bytes_limit, args.rate_limit, args.min_cycles)
    table(["level", "client", "class", "bytes 1", "bytes 2", "diff", "rate 1", "rate 2", "diff", ""], rows, 3)
    for n in sorted(set(a.launch) | set(b.launch)):
        x, y = a.launch.get(n), b.launch.get(n)
        print(f"launch {n}: {x} and {y} cycles" + (f", {off(x, y):.1f} % apart" if x and y else ""))
    if a.launch.keys() != b.launch.keys():
        print("the runs have different numbers of launches")
        return 1
    if bad:
        print(f"first level outside the limits: {LEVELS[bad[0]]}")
        return 1
    print("all levels within the limits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
