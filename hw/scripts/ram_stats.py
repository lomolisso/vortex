#!/usr/bin/env python3
"""Tables of the use counters of the memories (RAM_STATS file of RTL or SimX).

  ram_stats.py RUN              one line per kind of memory
  ram_stats.py RUN --units      also one line per memory
  ram_stats.py RUN --banks      also one line per bank
  ram_stats.py RUN --tsv        one line per bank, tab separated, nothing else
  ram_stats.py RTL SIMX         both runs side by side, with every kind that differs by
                                more than --limit percent marked

A bank is a logical bank; hw/syn/sram/ram_table.py turns its shape into macros.
`enabled` counts the cycles in which an access starts, `idle` the others, reset excluded.
A memory with an asynchronous read (latency 0) has no read access to count: its reads are
shown as `-` and only its writes enable it. `both` counts the cycles with a read and a
write: fine with two ports, but what a one-port macro (1RW) cannot do. The same holds for a model that does not say.
"""
import argparse
import re
import sys
from collections import OrderedDict

FIELDS = ("name bank banks words width mask_bits ports latency interval store "
          "cycles reads writes enabled wbits both").split()
NUMBERS = set(FIELDS) - {"name", "ports", "store"}

# RTL instance path (without `.stats` and VX_ram's own bank) -> the kind, unit and bank SimX
# gives the same memory. {gc} is the cluster, {gs} the socket, both counted over the GPU as
# SimX does. The bank is an expression of the groups; none keeps the bank inside VX_ram.
# The first match counts. A new memory with a SimX side needs its line here.
CORE = r"\.g_sockets\[\d+\]\.socket\.g_cores\[(?P<k>\d+)\]\.core\."
AT_CORE = "cluster{gc}-socket{gs}-core{k}"
CACHE = r"g_cache_wrap\[(?P<n>\d+)\]\.cache_wrap\.g_cache\.cache\.g_banks\[(?P<b>\d+)\]\.bank\."
L2 = r"\.cluster\.l2cache\.g_cache\.cache\.g_banks\[(?P<b>\d+)\]\.bank\."
TAGS = r"cache_tags\.tag_store$"
DATA = r"cache_data\.g_data_slice\[(?P<w>\d+)\]\.(?:g_\w+\.)?data_store$"
RULES = [(re.compile(p), *rest) for p, *rest in [
    (CORE + r"issue\.g_slices\[(?P<i>\d+)\]\.issue_slice\.operands\.g_collectors\[(?P<c>\d+)\]"
     r"\.opc_unit\.g_gpr_rams\[(?P<b>\d+)\]\.gpr_ram$", "register file", AT_CORE + "-operand{i}-opc{c}", "b"),
    (r"\.socket\.(?P<kind>icache|dcache)\." + CACHE + TAGS,
     "{kind} tags", "cluster{gc}-socket{gs}-{kind}{n}-bank{b}", None),
    (r"\.socket\.(?P<kind>icache|dcache)\." + CACHE + DATA,
     "{kind} data", "cluster{gc}-socket{gs}-{kind}{n}-bank{b}", "w"),
    (L2 + TAGS, "l2cache tags", "cluster{gc}-l2cache-bank{b}", None),
    (L2 + DATA, "l2cache data", "cluster{gc}-l2cache-bank{b}", "w"),
    (CORE + r".*\.g_bank\[(?P<b>\d+)\]\.g_tm\[(?P<m>\d+)\]\.tag_ram$", "l1 tags", AT_CORE, "b * (m_max + 1) + m"),
    (CORE + r".*\.g_bank\[(?P<b>\d+)\]\.g_vm\[(?P<m>\d+)\]\.valid_ram$", "l1 valid", AT_CORE, "b * (m_max + 1) + m"),
    (CORE + r".*\.g_banks\[(?P<b>\d+)\]\.bank_ram$", "sm array", AT_CORE, "b"),
    (CORE + r".*\.g_abufs\[(?P<b>\d+)\]\..*storage_ram$", "tensor buffer A", AT_CORE, "b"),
    (CORE + r".*bbuf\..*storage_ram$", "tensor buffer B", AT_CORE, None),
]]


def index(path, name):
    m = re.search(name + r"\[(\d+)\]", path)
    return int(m[1]) if m else 0


def rename(rows):
    """Gives each row its kind, unit and bank; the kind of a memory without a rule is its path without indices."""
    clusters = 1 + max(index(r["name"], "g_clusters") for r in rows)
    cpcs = 1 + max(index(r["name"], "g_cpcs") for r in rows)
    found, last = [], {}
    for r in rows:
        name = r["name"]
        if name.startswith("@"):
            r["kind"], _, r["unit"] = name[1:].partition("/")
            continue
        path = re.sub(r"\.stats$", "", name)
        path = re.sub(r"\.g_banks\[\d+\]$", "", path)   # inside VX_ram; the bank is a column
        for pattern, kind, unit, bank in RULES:
            m = pattern.search(path)
            if m:
                g = {k: int(v) if v.isdigit() else v for k, v in m.groupdict().items()}
                g["gc"] = index(path, "g_partitions") * clusters + index(path, "g_clusters")
                g["gs"] = index(path, "g_sockets") * cpcs + index(path, "g_cpcs")
                r["kind"], r["unit"] = kind.format(**g), unit.format(**g)
                last[r["kind"]] = max(last.get(r["kind"], 0), g.get("m", 0))
                if bank:
                    found.append((r, bank, g))
                break
        else:
            kind = re.sub(r"\[\d+\]", "", path)
            parts = [p for p in kind.split(".") if not p.startswith("g_")]
            r["kind"], r["unit"] = ".".join(parts[-2:]), path
    for r, bank, g in found:
        r["bank"] = eval(bank, {"m_max": last[r["kind"]]}, g)
    sizes = {}
    for r, _, _ in found:
        key = (r["kind"], r["unit"])
        sizes[key] = max(sizes.get(key, 0), r["bank"] + 1)
    for r, _, _ in found:
        r["banks"] = sizes[r["kind"], r["unit"]]


def load(path):
    lines = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            values = line.rstrip("\n").split("\t")
            if len(values) != len(FIELDS):
                sys.exit(f"{path}:{number}: {len(values)} fields instead of {len(FIELDS)}")
            row = dict(zip(FIELDS, values))
            for k in NUMBERS:
                row[k] = int(row[k])
            if row["latency"] == 0:
                row["reads"], row["both"], row["enabled"] = None, None, row["writes"]
            lines.append(row)
    if not lines:
        sys.exit(f"{path}: no memory in it")
    rename(lines)
    rows = OrderedDict()
    for row in lines:
        key = (row["kind"], row["unit"], row["bank"])
        if key in rows:      # the program opened the device again
            old = rows[key]
            for k in ("cycles", "reads", "writes", "enabled", "wbits", "both"):
                row[k] = None if row[k] is None else row[k] + old[k]
        rows[key] = row
    return list(rows.values())


def total(rows, key):
    values = [r[key] for r in rows]
    return None if None in values else sum(values)


def group(rows, *keys):
    out = OrderedDict()
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def shape(rows):
    shapes = {"{words}x{width}/{mask_bits} {ports} L{latency} I{interval} {store}".format(**r) for r in rows}
    return shapes.pop() if len(shapes) == 1 else f"{len(shapes)} shapes"


def counts(rows):
    cycles, enabled = total(rows, "cycles"), total(rows, "enabled")
    return [total(rows, "reads"), total(rows, "writes"), enabled, cycles - enabled,
            f"{100 * enabled / cycles:.1f}" if cycles else "-", total(rows, "wbits") // 8, total(rows, "both")]


def show(header, lines, left):
    text = [[("-" if v is None else f"{v:,}" if isinstance(v, int) else str(v)) for v in l] for l in lines]
    widths = [max(len(l[i]) for l in [header] + text) for i in range(len(header))]
    for l in [header] + text:
        print("  ".join(v.ljust(w) if i < left else v.rjust(w)
                        for i, (v, w) in enumerate(zip(l, widths))).rstrip())
    print()


COUNTS = ["reads", "writes", "enabled", "idle", "use %", "bytes written", "both"]


def table(rows, units, banks):
    print(f"cycles after reset: {max(r['cycles'] for r in rows):,}\n")
    show(["kind", "words x bits / mask, ports", "banks"] + COUNTS,
         [[k, shape(g), len(g)] + counts(g) for (k,), g in group(rows, "kind").items()], 2)
    if units:
        show(["kind", "memory", "banks"] + COUNTS,
             [[k, u, len(g)] + counts(g) for (k, u), g in group(rows, "kind", "unit").items()], 2)
    if banks:
        show(["kind", "memory", "bank"] + COUNTS,
             [[r["kind"], r["unit"], r["bank"]] + counts([r]) for r in rows], 2)


def compare(rtl, simx, limit):
    a, b = group(rtl, "kind"), group(simx, "kind")
    lines, bad = [], 0
    for key in [k for k in a if k in b] + [k for k in b if k not in a]:
        for name in ("reads", "writes", "enabled", "wbits", "both"):
            x = total(a[key], name) if key in a else None
            y = total(b[key], name)
            if x is None and y is None:
                continue
            if x is None or y is None:
                note = "only one model counts it"
            else:
                off = 100 * (y - x) / x if x else (0 if y == x else float("inf"))
                note = f"{off:+.1f}"
                if abs(off) > limit:
                    note += " <"
                    bad += 1
            lines.append([key[0], name, x, y, note])
    print(f"cycles: RTL {max(r['cycles'] for r in rtl):,}, SimX {max(r['cycles'] for r in simx):,}\n")
    show(["kind", "count", "RTL", "SimX", "SimX - RTL, %"], lines, 2)
    print(f"{bad} counts differ by more than {limit:g} %")
    rest = [k[0] for k in a if k not in b]
    if rest:
        print("not compared, SimX has no such memory:", ", ".join(rest))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="RUN")
    ap.add_argument("--units", action="store_true")
    ap.add_argument("--banks", action="store_true")
    ap.add_argument("--tsv", action="store_true")
    ap.add_argument("--limit", type=float, default=5)
    args = ap.parse_args()
    runs = [load(p) for p in args.runs]
    if len(runs) == 2:
        compare(runs[0], runs[1], args.limit)
    elif len(runs) != 1:
        ap.error("one run or two")
    elif args.tsv:
        print("\t".join(["kind", "memory", "bank", "banks", "words", "width", "mask_bits", "ports", "latency",
                         "interval", "store", "reads", "writes", "enabled", "idle", "bytes", "both"]))
        for r in runs[0]:
            c = counts([r])
            print("\t".join("-" if v is None else str(v) for v in
                  [r[k] for k in ["kind", "unit"] + FIELDS[1:10]] + c[:4] + c[5:]))
    else:
        table(runs[0], args.units, args.banks)


if __name__ == "__main__":
    main()
