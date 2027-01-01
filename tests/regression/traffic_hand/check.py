#!/usr/bin/env python3
"""check.py COUNTERS LOG: launch 2 less launch 1 of the counters' file against the HAND lines that
the program printed. Reads the rows itself, not through hw/scripts/traffic_stats.py. Without the
crossbars a cache of each cluster stands before the L2, and the counts of the L2 and the DRAM are not
compared."""
import sys

counted, xbar = {}, False
for line in open(sys.argv[1]):
    kind, *v = line.rstrip("\n").split("\t")
    xbar = xbar or (kind == "shape" and v[:2] == ["NOC_XBAR_ENABLED", "1"])
    if kind == "count" and v[0] in ("1", "2"):   # both parts, the launch and its write-back
        for field, value in (("bytes", v[7]), ("wire", v[8])):
            key = (v[2], v[3], v[5], field)
            counted[key] = counted.get(key, 0) + (1 if v[0] == "2" else -1) * int(value)

hand = [line.split()[1:] for line in open(sys.argv[2], errors="replace") if line.startswith("HAND ")]
named = {(level, cls) for level, _, cls, _, _ in hand if level != "sm_mem"}
skip = () if xbar else ("l2", "dram")
bad = skipped = 0
for *key, value in hand:
    got = counted.get(tuple(key), 0)
    if key[0] in skip:
        skipped += 1
        print(f"{' '.join(key):28} NOT COMPARED: no crossbars, a cache of the cluster stands before the L2")
        continue
    bad += got != int(value)
    print(f"{' '.join(key):28} counted {got:>8} by hand {value:>8}{'' if got == int(value) else '  WRONG'}")
# a class that the program does not use at one of these levels
for (level, client, cls, field), got in sorted(counted.items()):
    if field == "bytes" and got and level in ("sm_port", "l2", "dram", "sm2sm") and level not in skip and (level, cls) not in named:
        bad += 1
        print(f"{level} {client} {cls}: {got} bytes that nobody asked for  WRONG")
if len(hand) != 13:
    bad += 1
    print(f"{len(hand)} hand counts of 13")
print("FAILED!" if bad else f"{len(hand) - skipped} counters as counted by hand, {skipped} not compared")
sys.exit(1 if bad else 0)
