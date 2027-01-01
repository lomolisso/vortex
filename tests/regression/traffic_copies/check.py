#!/usr/bin/env python3
"""check.py COUNTERS LOG: launch 2 less launch 1 of the counters' file against the HAND lines that the
program printed. At the SM port, the L2, the DRAM and between the SMs nothing else may have moved."""
import sys

counted, hand = {}, {}
for line in open(sys.argv[1]):
    kind, *v = line.rstrip("\n").split("\t")
    if kind == "count" and v[0] in ("1", "2"):
        key = (v[2], v[3], v[5])
        counted[key] = counted.get(key, 0) + (1 if v[0] == "2" else -1) * int(v[7])
for line in open(sys.argv[2], errors="replace"):
    if line.startswith("HAND "):
        _, *key, value = line.split()
        hand[tuple(key)] = int(value)

bad = len(hand) != 12
if bad:
    print(f"{len(hand)} hand counts of 12")
for key in sorted(set(hand) | {k for k in counted if k[0] in ("sm_port", "l2", "dram", "sm2sm")}):
    got, want = counted.get(key, 0), hand.get(key, 0)
    bad |= got != want
    if key in hand or got:
        print(f"{' '.join(key):24} counted {got:>8} by hand {want:>8}{'' if got == want else '  WRONG'}")
print("FAILED!" if bad else f"{len(hand)} counters as counted by hand")
sys.exit(1 if bad else 0)
