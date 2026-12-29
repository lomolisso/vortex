#!/usr/bin/env python3
"""Golden test vectors for RTL / SimX: vectors/<preset>.csv.gz, one row per PA with every output of the chain.

Rows per preset: 50,000 random line addresses over the whole memory, the first 4,096 lines (contiguous), and
256 lines for each power-of-two stride from 128 B that fits in memory. Columns: see HEADER.
Usage: python3 -I make_vectors.py [preset ...]
"""
import gzip, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vortex_hash as V

HEADER = ["pa", "home", "ring", "mp", "lap", "pos", "label", "ltc", "link", "lc", "set", "dir_set", "dir_key",
          "dram_row", "dram_col", "dram_bank"]
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vectors")


def addrs(cfg):
    rnd = random.Random(20261115)
    top = 1 << cfg.mem_bits
    out = [rnd.randrange(0, top) & ~0x7f for _ in range(50000)]
    out += [i << 7 for i in range(4096)]
    for s in range(7, cfg.mem_bits):
        out += [i << s for i in range(256) if (i << s) < top]
    return out


def main(argv):
    os.makedirs(DIR, exist_ok=True)
    for name in (argv or list(V.PRESETS)):
        H = V.load(name)
        path = os.path.join(DIR, f"{name}.csv.gz")
        with gzip.open(path, "wt") as f:
            f.write("# " + H.cfg.key() + f" g={H.m.g} local_bits={H.m.local_bits}\n")
            f.write(",".join(HEADER) + "\n")
            n = 0
            for pa in addrs(H.cfg):
                a = H.all(pa)
                f.write(",".join(str(a[k]) for k in HEADER) + "\n")
                n += 1
        print(f"{name}: {n} rows -> {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
