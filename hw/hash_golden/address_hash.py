#!/usr/bin/env python3
"""Reference model of the address functions (docs/address_hashing.md), written from their rules, not
from sw/common/vx_hash.h or hw/rtl/hash. Prints test vectors for hw/unittest/hash:

  place <home kind> <slice kind> <partitions> <MPs> <slices per MP> <line> <home> <slice> <place>
  none  <home kind> <slice kind> <partitions> <MPs> <slices per MP>
  l1    <kind> <set bits> <line> <set>
  l2    <kind> <lane and set bits> <line> <index>
  bank  <kind> <row> <bank flips>
"""
import argparse
import random

LINE = 7        # 128-byte lines
ADDRESS = 48
HASHED = 30     # line address bits in value 1
M32 = 0xffffffff

# The H100's parity masks over the byte address and its odd step per block of lines
H100_MP = (0xa45551100, 0x5fdef2400, 0x1b12264800)
H100_SLICE = (0x1ae4f92800, 0x13ca4f4000, 0x1d1fbda400)
H100_HOME = (0x1cbd6ab000, 0x1f0ac7000, 0x1ac333000)
H100_STEP = (1, 1, 3, 3, 7, 7, 27)
H100_BANK = (0xe2e, 0x1e7d, 0x1c8f, 0x1919, 0xa3a)


def parity(x):
    return bin(x).count('1') & 1


def log2(x):
    return x.bit_length() - 1


def independent(vectors):
    basis = []
    for v in vectors:
        for b in basis:
            v = min(v, v ^ b)
        if v == 0:
            return False
        basis.append(v)
    return True


def columns(lp, lm, ls, home_lsb, seed):
    """Value 1: the slice and partition bits (slice lowest) that each line address bit flips."""
    n = lp + ls

    def holds(col, lsb, width):
        field = [(c >> lsb) & ((1 << width) - 1) for c in col]
        if width == 1:
            return any(field[-2:])
        return independent(field[-width:])

    for attempt in range(64):
        rnd = (((seed << 6) + attempt + 1) * 0x9e3779b1) & M32
        col = []
        for i in range(HASHED):
            rnd ^= (rnd << 13) & M32
            rnd ^= rnd >> 17
            rnd ^= (rnd << 5) & M32
            both = lp > 0 and i + 1 >= home_lsb + lp
            fields = []
            if ls and i + 1 >= ls and not (ls == 1 and both):
                fields.append((0, ls))
            if lm > 1 and i + 1 >= lm:
                fields.append((0, lm))
            if lp > 1 and both:
                fields.append((ls, lp))
            if both:
                fields.append((0, n))
            for k in range(1 << n):
                c = ((rnd >> 16) ^ k) & ((1 << n) - 1)
                if i < ls:
                    c = (1 << i) | (0 if i < lm else c & ((1 << lm) - 1))
                elif i < home_lsb:
                    c &= (1 << ls) - 1
                elif i < home_lsb + lp:
                    c = (c & ((1 << ls) - 1)) | (1 << (ls + i - home_lsb))
                if all(holds(col + [c], lsb, width) for lsb, width in fields):
                    col.append(c)
                    break
            else:
                break
        if len(col) == HASHED:
            return col
    return None


class Tree:
    def __init__(self, home_kind, slice_kind, partitions, mps, slices, granule, seed):
        self.home_kind, self.slice_kind = home_kind, slice_kind
        self.lp, self.lm = log2(partitions), log2(mps)
        self.ls = self.lm + log2(slices)
        n = self.lp + self.ls
        self.valid = True
        if 1 in (home_kind, slice_kind):
            self.col = columns(self.lp, self.lm, self.ls, max(granule, self.ls), seed)
            self.valid = self.col is not None
        self.home_lsb = self.ls if home_kind == 0 else max(granule, self.ls)
        self.step_lsb = max(10, n + 2)
        self.own = list(range(self.ls)) + [self.home_lsb + i for i in range(self.lp)]
        if 2 in (home_kind, slice_kind):
            # the lowest address bits that alone reach every home and slice
            masks = [self.linear(1 << i) for i in range(self.step_lsb if slice_kind == 2 else HASHED)]
            self.own, kept = [], []
            for i, m in enumerate(masks):
                if independent(kept + [m]):
                    kept.append(m)
                    self.own.append(i)
            self.valid = self.valid and len(self.own) == n

    def linear(self, line):
        """{home, slice} without the constant and integer parts of value 2."""
        def rule():
            r = 0
            for i, c in enumerate(self.col):
                r ^= c if (line >> i) & 1 else 0
            return r

        def h100(masks, count):
            return sum(parity((line << LINE) & m) << i for i, m in enumerate(masks[:count]))

        s = line if self.slice_kind == 0 else rule() if self.slice_kind == 1 else \
            h100(H100_MP, self.lm) | h100(H100_SLICE, self.ls - self.lm) << self.lm
        h = line >> self.ls if self.home_kind == 0 else rule() >> self.ls if self.home_kind == 1 else \
            h100(H100_HOME, self.lp)
        return (h & ((1 << self.lp) - 1)) << self.ls | s & ((1 << self.ls) - 1)

    def place(self, line):
        both = self.linear(line)
        home, part = both >> self.ls, both & ((1 << self.ls) - 1)
        if self.home_kind == 2 and self.lp:
            home ^= 1
        if self.slice_kind == 2:
            part = (part + (line >> self.step_lsb) * H100_STEP[self.ls]) % (1 << self.ls)
            part ^= (home << self.lm) & ((1 << self.ls) - 1)
        kept = [(line >> i) & 1 for i in range(ADDRESS - LINE) if i not in self.own]
        local = sum(b << i for i, b in enumerate(kept))
        return home, part, (local << self.lp | home) << self.ls | part


def digits(line, bits):
    while line:
        yield line & ((1 << bits) - 1)
        line >>= bits


def set_index(kind, bits, line, residue):
    if bits == 0:
        return 0
    if kind == 0:
        return line & ((1 << bits) - 1)
    if kind == 2:
        return sum(digits(line, bits)) & ((1 << bits) - 1)
    if residue:
        poly = (0, 3, 7, 0xb, 0x13, 0x25, 0x43, 0x83, 0x11d, 0x211, 0x409, 0x805, 0x1053)[bits]
        for i in range(line.bit_length() - 1, bits - 1, -1):
            if (line >> i) & 1:
                line ^= poly << (i - bits)
        return line
    r = 0
    for d in digits(line, bits):
        r ^= d
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True, help='VX_CFG_HASH_SEED')
    ap.add_argument('--granule', type=int, required=True, help='VX_CFG_HASH_GRANULE in bytes')
    ap.add_argument('--lines', type=int, default=64)
    args = ap.parse_args()
    rnd = random.Random(1)
    line = lambda: rnd.getrandbits(rnd.choice((12, 20, 30, ADDRESS - LINE)))

    for home_kind in range(3):
        for slice_kind in range(3):
            for shape in range(64):
                p, m, l = 1 << (shape >> 4), 1 << ((shape >> 2) & 3), 1 << (shape & 3)
                t = Tree(home_kind, slice_kind, p, m, l, log2(args.granule) - LINE, args.seed)
                if not t.valid:
                    print('none', home_kind, slice_kind, p, m, l)
                    continue
                for _ in range(args.lines):
                    x = line()
                    home, part, place = t.place(x)
                    print('place', home_kind, slice_kind, p, m, l, '%x %x %x %x' % (x, home, part, place))
    for kind in range(3):
        for bits in range(13):
            for _ in range(args.lines):
                x = line()
                print('l1', kind, bits, '%x %x' % (x, set_index(kind, bits, x, False)))
                print('l2', kind, bits, '%x %x' % (x, set_index(kind, bits, x, True)))
        for _ in range(args.lines):
            row = rnd.getrandbits(25)
            flips = sum(parity(row & m) << i for i, m in enumerate(H100_BANK)) if kind == 2 else \
                set_index(1, 5, row, False) if kind == 1 else 0
            print('bank', kind, '%x %x' % (row, flips))


if __name__ == '__main__':
    main()
