#!/usr/bin/env python3
"""Golden reference: generalized H100-style L2 address hash for power-of-two configurations (no dead slices).

Chain (every function reads only the outputs of the previous steps):
  PA -> home partition h -> ring slot r -> (MP, lap, position, label, LTC, fabric link) -> local number Lc
     -> L2 set, directory set + key, DRAM row / column / bank.

Tier of each rule ([M] = the H100's measured rule kept as is, [A] = our design choice; see README.txt):
  home parity masks, slice-term masks, set/directory/bank masks: the H100's masks [M] where the configuration needs
  no more terms than the H100 has; extra masks are generated [A] and frozen in mask_table.json.
  ring = integer sum with an odd step g, mod S [A form of the H100's mod-47 ring]; label rule [A]; Lc construction [A].
Standard library only. Python 3.8+.
"""
import json, os

# ------------------------------------------------------------------------------------------- H100 constants (doc 09)
HOME_H100 = 0x1cbd6ab000                                  # home parity; H100 polarity: h = 1 ^ par(PA & mask)
A_H100 = (0xa45551100, 0x5fdef2400, 0x1b12264800)          # in-lap terms T1, T2, T4
B_H100 = (0x1ae4f92800, 0x13ca4f4000, 0x1d1fbda400)        # lap terms T6, T12, T24
SF_H100 = (0xad7c, 0x6320)                                 # superfamily masks m over XR (R bits 0..17)
H3 = (0x3bb0, 0x1ab28, 0x10c0c)                            # inner-high masks over XR
K3 = (0x1151b8, 0x1872ec, 0x190480)                        # inner-low masks over XR | j << 18
XR_BITS = 18
DN_H100 = (0x18601, 0x1a202, 0x7804, 0x6808, 0x2a10, 0x12620, 0xa440, 0x3c80, 0xf00)   # directory masks over n
DP_H100 = (1, 1, 0, 1, 1, 1, 1, 1, 1)                      # directory bit XORs Lc bit 2 (= PA16 on the H100)
HB_H100 = (0xe2e, 0x1e7d, 0x1c8f, 0x1919, 0xa3a)           # DRAM bank masks over row bits
QUAD_MASK = ~0x2ff                                         # directory key: clears PA bits 0-7 and 9
LINE_BITS = 7                                              # 128-B lines
QUAD_BITS = (7, 9)                                         # never hashed into home or slice


def par(x):
    return bin(x).count("1") & 1


def log2(x):
    assert x > 0 and x & (x - 1) == 0, f"{x} is not a power of two"
    return x.bit_length() - 1


# ------------------------------------------------------------------------------------------------ configuration
class Config:
    """P partitions x M MPs x L slices per MP; all powers of two. mem_bits = physical address width of the memory."""

    def __init__(self, name, P, M, L, N_set, N_dir, N_bank, R_l, mem_bits, n_ltc=2, dir_ways=8):
        self.name, self.P, self.M, self.L = name, P, M, L
        self.N_set, self.N_dir, self.N_bank, self.R_l = N_set, N_dir, N_bank, R_l
        self.mem_bits, self.n_ltc, self.dir_ways = mem_bits, n_ltc, dir_ways
        self.S = M * L
        self.lp, self.lm, self.ll = log2(P), log2(M), log2(L)
        self.lps = self.lp + self.lm + self.ll                       # log2(P*S)
        self.c = max(17, 9 + self.lps)                               # chunk = 2^c bytes
        self.k = (self.c - LINE_BITS) - self.lps                     # local bits per chunk
        self.chunk_hashed = [8] + list(range(10, self.c))            # chunk line bits without the quad bits
        for v in (N_set, N_dir, N_bank, R_l, n_ltc):
            log2(v)
        assert n_ltc <= L
        assert self.c <= mem_bits, "memory smaller than one chunk"

    def as_dict(self):
        return {k: getattr(self, k) for k in ("name", "P", "M", "L", "N_set", "N_dir", "N_bank", "R_l", "mem_bits",
                                              "n_ltc", "dir_ways")}

    def key(self):
        return f"P{self.P}_M{self.M}_L{self.L}_set{self.N_set}_dir{self.N_dir}_bank{self.N_bank}_row{self.R_l}_mem{self.mem_bits}"


PRESETS = {
    # h100: the H100's organisation with power-of-two counts (2 x 8 MPs x 8 slices, 256 sets, 512 dir sets, 32 banks)
    "h100": Config("h100", 2, 8, 8, 256, 512, 32, 8, 37),
    "small": Config("small", 1, 2, 2, 64, 64, 16, 8, 32),
    "mid": Config("mid", 2, 4, 4, 128, 256, 16, 8, 34),
    "p4": Config("p4", 4, 8, 4, 256, 512, 32, 8, 37),
    "p8": Config("p8", 8, 8, 4, 256, 512, 32, 8, 37),
    # the Vortex plan's presets (knob_abstractions.md, 2026-11-15): sets from 455.76 KiB per SM x SPS, directory
    # sets = slice lines / 8 (1 entry per line), 32 banks, 8-line rows, memory = pow2_ceil(93.09 GiB x SMs / 132)
    "pocket_h100": Config("pocket_h100", 2, 2, 8, 256, 512, 32, 8, 35),
    "nano_h100": Config("nano_h100", 2, 1, 8, 256, 512, 32, 8, 34),
    "micro": Config("micro", 2, 1, 4, 64, 128, 32, 8, 32),       # structure only: 64 sets (proposal §5)
}


# ------------------------------------------------------------------------------------------------------- masks
class Masks:
    def __init__(self, home, home_pol, A, B, SF, DN, DP, HB, g, local_bits, meta=None):
        self.home, self.home_pol, self.A, self.B = list(home), list(home_pol), list(A), list(B)
        self.SF, self.DN, self.DP, self.HB = list(SF), list(DN), list(DP), list(HB)
        self.g, self.local_bits, self.meta = g, list(local_bits), meta or {}

    def to_json(self):
        h = lambda v: [hex(x) for x in v]
        return dict(home=h(self.home), home_pol=self.home_pol, A=h(self.A), B=h(self.B), SF=h(self.SF),
                    DN=h(self.DN), DP=self.DP, HB=h(self.HB), g=self.g, local_bits=self.local_bits, meta=self.meta)

    @staticmethod
    def from_json(d):
        x = lambda v: [int(s, 16) for s in v]
        return Masks(x(d["home"]), d["home_pol"], x(d["A"]), x(d["B"]), x(d["SF"]), x(d["DN"]), d["DP"], x(d["HB"]),
                     d["g"], d["local_bits"], d.get("meta"))


def gf2_rank(vectors):
    """Rank over GF(2) of a list of ints (bit vectors)."""
    rows, r = [v for v in vectors if v], 0
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [v ^ piv if (v >> top) & 1 else v for v in rows if v is not piv]
        rows = [v for v in rows if v]
        r += 1
    return r


def restrict(mask, bits):
    """Bit vector of mask restricted to the listed PA bits (bit i of the result = PA bit bits[i])."""
    return sum(((mask >> b) & 1) << i for i, b in enumerate(bits))


def rank_rule(cfg, masks):
    """Home and slice-term masks, restricted to the chunk's hashed bits, are linearly independent."""
    vec = [restrict(m, cfg.chunk_hashed) for m in masks.home + masks.A + masks.B]
    return gf2_rank(vec) == len(vec)


def choose_local_bits(cfg, home, A, B):
    """PA7, PA9 plus the highest chunk hashed bits that complete the rank on the chunk's line bits (PA 7 .. c-1)."""
    bits = list(range(LINE_BITS, cfg.c))
    base = [restrict(m, bits) for m in home + A + B]
    local = list(QUAD_BITS)
    cur = base + [restrict(1 << b, bits) for b in local]
    assert gf2_rank(cur) == len(cur)
    for b in sorted(cfg.chunk_hashed, reverse=True):
        if len(local) == cfg.k:
            break
        cand = cur + [restrict(1 << b, bits)]
        if gf2_rank(cand) == len(cand):
            local.append(b)
            cur = cand
    assert len(local) == cfg.k and gf2_rank(cur) == cfg.c - LINE_BITS
    return list(QUAD_BITS) + sorted(local[2:])


def triangular_rule(cfg, masks):
    """Each set / directory / bank field bit = its own bit XOR bits that are solved before it (upper-triangular)."""
    ok = True
    for q, m in enumerate(masks.SF):                 # superfamily bit q may use only R bits > q (inside the field)
        ok &= (m & ((1 << (q + 1)) - 1)) == 0
    for kk, m in enumerate(masks.DN):                # directory bit k: own n bit k plus only n bits > k
        ok &= (m & ((1 << (kk + 1)) - 1)) == (1 << kk)
    # H3 uses only R bits (not j), K3 uses R and j (not b), HB uses only row bits: true by construction of the code.
    return bool(ok)


# ------------------------------------------------------------------------------------------------------ the chain
class Hash:
    def __init__(self, cfg, masks):
        self.cfg, self.m = cfg, masks
        assert len(masks.home) == cfg.lp and len(masks.A) == cfg.lm and len(masks.B) == cfg.ll
        assert len(masks.SF) == max(0, log2(cfg.N_set) - 6) if cfg.N_set >= 64 else len(masks.SF) == 0
        assert len(masks.DN) == log2(cfg.N_dir) == len(masks.DP)
        assert len(masks.HB) == log2(cfg.N_bank)
        assert masks.g % 2 == 1, "the ring step must be odd"
        assert rank_rule(cfg, masks), "rank rule violated"
        assert triangular_rule(cfg, masks), "triangular rule violated"
        assert masks.local_bits[:2] == list(QUAD_BITS) and len(masks.local_bits) == cfg.k

    # 1. home partition
    def home(self, pa):
        h = 0
        for i, mk in enumerate(self.m.home):
            h |= (par(pa & mk) ^ self.m.home_pol[i]) << i
        return h

    # 2. ring slot
    def ring(self, pa):
        c = self.cfg
        a = 0
        for i, mk in enumerate(self.m.A):
            a |= par(pa & mk) << i
        u = 0
        for i, mk in enumerate(self.m.B):
            u |= par(pa & mk) << i
        return (self.m.g * (pa >> c.c) + a + c.M * u) % c.S

    # 3. MP, lap, position, label, LTC, fabric link
    def place(self, h, r):
        c = self.cfg
        mp, lap = r % c.M, r // c.M
        pos = lap ^ (h % c.L)
        label = mp + c.M * pos
        ltc = pos & (c.n_ltc - 1)
        link = mp + c.M * (pos & ~(c.L >> 1)) if c.L >= 2 else mp     # pairs labels whose positions differ in the top bit
        return dict(mp=mp, lap=lap, pos=pos, label=label, ltc=ltc, link=link)

    # 4. local number
    def lc(self, pa):
        loc = 0
        for i, b in enumerate(self.m.local_bits):
            loc |= ((pa >> b) & 1) << i
        return ((pa >> self.cfg.c) << self.cfg.k) | loc

    # 5. L2 set (reads Lc only)
    def l2set(self, lc):
        c = self.cfg
        n, b = lc >> 3, lc & 7
        R, j = n >> 3, n & 7
        XR = R & ((1 << XR_BITS) - 1)
        h3 = sum(par(XR & H3[q]) << q for q in range(3))
        k3 = sum(par((XR | (j << XR_BITS)) & K3[q]) << q for q in range(3))
        inner = ((j ^ h3) << 3) | (b ^ k3)
        if c.N_set < 64:
            return inner & (c.N_set - 1)
        F = c.N_set // 64
        m = sum(par(XR & mk) << q for q, mk in enumerate(self.m.SF))
        return 64 * ((R ^ m) & (F - 1)) + inner

    # 6. far-copy directory (home slice): set and key
    def dir_set(self, lc):
        n, b2 = lc >> 3, (lc >> 2) & 1
        return sum((par(n & mk) ^ (self.m.DP[kk] & b2)) << kk for kk, mk in enumerate(self.m.DN))

    @staticmethod
    def dir_key(pa):
        return pa & QUAD_MASK

    # 7. DRAM row / column / bank (reads Lc only)
    def dram(self, lc):
        c = self.cfg
        lr, nb = log2(c.R_l), log2(c.N_bank)
        row = lc >> (lr + nb)
        bit = lambda i: (lc >> i) & 1
        if lr >= 1:
            col_bits = [0] + list(range(nb + 1, nb + lr))
            own = list(range(1, nb + 1))
        else:
            col_bits, own = [], list(range(0, nb))
        col = sum(bit(b) << i for i, b in enumerate(col_bits))
        s = [bit(b) for b in own]
        if nb and len(col_bits) > 1:
            for b in col_bits[1:]:
                s[0] ^= bit(b)
        bank = sum((s[kk] ^ par(row & self.m.HB[kk])) << kk for kk in range(nb))
        return row, col, bank

    def all(self, pa):
        h, r = self.home(pa), self.ring(pa)
        p = self.place(h, r)
        lc = self.lc(pa)
        row, col, bank = self.dram(lc)
        return dict(pa=pa, home=h, ring=r, **p, lc=lc, set=self.l2set(lc), dir_set=self.dir_set(lc),
                    dir_key=self.dir_key(pa), dram_row=row, dram_col=col, dram_bank=bank)

    def far_copy(self, pa, reader):
        """Location of a far copy in partition `reader` (!= home): same label, same Lc, same set."""
        h, r = self.home(pa), self.ring(pa)
        lab = self.place(h, r)["label"]
        lc = self.lc(pa)
        return dict(partition=reader, label=lab, lc=lc, set=self.l2set(lc))


TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mask_table.json")


def load(preset_or_cfg):
    """Hash object for a preset name or Config, with the frozen masks of mask_table.json."""
    cfg = PRESETS[preset_or_cfg] if isinstance(preset_or_cfg, str) else preset_or_cfg
    with open(TABLE) as f:
        tab = json.load(f)
    return Hash(cfg, Masks.from_json(tab[cfg.key()]["masks"]))
