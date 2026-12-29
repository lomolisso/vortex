"""h100_hash.py - every address function of the H100 NVL (GH100, 94 L2 slices), self-contained, pure Python (no imports
needed beyond the standard library).

Reference implementation for doc 09__hashing_functions (spec.md). Constants are copied from the validated models of the
evidence project (h100-logical-floorplan/experiments):
  common/hash_tables.h (generated from e11_addr/analysis/hash_model.py and e10_proposal/placement.csv)
  common/l2set_coef.h + common/l2set.hpp set_hu (e13 coefficients, e18 coset correction)
  e19_close/dram/analysis/model19.py dram(pa, "hu") (e14 bank map with the e18/e19 coset number)
  e18_solid/tlb/analysis/common.py, e19_close/tlb2/analysis/tlbsim.py (TLB folds, L3 extension parity)
  e18_solid/dir2/analysis/dir_index.txt + sim_dir.py (directory set index, quad key)
  doc 05 (this repo, _work/jobs/l1smem, jobs 000514/000520/000524): shared-memory banks and the constant L1 set (section 7)
Test vectors from those ORIGINAL models: vectors/*.csv.gz (and vectors/smem_vectors.csv, sm_addr_vectors.csv from
gen_vectors_sm.py); check: check_vectors.py (Python) and test_h100_hash.c (C header).

Units: PA/VA in bytes. A "line" is 128 B. All functions take Python ints >= 0.
Domain: PA < 2**37 (the card's PA space; framebuffer ends at 0x174576ffff = 93.09 GiB). VA < 2**57.
Card: the hash is the same on GPU 2 and GPU 3. The placement tables (MP/ROW/COL) were measured on GPU 3 only.
"""

# ----------------------------------------------------------------------------------------------------- basic helpers

def par(x):
    """Parity (XOR of all bits) of a non-negative integer."""
    return bin(x).count("1") & 1


def bit(x, i):
    return (x >> i) & 1


# ----------------------------------------------------------------------------------- 1. home partition and slice ring

HOME_MASK = 0x1cbd6ab000          # PA bits 12,13,15,17,19,21,22,24,26,27,28,29,31,34,35,36
# Six XOR terms T_w = par(PA & TERM_MASK[w]); weight w in the ring sum.
TERM_W = (1, 2, 4, 6, 12, 24)
TERM_MASK = (0xa45551100,        # T1 : bits 8,12,16,18,20,22,24,26,30,33,35
             0x5fdef2400,        # T2 : bits 10,13,16-19,21-24,26-32,34
             0x1b12264800,       # T4 : bits 11,14,17,18,21,25,28,32,33,35,36
             0x1ae4f92800,       # T6 : bits 11,13,16,19-23,26,29,30,31,33,35,36
             0x13ca4f4000,       # T12: bits 14,16-19,22,25,27,30-33,36
             0x1d1fbda400)       # T24: bits 10,13,15,16,18-21,23-28,32,34,35,36
NSLOT = 47                        # ring slots per partition actually used (48 = 8 laps x 6 MPs; slot 47 is fused off)

# Ring slot r -> slice label, per home partition (label = slice k of the READER's partition).
LAB_OF = (
    (41, 31, 38, 23, 18, 34, 36, 24, 37, 33, 17, 20, 45, 10, 14, 0, 35, 39, 3, 46, 9, 44, 16, 25, 11, 28, 8, 2, 13, 40,
     1, 7, 29, 12, 19, 21, 42, 6, 15, 43, 32, 27, 22, 4, 5, 26, 30),
    (36, 24, 37, 33, 17, 34, 41, 31, 38, 23, 18, 20, 3, 46, 9, 44, 16, 39, 45, 10, 14, 0, 35, 25, 1, 7, 29, 12, 19, 40,
     11, 28, 8, 2, 13, 21, 22, 4, 5, 26, 30, 27, 42, 6, 15, 43, 32),
)
# The same table in structured form (e11 hash_model.py): 8 chains of 5 labels (the 5 slots of the 8-slice MPs in one lap),
# lap k uses chain LAPS0[k ^ home]; the 7-slice MP (ring class 5) holds MP2_LAP[k] in lap k.
CHAINS = {"C1": (1, 7, 29, 12, 19), "C2": (3, 46, 9, 44, 16), "C3": (11, 28, 8, 2, 13), "C4": (22, 4, 5, 26, 30),
          "C5": (36, 24, 37, 33, 17), "C6": (41, 31, 38, 23, 18), "C7": (42, 6, 15, 43, 32), "C8": (45, 10, 14, 0, 35)}
LAPS0 = ("C6", "C5", "C8", "C2", "C3", "C1", "C7", "C4")
MP2_LAP = (34, 20, 39, 25, 40, 21, 27)
MP_OF_RES = (1, 0, 3, 4, 5, 2)    # ring class r % 6 -> MP in P0 names (block*3 + level); class 5 = the 7-slice MP 2


def home(pa):
    """Home L2 partition of the line (0 = P0, 1 = P1): 1 ^ par(PA & HOME_MASK)."""
    return 1 ^ par(pa & HOME_MASK)


def terms(pa):
    """(T1, T2, T4, T6, T12, T24), each 0/1."""
    return tuple(par(pa & m) for m in TERM_MASK)


def zf(pa):
    """Full slice-hash sum Zf = 8*(PA>>17) + T1 + 2T2 + 4T4 + 6T6 + 12T12 + 24T24 (an integer, carries included)."""
    t = terms(pa)
    return 8 * (pa >> 17) + sum(w * x for w, x in zip(TERM_W, t))


def z_e13(pa):
    """Z = 8*(PA>>17) + T1 + 2T2 + 4T4 (the integer part without the 6/12/24 terms; legacy e13/e14 coset base)."""
    t = terms(pa)
    return 8 * (pa >> 17) + t[0] + 2 * t[1] + 4 * t[2]


def u_hi(pa):
    """u = T6 + 2*T12 + 4*T24 (0..7)."""
    t = terms(pa)
    return t[3] + 2 * t[4] + 4 * t[5]


def ring_r(pa):
    """Ring slot r = Zf mod 47 (0..46). Same r in both partitions."""
    return zf(pa) % NSLOT


def ring_mp(r):
    """MP (P0 names, block*3 + level) of ring slot r: MP_OF_RES[r % 6]."""
    return MP_OF_RES[r % 6]


def ring_lap(r):
    """Lap of ring slot r: r // 6 (0..7; lap 7 has only classes 0..4, slot 47 is the fused slice)."""
    return r // 6


def ring_q(r, h):
    """Slot inside the MP (3 bits): lap ^ home for the 8-slice MPs (r % 6 != 5), lap for the 7-slice MP 2 (e12)."""
    lap = r // 6
    return lap if r % 6 == 5 else lap ^ h


def label_of(h, r):
    return LAB_OF[h][r]


def label(pa):
    """Slice label of the line's HOME slice (= the reader-partition slice that holds a far copy, same label)."""
    return LAB_OF[home(pa)][ring_r(pa)]


def slot(pa):
    """(home, r, label)."""
    h = home(pa)
    r = ring_r(pa)
    return h, r, LAB_OF[h][r]


# Inverse: RING_OF[h][label] = r.
RING_OF = tuple(tuple(LAB_OF[h].index(l) for l in range(NSLOT)) for h in (0, 1))

# ------------------------------------------------------------------------- 2. slice coordinates (placement, GPU 3)
# Per partition p and label: MP (block*3 + level in the partition's OWN level numbering; block A = 0..2, B = 3..5),
# grid row (0-3; rows 0-1 = one LTC, rows 2-3 = the other), column (0 = memory end, 1 = SM-port end).
# The DRAM channel of a slice is (p, MP, row). Copied from common/hash_tables.h (e10_proposal/placement.csv).
PLACE_MP = (
    (4, 1, 4, 1, 0, 3, 0, 0, 3, 3, 0, 1, 4, 5, 3, 3, 5, 5, 5, 5, 2, 2, 1, 4, 0, 2, 4, 2, 0, 3, 5, 0, 5, 4, 2, 5, 1, 3, 3,
     2, 2, 1, 1, 4, 4, 1, 0),
    (5, 2, 5, 2, 0, 3, 0, 0, 3, 3, 0, 2, 5, 4, 3, 3, 4, 4, 4, 4, 1, 1, 2, 5, 0, 1, 5, 1, 0, 3, 4, 0, 4, 5, 1, 4, 2, 3, 3,
     1, 1, 2, 2, 5, 5, 2, 0),
)
PLACE_ROW = (
    (1, 2, 0, 3, 1, 1, 2, 1, 2, 0, 3, 0, 2, 0, 3, 2, 3, 3, 1, 2, 3, 2, 2, 1, 0, 2, 2, 0, 2, 1, 2, 3, 0, 3, 1, 1, 3, 0, 3,
     1, 0, 1, 0, 0, 3, 1, 0),
    (3, 0, 2, 1, 2, 2, 1, 2, 1, 3, 0, 2, 0, 2, 0, 1, 1, 1, 3, 0, 1, 0, 0, 3, 3, 0, 0, 2, 1, 2, 0, 0, 2, 1, 3, 3, 1, 3, 0,
     3, 2, 3, 2, 2, 1, 3, 3),
)
PLACE_COL = (
    (0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1,
     0, 1, 1, 0, 0, 0, 0, 0),
    (0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1,
     0, 1, 1, 0, 0, 0, 0, 0),
)


def slice_coords(p, lab):
    """(MP, row, col, ltc, channel_id) of slice `lab` in partition p. ltc = row >> 1. channel_id = p*24 + MP*4 + row
    (a dense numbering of the 48 (p, MP, row) channels; 47 slices per partition -> 23 two-slice channels + 1 one-slice)."""
    mp = PLACE_MP[p][lab]
    row = PLACE_ROW[p][lab]
    return mp, row, PLACE_COL[p][lab], row >> 1, p * 24 + mp * 4 + row


def home_slice_coords(pa):
    h, _, lab = slot(pa)
    return slice_coords(h, lab)


# ----------------------------------------------------------------------- 3. slice-local coset number and L2 set index

def n_hu(pa):
    """Slice-local coset number (corrected, e18/e19): n = floor(8*Zf/47) - u. Always >= 0."""
    return (8 * zf(pa)) // NSLOT - u_hi(pa)


def n_e13(pa):
    """Legacy e13/e14 coset number floor(8*Z/47). WRONG in ring slots r = 6m (m = 0..6) when u > m. Do not use."""
    return (8 * z_e13(pa)) // NSLOT


def b_bits(pa):
    """b = PA7 | PA9<<1 | PA16<<2 (position inside a coset of 8 lines)."""
    return bit(pa, 7) | (bit(pa, 9) << 1) | (bit(pa, 16) << 2)


def local_line(pa):
    """Slice-local line number Lc = 8n + b (n = n_hu). Lc bits 0-2 = b, 3-5 = j, 6.. = R."""
    return 8 * n_hu(pa) + b_bits(pa)


# Frozen e13 coefficients (common/l2set_coef.h). Each mask selects bits of XR = R & (2^18-1); in M the bit 18 is a
# constant XORed into the output; in K the bits 18-20 select j.
SM_NB = 18
SM_H = (0x3bb0, 0x1ab28, 0x10c0c)
SM_K = (0x1151b8, 0x1872ec, 0x190480)
SM_M = (0xad7c, 0x6320)
L2_SETS = 320
L2_WAYS = 16


def set_from_n(n, pa):
    """L2 set (0..319) inside the slice from coset number n and the line's b bits."""
    R, j = n >> 3, n & 7
    b = b_bits(pa)
    XR = R & ((1 << SM_NB) - 1)
    m = 0
    for q in range(2):
        m |= (par(XR & SM_M[q]) ^ ((SM_M[q] >> SM_NB) & 1)) << q
    h3 = 0
    for q in range(3):
        h3 |= par(XR & SM_H[q]) << q
    XRj = XR | (j << SM_NB)
    k3 = 0
    for q in range(3):
        k3 |= par(XRj & SM_K[q]) << q
    return 64 * ((R ^ m) % 5) + (((j ^ h3) << 3) | (b ^ k3))


def set_hu(pa):
    """L2 set index (0..319) of the line in its slice (home slice, and also the far copy's slice). Use this one."""
    return set_from_n(n_hu(pa), pa)


def set_e13(pa):
    """Legacy e13 set index (wrong in 14 of 94 slices). For comparison only."""
    return set_from_n(n_e13(pa), pa)


# --------------------------------------------------------------------------------------- 4. DRAM bank / row / column
# e14 bank functions, copied unchanged (e19 model19.py): H[k] = row bits XORed into bank bit k.
DRAM_H = ((1, 2, 3, 5, 9, 10, 11), (0, 2, 3, 4, 5, 6, 9, 10, 11, 12), (0, 1, 2, 3, 7, 10, 11, 12), (0, 3, 4, 8, 11, 12),
          (1, 3, 4, 5, 9, 11))
DRAM_H_MASK = tuple(sum(1 << i for i in hk) for hk in DRAM_H)   # (0xe2e, 0x1e7d, 0x1c8f, 0x1919, 0xa3a)
# Bank-pair chain position (a second-tier timing property, not an address function): bit t = par(bank & mask) ^ c.
CHAIN_K = (((4,), 0), ((3, 4), 1), ((1, 3, 4), 1), ((2, 4), 1))


def dram(pa):
    """dict(lc, row, col, bank, chain) of the line in its home slice's DRAM channel (n = n_hu)."""
    lc = local_line(pa)
    row = lc >> 8
    col = bit(lc, 0) | (bit(lc, 6) << 1) | (bit(lc, 7) << 2)
    s = (bit(lc, 1) ^ bit(lc, 6) ^ bit(lc, 7), bit(lc, 2), bit(lc, 3), bit(lc, 4), bit(lc, 5))
    bank = 0
    for k in range(5):
        bank |= (s[k] ^ par(row & DRAM_H_MASK[k])) << k
    chain = 0
    for t, (bits_, c) in enumerate(CHAIN_K):
        v = c
        for i in bits_:
            v ^= bit(bank, i)
        chain |= v << t
    return dict(lc=lc, row=row, col=col, bank=bank, chain=chain)


def dram_conflict(pa_a, pa_b):
    """Two concurrent reads in the same slice serialise (~+70 SM cycles) iff same bank and different row.
    Only defined for two lines of the SAME home slice (tested); across slices of one channel it is unknown."""
    a, b = dram(pa_a), dram(pa_b)
    return a["bank"] == b["bank"] and a["row"] != b["row"]


# ----------------------------------------------------------------------------------------------------- 5. TLB folds

def fold(x, w):
    """XOR of all consecutive w-bit chunks of x."""
    r = 0
    while x:
        r ^= x & ((1 << w) - 1)
        x >>= w
    return r


def tlb_l1_key(va):
    """L1 TLB tag (16 MiB VA region), 16 entries fully associative per SM."""
    return va >> 24


def tlb_key(va):
    """L2/L3 TLB tag Rk = VA >> 25 (32 MiB VA region)."""
    return va >> 25


def tlb_l2_set(va):
    """L2 TLB (per CPC, 256 sets x 8 ways): fold(Rk, 8)."""
    return fold(va >> 25, 8)


def tlb_l3_set(va):
    """L3 TLB (global, 1024 sets x 8 ways): (Rk & 1) << 9 | fold(Rk >> 1, 9)."""
    rk = va >> 25
    return ((rk & 1) << 9) | fold(rk >> 1, 9)


def tlb_l3_ext_h(va):
    """Which of the two 8-slot L3 extension FIFOs a key uses: h = parity of L3 set bits 0-8."""
    return par(tlb_l3_set(va) & 0x1ff)


def tlb_wc1_key(va):
    """Walk cache 1 tag (8 GiB VA region), 16 entries FIFO."""
    return va >> 33


def tlb_wc2_key(va):
    """Walk cache 2 tag (1 TiB VA region), 16 entries FIFO."""
    return va >> 40


# ------------------------------------------------------------------------------------- 6. far-copy directory (home)
# 512 sets x 7 entries per home slice. Each row: index bit = XOR of coordinates; 0..16 = n bits, 17 = PA7, 18 = PA9,
# 19 = PA16 (e18_solid/dir2/analysis/dir_index.txt). Only n bits 0..16 were in the fit.
DIR_ROWS = ((0, 9, 10, 15, 16, 19), (1, 9, 13, 15, 16, 19), (2, 11, 12, 13, 14), (3, 11, 13, 14, 19), (4, 9, 11, 13, 19),
            (5, 9, 10, 13, 16, 19), (6, 10, 13, 15, 19), (7, 10, 11, 12, 13, 19), (8, 9, 10, 11, 19))
# The same as masks over n (bits 0..16) plus a flag "XOR PA16".
DIR_N_MASK = tuple(sum(1 << c for c in row if c < 17) for row in DIR_ROWS)
DIR_PA16 = tuple(int(19 in row) for row in DIR_ROWS)
DIR_SETS = 512
DIR_WAYS = 7
QUAD_MASK = ~0x2ff                 # clears PA bits 0-7 and 9: the 4 lines that differ only in PA7 and PA9


def dir_set(pa):
    """Directory set (0..511) in the line's home slice (home(pa), label(pa))."""
    n = n_hu(pa)
    idx = 0
    for k in range(9):
        idx |= (par(n & DIR_N_MASK[k]) ^ (DIR_PA16[k] & bit(pa, 16))) << k
    return idx


def quad_key(pa):
    """Directory entry tag: PA & ~0x2ff (one entry tracks the quad of 4 lines, with per-line sharer bits)."""
    return pa & QUAD_MASK


# ------------------------------------------------- 7. SM-local memories (spec rows 11 and 12; doc 05 §3.2 and §5)
# Row 11: shared memory has 32 banks of 4 bytes; word w = byte address // 4 is in bank w mod 32 [M-blind, GPU 3].
# An LDS.32 (ld.shared.u32) of a warp costs 23.02 + 2 * (D - 1) cycles, D = the largest number of DISTINCT 32-bit words
# that the active lanes read in one bank (lanes that read the same word are served together) [M-blind, GPU 3].
# Only the 32-bit case is defined by row 11: 64/128-bit accesses (doc 05 §3.3, measured tables, no formula) and the
# throughput cost of a conflict are NOT modelled here.
SMEM_BANKS = 32
SMEM_BANK_BYTES = 4
SMEM_LDS32_BASE_X100 = 2302        # 23.02 cycles, conflict-free LDS.32 dependent chase
SMEM_LDS32_STEP_X100 = 200         # +2 cycles per extra distinct word in the busiest bank


def smem_bank(addr):
    """Shared-memory bank (0..31) of a byte address in the shared window: (addr >> 2) mod 32."""
    return (addr >> 2) & (SMEM_BANKS - 1)


def smem_conflict_degree(addrs):
    """D for one warp access (32-bit loads): the largest number of distinct 32-bit words in one bank, over the byte
    addresses of the ACTIVE lanes (any iterable of 1..32 addresses). Same word = broadcast, counted once."""
    banks = {}
    for w in {a >> 2 for a in addrs}:
        banks[w & (SMEM_BANKS - 1)] = banks.get(w & (SMEM_BANKS - 1), 0) + 1
    return max(banks.values()) if banks else 0


def smem_lds32_latency_x100(addrs):
    """LDS.32 latency of one warp access in 0.01 SM cycles (exact integer): 2302 + 200 * (D - 1)."""
    return SMEM_LDS32_BASE_X100 + SMEM_LDS32_STEP_X100 * (smem_conflict_degree(addrs) - 1)


def smem_lds32_latency(addrs):
    """LDS.32 latency in SM cycles at 1635 MHz: 23.02 + 2 * (D - 1)."""
    return smem_lds32_latency_x100(addrs) / 100.0


# Row 12: constant L1 = 2 KiB, 64-B lines, 8 sets x 4 ways, set = address bits [8:6] [M-blind, GPU 3]; the L1.5 fills
# 256-B blocks [M] (after a miss, the other three 64-B lines of the block hit at L1.5 speed). Address = byte offset in the
# constant bank, as used by the doc 05 probes. Replacement (tree-PLRU, doc 05 §5 [M]) and the L1.5 organisation beyond
# its fill block are not defined by row 12 and are not modelled here.
CONST_L1_LINE = 64
CONST_L1_SETS = 8
CONST_L1_WAYS = 4
CONST_L15_BLOCK = 256


def const_l1_set(addr):
    """Constant-L1 set (0..7): address bits [8:6]."""
    return (addr >> 6) & (CONST_L1_SETS - 1)


def const_l1_line(addr):
    """Constant-L1 line number (64-B line; the tag is line >> 3)."""
    return addr >> 6


def const_l15_block(addr):
    """Constant L1.5 fill block number (256-B blocks)."""
    return addr >> 8


def all_sm(addr):
    """Every per-address value of rows 11-12 (the column names of vectors/sm_addr_vectors.csv)."""
    return dict(smem_bank=smem_bank(addr), const_l1_set=const_l1_set(addr), const_l1_line=const_l1_line(addr),
                const_l15_block=const_l15_block(addr))


# ------------------------------------------------------------------------------------------------- one-shot summary

def all_pa(pa):
    """Every PA-derived value in one dict (the column names of vectors/pa_vectors.csv.gz)."""
    h, r, lab = slot(pa)
    t = terms(pa)
    mp, row, col, ltc, ch = slice_coords(h, lab)
    n = n_hu(pa)
    d = dram(pa)
    return dict(home=h, T1=t[0], T2=t[1], T4=t[2], T6=t[3], T12=t[4], T24=t[5], zf=zf(pa), u=u_hi(pa), r=r,
                ring_mp=ring_mp(r), lap=ring_lap(r), q=ring_q(r, h), label=lab,
                place_mp=mp, place_row=row, place_col=col, ltc=ltc, channel=ch,
                n_hu=n, R=n >> 3, j=n & 7, b=b_bits(pa), set_hu=set_hu(pa), n_e13=n_e13(pa), set_e13=set_e13(pa),
                lc=d["lc"], dram_row=d["row"], dram_col=d["col"], dram_bank=d["bank"], dram_chain=d["chain"],
                dir_set=dir_set(pa), quad_key=quad_key(pa))


def all_va(va):
    """Every VA-derived value (the column names of vectors/va_vectors.csv.gz)."""
    return dict(l1_key=tlb_l1_key(va), rk=tlb_key(va), l2_set=tlb_l2_set(va), l3_set=tlb_l3_set(va),
                l3_h=tlb_l3_ext_h(va), wc1_key=tlb_wc1_key(va), wc2_key=tlb_wc2_key(va))


def _self_check():
    for h in (0, 1):
        assert sorted(LAB_OF[h]) == list(range(NSLOT))
        for k in range(8):
            for i, l in enumerate(CHAINS[LAPS0[k ^ h]]):
                assert LAB_OF[h][6 * k + i] == l
        for k, l in enumerate(MP2_LAP):
            assert LAB_OF[h][6 * k + 5] == l
    assert DRAM_H_MASK == (0xe2e, 0x1e7d, 0x1c8f, 0x1919, 0xa3a)
    return True


if __name__ == "__main__":
    _self_check()
    print("h100_hash self-check OK; example PA 0x21e00000:", all_pa(0x21e00000))
