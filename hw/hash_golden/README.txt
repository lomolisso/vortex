vortex-hash-golden: golden reference for the generalized H100-style L2 address hash (2026-11-15)
=================================================================================================

Purpose: the reference model that the Vortex RTL and SimX implement and are checked against. It implements the hash
of the Vortex plan (doc section 3, revision 6) for any power-of-two configuration with no dead slices, and it is
checked bit for bit against the H100's own functions (h100-design-docs doc 09) where the generalization keeps them.
Standard library Python only (python3 -I). Nothing here needs a GPU.

FILES
  vortex_hash.py     the chain: Config, Masks, Hash (home, ring, place, lc, l2set, dir_set, dir_key, dram, all,
                     far_copy), the rank rule and the triangular rule, PRESETS, load(preset)
  mask_table.json    FROZEN masks and ring step g per configuration (key = Config.key()), with the search log and
                     the stride table of the chosen candidate. RTL and SimX read these values; nothing searches at
                     build time.
  gen_masks.py       the seeded search that produced mask_table.json (seed 20261115, 64 candidates when masks must
                     be generated); --config P M L N_set N_dir N_bank R_l mem_bits adds a new configuration
  stride.py          the stride test (test 7) and the random-placement baselines (random_baseline.json, cached)
  check_all.py       every test on every preset -> results.txt
  make_vectors.py    golden vectors -> vectors/<preset>.csv.gz
  reference/h100_hash.py   copy of h100-design-docs/09__hashing_functions/model/h100_hash.py (the H100 oracle)
  results.txt        output of check_all.py (OVERALL: ALL PASS)

PRESETS (all pass every test; g and score from mask_table.json)
  name   P  M  L  S   sets dir  banks row-lines mem  chunk  local bits         g   score  generated masks
  h100   2  8  8  64  256  512  32    8         2^37 2^17   PA7,9,16           35  0.891  none (all H100 masks)
  small  1  2  2  4   64   64   16    8         2^32 2^17   PA7,9,10,12-16     3   1.000  none
  mid    2  4  4  16  128  256  16    8         2^34 2^17   PA7,9,13,15,16     7   0.940  none
  p4     4  8  4  32  256  512  32    8         2^37 2^17   PA7,9,16           5   0.903  1 home mask
  p8     8  8  4  32  256  512  32    8         2^37 2^17   PA7,9              21  0.916  2 home masks
  pocket_h100 2 2 8 16 256 512 32   8         2^35 2^17   PA7,9,13,15,16     11  0.958  none
  nano_h100   2 1 8 8  256 512 32   8         2^34 2^17   PA7,9,8,13,15,16   3   0.942  none
  micro       2 1 4 4  64  128 32   8         2^32 2^17   PA7,9,8,10,13,15,16 3  0.957  none
  (pocket_h100, nano_h100, micro = the Vortex plan's presets of 2026-11-15; directory sets = slice lines / 8.
   Local-bit order: PA7, PA9, then the extra bits in ascending order.)
  score = worst stride ratio / limit, maximum over all stride metrics; pass if <= 1. "small" sits exactly at the
  limit: its bank metric is 2.000 against a limit of 2.000 at a 512-B stride. It is the weakest preset; prefer
  N_bank >= 32, or re-run gen_masks.py if this preset changes.

THE CHAIN (notation as in the code; c = max(17, 9 + log2(P*S)), k = (c - 7) - log2(P*S))
  1 home         h bit i = par(PA & home[i]) ^ home_pol[i]; home[0] = 0x1cbd6ab000 with polarity 1 (the H100's) [M];
                 extra home masks: lowest bit 12, generated, frozen [A]
  2 ring         Z = g*(PA >> c) + sum_i 2^i par(PA & A[i]) + M * sum_j 2^j par(PA & B[j]);  r = Z mod S
                 A = (T1, T2, T4)[:log2 M], B = (T6, T12, T24)[:log2 L] (H100 masks [M]); g odd, chosen by the
                 stride test [A]; the H100 uses g = 8 and mod 47 [M]
  3 place        MP = r mod M; lap = r div M; position = lap XOR (h mod L) [A]; label = MP + M*position;
                 LTC = position & (n_ltc - 1) (the H100 XORs a constant per MP [M]; dropped [A]);
                 fabric link = MP + M*(position without its top bit): one link per pair of labels, S/2 links
                 (for L = 8 this pairs positions that differ in q bit 2, the H100's LTC-column pairing [I])
  4 local number Lc = (PA >> c) * 2^k + local bits, local bits = PA7, PA9 + the highest chunk bits that make
                 (home, slice terms, local bits) invertible on the chunk's line bits [A];
                 h100 preset: PA7, PA9, PA16 = the H100's b bits [M]
  5 L2 set       from Lc: n = Lc >> 3, b = Lc & 7, R = n >> 3, j = n & 7, XR = R & (2^18 - 1);
                 set = 64*((R ^ m) & (F-1)) + ((j ^ h3) << 3 | (b ^ k3)), F = N_set/64; masks m, h3, k3 = the H100's
                 [M] (mod 5 -> bit select [A]); N_set < 64 keeps the low inner bits
  6 directory    set bit k = par(n & DN[k]) ^ (DP[k] & Lc bit 2); key = PA & ~0x2ff; DN/DP = the H100's [M]
  7 DRAM         row = Lc >> (log2 R_l + log2 N_bank); column = Lc0 + the Lc bits above the bank field;
                 bank_k = s_k ^ par(row & HB[k]), s = Lc1..Lc_nb with s0 ^= the column's upper bits; HB = the
                 H100's [M]
  Rank rule: home and slice masks restricted to the chunk's hashed bits (PA 8, 10 .. c-1) are linearly independent.
  Triangular rule: each set / directory / bank field bit = its own Lc bit XOR bits solved before it (superfamily
  mask q uses only R bits > q; directory bit k uses n_k plus n bits > k; h3 uses R only, k3 uses R and j, HB uses the
  row only). Both are asserted when a Hash object is built.

TESTS (check_all.py; results.txt has every number)
  H  bit-exact equivalence with the H100 (50,000 random framebuffer lines, 0 mismatches): home; DRAM row, column and
     bank of the H100's own Lc; directory set of the H100's Lc; inner set (set mod 64) of the H100's Lc; directory key;
     h100 local bits = the H100's b bits. Not compared, different by design: the ring (mod 47 vs mod 64), the label
     numbering, the Lc numbering and the superfamily (mod 5 vs mod 4).
  1  (partition, label, Lc) unique among home lines and dense, over 3 regions per preset
  2  exact balance (min = max): partition, home slice, MP, set per slice, bank per slice, directory set per slice
  3  quads (PA7, PA9) share home, label, directory set and key (20,000 random quads)
  4  home fixed per 4 KiB block (5,000 blocks); exact 1/P split (test 2)
  5  far copy at the same label, Lc and set in every other partition
  6  rank rule and triangular rule
  7a stride test, slice level: home slices (P*S bins) and reader-partition labels (S bins), windows of 1K and 8K
     lines, every power-of-two stride from 128 B plus 10 odd strides, only strides with window x stride <= memory
  7b stride test inside one slice: the lines of each strided stream that land in one slice (4 x N_set lines, two
     slices), busiest / average over the slice's sets and over its banks
  Pass rule for 7a/7b: the worst ratio over the n tested strides <= the p95 of the worst of n random placements
  with the same bins and lines (single-placement quantile 0.95^(1/n)). This replaces the plan's "1.1 x random p95":
  with ~24-40 strides per metric, that rule fails even a perfect random hash often when bins hold few lines
  (in-slice sets: 4 lines per set). Both values are printed.
  H100 reference on the same streams: worst 2.295 (1K) and 1.446 (8K) over its 94 home slices; limits 2.478 and
  1.446, so the H100 itself sits at the edge of the 8K limit. The real H100's in-slice sets and banks (320 sets,
  32 banks) give worst 3.00-3.25 and 1.40-1.43, also within the rule.

GOLDEN VECTORS (vectors/<preset>.csv.gz)
  first line: "# <config key> g=<g> local_bits=[...]"; then a CSV header and about 60,000 rows: 50,000 random line
  addresses, the first 4,096 lines, and 256 lines for each power-of-two stride. Columns: pa, home, ring, mp, lap, pos,
  label, ltc, link, lc, set, dir_set, dir_key, dram_row, dram_col, dram_bank. RTL and SimX must reproduce every
  column bit for bit.

USE
  python3 -I check_all.py                 # all tests (about 6 min with 6 worker processes, niced)
  python3 -I make_vectors.py              # regenerate vectors from the frozen table
  python3 -I gen_masks.py --config 4 16 8 512 1024 64 8 38    # a new configuration: search, freeze, then run
                                                               # check_all.py after adding it to PRESETS
  from vortex_hash import load; H = load("h100"); H.all(0x12345680)

LIMITS
  - Coherence and the fabric are defined for P <= 2 only (backlog: multi-partition coherence). P > 2 presets exist
    here for hash and balance studies.
  - The directory masks are the H100's, measured only for n bits 0-16. In this design n bit 17 starts at
    PA = 2^(c + 17 - k + 3) (h100 preset: 16 GiB); above that the directory index is an extrapolation [A].
  - Generated masks (P > 2 home masks; more slice terms, superfamily, directory or bank bits than the H100 has) are
    design choices [A], chosen by the stride test, not hardware facts.
