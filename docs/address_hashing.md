# Address Hashing

Seven functions spread addresses over the memory system. Each has its own setting in
`VX_config.toml` and its own module in `hw/rtl/hash/`; `sw/common/vx_hash.h` is the C++ form of
all of them, used by SimX, the memory models and the tests. Every function takes the address of a
128-byte line and returns an index. No cache or network knows how an index was made: tags hold the
whole line address, so a function can be changed without touching them.

Inside an SM one more function picks the sub-bank of a row of the shared-memory array, from the row
number and not from an address: `VX_CFG_HASH_SM_SRAM_SUB`, in `hw/rtl/mem/VX_sm_sram_sub.sv` and
`sw/common/sm_sram_sub.h`.

## Settings

| Setting | Chooses | 0 | 1 | 2 | Module |
|---|---|---|---|---|---|
| `VX_CFG_HASH_HOME` | home partition | low bits | rule | from the H100 | `VX_hash_home` |
| `VX_CFG_HASH_SLICE` | MP and slice in the partition | low bits | rule | from the H100 | `VX_hash_slice` |
| `VX_CFG_HASH_L2_SET` | lane and set in an L2 slice | low bits above the slice number | polynomial remainder | sum of digits | `VX_hash_l2_set` |
| `VX_CFG_HASH_L1_SET` | L1 tag set | low bits | XOR of digits | sum of digits | `VX_hash_l1_set` |
| `VX_CFG_HASH_DRAM_BANK` | DRAM bank | plain bank | XOR of row digits | the H100's | C++ only |
| `VX_CFG_HASH_SM2SM_PATH` | uplink of a packet between two SMs | low bits | XOR of the digits of line and target | | `VX_hash_sm2sm_path` |
| `VX_CFG_HASH_GRANULE` | bytes that share a home partition (home value 1), 128 B to 1 GB | | | | |
| `VX_CFG_HASH_SEED` | which function the rule draws (home and slice value 1) | | | | |

A setting is changed like any other, for example `CONFIGS="-DVX_CFG_HASH_HOME=1 -DVX_CFG_HASH_SLICE=1"`.
A value that does not exist stops the build with the name of the setting. `VX_CFG_MEM_ADDR_WIDTH`
follows from `XLEN` and is not a setting: with 32 bits set by hand, a large block gives two lines one place.

*Rule* (home and slice): each select bit is an XOR of address bits, drawn from the seed such that any
*n* neighbouring address bits map one to one onto the 2^*n* targets. Rows of lines and strides that
are powers of two are then spread evenly. The counts must be powers of two.

*From the H100*: the H100's own masks and integer step, cut to our counts. Some memory trees have no
such function with a unique place per line; the build then stops and names the tree.
With one MP of four slices per partition, slice value 2 puts any aligned 16 KB on two of the four
slices (even from 32 KB up): use 0 or 1 there.

## Place in memory

Home and slice together must give each line a place of its own. `VX_hash_place` turns an address into
`{local line number, home, slice}` once, where requests enter the memory system; below it the home
and the slice are plain bits. The local line number is the line address without the bits that home
and slice restore. `VX_hash_unplace` is the inverse, at the memory's edge, where the host and the
command processor use plain addresses. `vx_hash_place` and `vx_hash_unplace` are the same in C++.

A test that drives one slice by itself must send only lines of that slice; `packet_ref::line_at` gives
the n-th one. With lines of other slices the plain set function (value 0) uses only a part of the sets,
since it leaves out the bits that all lines of a slice share.

## Adding a function

A set or bank function may be anything: two lines may share a set, the tags tell them apart. For home
and slice there are two cases.

**Free**: the function is *its own address bits XOR any function of the address bits above them*.
The upper function may be linear or not. Place and inverse follow by themselves. The own bits are:

| Field | Own line address bits | Lowest own bit in RTL | in C++ |
|---|---|---|---|
| MP | the lowest log2(MPs) | 0 | 0 |
| slice in the MP | the next log2(slices per MP) | `` `CLOG2(MPS) `` | `t.lm` |
| home | log2(partitions) bits from log2(granule in lines), never below the slice's | `` hash_home_lsb(LS, `CLOG2(GRANULE) - HASH_LINE_SHIFT) `` | `t.own[t.ls]` |

The slice bits in the MP may use every address bit above the slice's bits, the MP bits also the
slice's own bits. For example, with `lsb` the home's lowest own bit and `n` its width, all of
`line[lsb +: n] ^ f(line >> (lsb + n))` are free forms.

**Own place**: any other form (value 2 is one). It also needs its own choice of dropped bits and its
own inverse. Value 2 is inverted for the home and the slice together, and only with values 0 to 2; any
other pair with it is refused by name until step 4 teaches the inverse the new form.

Steps, for a new value 3 of the home; the slice and the set functions work the same way:

1. `hw/rtl/hash/VX_hash_home.sv`: add a branch `else if (KIND == 3)` that assigns `home` from `line`.
   The function must fit in the clock cycle that the caller gives it; there is no register inside.
2. `sw/common/vx_hash.h`: add `case 3` to `vx_hash_home`, computing the same, and raise the limit in
   the `static_assert` for `VX_CFG_HASH_HOME`.
3. `VX_config.toml`: raise the limit in the check `HASH_HOME_KNOWN`.
4. Only for a home or slice with its **own place**: choose the address bits that the pair restores
   (`own`) in `vx_hash_make` and in `hash_make` of `hw/rtl/hash/VX_hash.vh`, and add the inverse to
   `vx_hash_unplace` and `VX_hash_unplace.sv`, beside value 2 (`solve`).
5. `hw/unittest/hash/`: add the value to `HOME_KINDS` or `SLICE_KINDS` in the `Makefile`, only to the
   one that has it, or raise `KINDS` in `VX_hash_top.sv` and `main.cpp` (sets), then run
   `make -C hw/unittest/hash run-all`. A pair with value 2 reports 64 of 64 trees without a function
   until step 4 is done for it. The bench compares RTL and C++ on every memory tree, takes each line to its place and back, refuses a function
   that gives two lines one place, and prints how evenly rows and strides load the slices.
6. Optional: add the function to `hw/hash_golden/address_hash.py`, an independent model whose vectors
   the bench checks too.

The path between two SMs may use the line and the target's number, nothing else: packets for one line of
one SM keep their order only because they take one path. Any log2(uplinks) neighbouring line bits must
reach all uplinks, which `make -C hw/unittest/sm2sm run` checks. The places are the ones of a set function.

A DRAM bank function is five masks over the row number: add `VX_HASH_DRAM_BANK_3` in
`sw/common/vx_hash.h` with its `#elif`, and raise the limit in the check `HASH_DRAM_BANK_KNOWN`.
