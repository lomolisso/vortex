# Traffic counters

Accesses and bytes at every level of the memory system, with the same names and the same definitions in SimX and in the RTL. `sim/common/traffic_stats.h` holds the definitions; both models call it. The counters only watch: no cycle of either model depends on them.

```
ci/blackbox.sh --driver=simx --app=sgemm --traffic_stats=simx.tsv      # table of one run
ci/blackbox.sh --driver=rtlsim --app=sgemm --traffic_stats=rtl.tsv     # builds the RTL with -DTRAFFIC_STATS
hw/scripts/traffic_stats.py simx.tsv rtl.tsv                           # side by side, with the limits
```

## What counts, and when

An access counts in the cycle in which the level takes it (valid and ready).

| Level | Where | Clients | Bytes of a read | Bytes of a write or atomic |
|---|---|---|---|---|
| `sm_mem` SM memory port | the requests to the SM's array | `lsu` (shared memory), `l1` (L1 lines held in the array), `tensor`, `tma` (also the lines of another SM's multicast), `sm2sm`, `cp_async`, `l1_fill` | `lsu`, `l1`: enabled bytes of the lanes; the others: whole rows | enabled bytes |
| `l1` | the global requests of the load/store unit to the L1 | `lsu` | enabled bytes of the lanes | enabled bytes |
| `sm_port` | the requests of one SM to the L2, at the L1 and at the copy engine, whichever port takes them | `l1`, `tma` | touched sectors x 32 | enabled bytes |
| `sm2sm` | the requests of one SM to other SMs, where its port on that network takes them | `request`, `tma` (the copy engine's lines) | enabled bytes | enabled bytes |
| `partlink` | the link between partitions | set by `partlink` and `xbar` | not built | not built |
| `l2` | the requests to the L2, one per block; with the crossbars (`VX_CFG_NOC_XBAR_ENABLE`) the request packets that a slice takes, at their last flit, and a packet for another partition counts only at its home | `sm`, `walker` (page tables) | touched sectors x 32 | enabled bytes |
| `dram` | the requests of the L2 to the memory, one per block | `l2` | touched sectors x 32 | enabled bytes |

- **Class.** `read`, `write`, `atomic`, `other`. A compare-and-swap is one access although it takes two beats at the array. Barrier operations on the shared memory are atomics. Fences, flushes and invalidations are `other`: they are counted and carry no bytes.
- **`wire`.** At `sm_port`, what the request occupies on the SM's link: 32 bytes per flit, one flit for a read or an atomic, one per touched sector for a write and one more for the mask if a sector is partial. Elsewhere the touched sectors x 32.
- **Other partition.** The bytes whose home is not the partition of the requester. It is computed from the address and the requester's partition, for any number of partitions; no request carries a bit for it. A level whose unit serves all partitions (DRAM) shows `-`.
- **Slice.** `sm_mem`, `l1`, `sm_port` and `sm2sm` see addresses as the program has them. Requests are turned to their place in memory once, where they enter the shared memory side (docs/address_hashing.md), so the line counters of `l2` and `dram` see places: the counters hash the address in front of that point and take the slice from the place behind it, with the C++ form of the hardware's function. A packet names its home and slice itself. `busiest slice` is the load of the busiest slice over the average.
- **Launches.** Counts start when the launch's argument address arrives, because the copy engine reads the arguments at once, before the start on the RTL. They end with the launch. The write-back of the caches after a launch is kept apart (`after`). They add up over the run.
- **Rate.** Bytes per SM cycle between the moments when 30 % and 80 % of the bytes of the launch had passed, all units of a level together: tests that work within the L2 fill it first, with up to a quarter of the bytes. The row also holds the rates of the two halves of that window; the level tests say when they are more than 5 % apart, because then something else than the level's rate was measured (a start, an end, a change of phase). Compared only when that takes at least 512 cycles.
- **Not built.** A level without counters in a build is printed as `not built`, never as 0, and never passes a comparison.

There is no hit rate for writes of the L1. The L1 writes through and does not allocate, so a write costs the same whether the line is there or not. The old `write misses` counter never moved in either model and has no meaning here.

## Reads that another partition served

SimX also keeps, per partition, one tag array of the size, ways and replacement of the partition's L2, and feeds it with the blocks that the partition reads from the others (`sim/simx/shadow_tags.h`). It shows what a copy in the own L2 would hit and how many bytes the link would not have carried, split into lines that nobody wrote later in the launch and lines that somebody did. A write by another partition and every atomic drop the copy. No request waits for these tags.

## File

Tab separated, one row per fact. `shape name value`: widths and counts of the design, from which `hw/scripts/traffic_stats.py` and the tests derive what a level can carry. `level name`: this build counts the level. Then per launch `count`, `rate`, `slice`, `channel`, `shadow` and `launch n cycles`. `channel launch phase number class bytes` are the whole sectors of the `dram` level by the channel of their place. With the counters on, the DRAM model prints what each of its channels moved over the whole run (`PERF: dram-channel`), and every level test wants the two equal; the test `hashes` does it with all address hashes at 1 and with lines that belong to one slice.

## Recorded rates

`ci/level_tests.py propose DIR` prints what a run of the level tests gives for `ci/level_rates.tsv`: design (a hash of the `shape` rows), test, model, level, client, class, bytes, rate. A stream of less than a tenth of the test's largest one gets no rate. Lines enter that file only by a person's decision. A later run of the same design fails when bytes differ by more than 1 %, a rate is more than 2 % lower or a latency more than 2 % higher; without lines for the design nothing is compared and the report says so.
