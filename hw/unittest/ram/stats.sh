#!/bin/bash
# Use counters of the memories: a known access pattern against counts worked out by hand.
set -e
out=$1; rm -rf "$out"; mkdir -p "$out"
here=$(cd "$(dirname "$0")" && pwd)
"$VERILATOR" --binary --assert -DSIMULATION -DNDEBUG -DRAM_STATS -Wno-fatal -Wno-lint -Wno-style --x-initial unique \
    -I"$RTL_DIR" -I"$RTL_DIR/libs" -I"$here" --top-module stats_bench --Mdir "$out/obj" -o bench \
    stats_bench >"$out/build.log" 2>&1 || { tail -30 "$out/build.log"; exit 1; }
"$out/obj/bench" "+ram_stats=$out/counts" >"$out/run.log"
"$RTL_DIR/../scripts/ram_stats.py" "$out/counts" --banks
"$RTL_DIR/../scripts/ram_stats.py" "$out/counts" --tsv | awk -F'\t' -v OFS='\t' '
    {n = split($2, p, "."); print (NR == 1) ? "instance" : p[n], $3, $12, $13, $14, $15, $16, $17}' >"$out/seen.tsv"
{ head -1 "$out/seen.tsv"; tail -n +2 "$out/seen.tsv" | LC_ALL=C sort; } >"$out/sorted.tsv"
diff "$here/stats_expect.tsv" "$out/sorted.tsv"
echo "stats: the counts of $(tail -n +2 "$here/stats_expect.tsv" | wc -l) banks are exact"
