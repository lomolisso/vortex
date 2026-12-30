#!/bin/bash
# Builds and runs queue_walk.cpp for every latency, interval and row the queue accepts.
set -u
out=$1; mkdir -p "$out"
here=$(cd "$(dirname "$0")" && pwd)
export here out

# one <traffic cycles, 0: walk> <parameters>
one() {
    local cycles=$1; shift
    local name; name=$(echo "$*" | tr -d ' -'); local dir=$out/$name
    if ! "$VERILATOR" --cc --exe --build --assert -DSIMULATION -DNDEBUG -Wno-fatal -Wno-lint -Wno-style -O3 --x-initial unique --x-assign unique \
         -I"$RTL_DIR" -I"$RTL_DIR/libs" -I"$here" "$@" --top-module queue_walk --Mdir "$dir" -o walk \
         -CFLAGS -O2 "$here/queue_walk.cpp" queue_walk >"$dir.log" 2>&1; then
        echo "FAILED: does not build: $*"; tail -20 "$dir.log"; return 1
    fi
    local text; text=$("$dir/walk" "$cycles" 2>&1); local rc=$?
    if [ $rc = 0 ]; then echo "ok: $* : $text"; else echo "FAILED: $* : $text"; fi
    return $rc
}
export -f one

for l in 1 2 3; do for i in 1 2; do
    for row in 2 4 8; do [ $row -ge $((2 * i)) ] || continue
        echo "one 0 -GDEPTH=$((row * 2)) -GROW=$row -GLATENCY=$l -GINTERVAL=$i"
        echo "one 0 -GDEPTH=$((row * 4)) -GROW=$row -GLATENCY=$l -GINTERVAL=$i"
    done
    echo "one 3000000 -GWHOLE=1 -GDEPTH=64 -GDATAW=32 -GLATENCY=$l -GINTERVAL=$i"
    echo "one 3000000 -GWHOLE=1 -GDEPTH=1024 -GDATAW=77 -GLATENCY=$l -GINTERVAL=$i"
done; done > "$out/list"
xargs -a "$out/list" -d '\n' -P "${THREADS:-4}" -I{} bash -c '{}' > "$out/result"
grep -v '^ok' "$out/result"
echo "queue_walk: $(grep -c '^ok' "$out/result") of $(wc -l < "$out/list") pass, $(grep -o '[0-9]* steps' "$out/result" | awk '{s += $1} END {print s}') steps walked"
[ "$(grep -c '^ok' "$out/result")" = "$(wc -l < "$out/list")" ]
