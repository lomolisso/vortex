#!/bin/bash
# Two configurations in one build folder: blackbox.sh and the driver Makefiles
# take turns, a --nohup build does not wait, and pytest refuses xdist workers.
# Run from a configured build tree.
set -u
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
rc=0
check() { if [ "$2" -eq 0 ]; then echo "ok: $1"; else echo "FAILED: $1"; rc=1; fi; }
bb() { ./ci/blackbox.sh --driver=simx --app=demo --args=-n4 "$@"; }
perf() { grep -a '^PERF: instrs=' "$1"; }
lock=sw/runtime/.build.lock

for t in 16 32; do bb --threads=$t > "$tmp/alone$t" 2>&1; check "$t threads alone" $?; done
[ -n "$(perf "$tmp/alone16")" ] && [ "$(perf "$tmp/alone16")" != "$(perf "$tmp/alone32")" ]
check "the two configurations differ in cycles" $?

bb --threads=16 > "$tmp/both16" 2>&1 & a=$!
bb --threads=32 > "$tmp/both32" 2>&1 & b=$!
wait $a; check "16 threads beside 32" $?
wait $b; check "32 threads beside 16" $?
for t in 16 32; do
    [ "$(perf "$tmp/alone$t")" = "$(perf "$tmp/both$t")" ]; check "$t threads: same cycles as alone" $?
done
[ "$(cat "$tmp/both16" "$tmp/both32" | grep -c 'blackbox: waiting for')" -eq 1 ]
check "exactly one of the two waited" $?

# With the folder held by someone else. The driver is built beforehand, so that
# only the lock can keep the second make from ending in time.
make -C sw/runtime/simx > "$tmp/make" 2>&1; check "a direct driver build" $?
timeout 60 make -C sw/runtime/simx > "$tmp/make" 2>&1
check "the same build again has nothing left to compile" $?
exec 8>>$lock; flock 8
timeout 60 make -C sw/runtime/simx > "$tmp/make" 2>&1 8>&-; [ $? -eq 124 ]
check "a direct driver build waits" $?
timeout 600 ./ci/blackbox.sh --driver=simx --app=demo --args=-n4 --threads=16 --nohup > "$tmp/nohup" 2>&1 8>&-
check "a --nohup build does not wait" $?
exec 8>&-
timeout 600 make -C sw/runtime/simx > "$tmp/make" 2>&1
check "the direct build goes on once the folder is free" $?

if python3 -c "import xdist" 2>/dev/null; then
    python3 -m pytest ci --collect-only -q -n 2 > "$tmp/xdist" 2>&1
    [ $? -eq 4 ] && grep -q "share this tree's build folder" "$tmp/xdist"
    check "pytest refuses xdist workers" $?
else
    echo "NOT CHECKED: pytest-xdist is not installed, so -n does not exist here"
fi
[ $rc -eq 0 ] || tail -n 15 "$tmp"/*
exit $rc
