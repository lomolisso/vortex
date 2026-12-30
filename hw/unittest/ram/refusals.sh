#!/bin/bash
# What VX_ram must refuse at elaboration, each with the name of the reason.
set -u
out=$1; mkdir -p "$out"
here=$(cd "$(dirname "$0")" && pwd)
bad=0
table() { python3 "$here/../../syn/sram/ram_table.py" gen --backend provisional --out "$out" --views "$out" "$here/shapes.tsv" >/dev/null; }
table || exit 1

# expect <reason, or "builds"> <top> <options>
expect() {
    local reason=$1 top=$2; shift 2
    local log=$out/log
    if "$VERILATOR" --lint-only -DSIMULATION -Wno-fatal -Wno-lint -Wno-style -I"$RTL_DIR" -I"$RTL_DIR/libs" -I"$out" --top-module "$top" "$top" "$@" >"$log" 2>&1; then
        if [ "$reason" = builds ]; then echo "ok: builds: $top $*"; else echo "FAILED: built, expected $reason: $top $*"; bad=1; fi
    elif [ "$reason" != builds ] && grep '%Error' "$log" | grep -q "$reason"; then echo "ok: $reason: $top $*"
    else echo "FAILED: expected $reason: $top $*"; head -20 "$log"; bad=1; fi
}
expect builds                                   VX_ram -GSIZE=128 -GDATAW=32
expect builds                                   VX_ram -GSIZE=32 -GDATAW=32 -GLATENCY=0
expect builds                                   VX_ram -GSIZE=128 -GDATAW=32 -GLATENCY=0 '-GSTORE="FLOPS"'
expect builds                                   VX_ram -GSIZE=128 -GDATAW=32 '-GSTORE="FLOPS"' '-GCOLLISION="OLD"'
expect refuses_asynchronous_read_of_sram        VX_ram -GSIZE=128 -GDATAW=32 -GLATENCY=0
expect refuses_old_data_from_sram               VX_ram -GSIZE=128 -GDATAW=32 '-GCOLLISION="OLD"'
expect refuses_new_data_of_masked_sram          VX_ram -GSIZE=128 -GDATAW=32 -GMASKW=4 '-GCOLLISION="NEW"'
expect refuses_bad_parameter                    VX_ram -GSIZE=128 -GDATAW=32 -GLATENCY=4
expect refuses_bad_parameter                    VX_ram -GSIZE=128 -GDATAW=32 -GINTERVAL=3
expect refuses_bad_parameter                    VX_ram -GSIZE=128 -GDATAW=32 -GMASKW=5
expect refuses_bad_parameter                    VX_ram -GSIZE=128 -GDATAW=32 '-GPORTS="2RW"'
expect refuses_bad_parameter                    VX_ram -GSIZE=128 -GDATAW=32 '-GPORTS="1RW"' '-GCOLLISION="NEW"'
expect builds                                   VX_fifo_ram -GDEPTH=128 -GDATAW=32
expect refuses_less_than_one_push_and_pop       VX_fifo_ram -GDEPTH=128 -GDATAW=32 -GROW=1
expect refuses_less_than_one_push_and_pop       VX_fifo_ram -GDEPTH=128 -GDATAW=32 -GINTERVAL=2 -GROW=2
expect builds                                   VX_ram -DASIC -GSIZE=512 -GDATAW=32 -GMASKW=4 '-GPORTS="1RW"'
expect shape_has_no_macro                       VX_ram -DASIC -GSIZE=512 -GDATAW=33 '-GPORTS="1RW"'
expect shape_has_no_macro                       VX_ram -DASIC -GSIZE=512 -GDATAW=32 -GMASKW=2 '-GPORTS="1RW"'
expect shape_has_no_macro                       VX_ram -DASIC -GSIZE=512 -GDATAW=32 -GMASKW=4 '-GPORTS="1R1W"'
expect builds                                   VX_ram -DASIC -GSIZE=32 -GDATAW=33
exit $bad
