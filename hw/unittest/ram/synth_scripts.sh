#!/bin/bash
# Dry run of the synthesis scripts: the repository's own rules with a DC, a yosys and a preprocessor that only pretend.
# No memory may become flip-flops unasked, no build folder may be reused for another backend or table, and a tool that
# stops must stop the build. The arrays that become flip-flops are counted by the real yosys at the end.
#   synth_scripts.sh <hw/syn of the build tree> <source tree> <output folder> <OpenSTA, as Tcl interpreter> <yosys> <sv2v>
set -u
syn=$1 home=$2 out=$3 tcl=$4 real_yosys=$5 sv2v=$6
unset MAKEFLAGS MFLAGS MAKELEVEL RAM_BACKEND RAM_TABLES RAM_HAVE SRAM_DB
rm -rf "$out"; mkdir -p "$out/bin"; out=$(cd "$out" && pwd)
bad=0

cat > "$out/bin/verilator" <<'X'
#!/bin/bash
cat "${@: -1}"
X
# What DC does: a script that ends leaves with its own exit code; one that is stopped falls to the prompt.
cat > "$out/bin/dc_shell" <<'X'
#!/bin/bash
echo "backend=$RAM_BACKEND libs=$MEM_LIBS bb=$BB_MODULES made=$(sed -n 's/^\/\/ Backend: //p' src/VX_ram_array.v)" >> "$CALLS"
mkdir -p out reports
prompt() { read -r line; [ "$line" = "exit 1" ] && exit 1; exit 0; }
case ${FAKE:-} in
stop) prompt ;;
none) exit 0 ;;
esac
# the registers of chk_half in flops_top.sv
bits() { local i j; for ((i = 0; i < $2; i++)); do for ((j = 0; j < $3; j++)); do echo "$1[$i][$j]"; done; done; }
[ "${FAKE:-}" = net ] || { bits bad/g_banks[0].g_flops.ram_flops/ram_reg 512 33; [ "$RAM_BACKEND" != flops ] || bits good/m/g_asic.g_bank[0].array/mem_reg 512 32; } > reports/registers.txt
echo "Number of sequential cells: $(wc -l < reports/registers.txt)" > reports/area.rpt
case ${FAKE:-} in
regs) exit 0 ;;
blind) : > reports/registers.txt ;;
mute) : > reports/area.rpt ;;
comb) : > reports/registers.txt; echo "Number of sequential cells: 0" > reports/area.rpt ;;
esac
echo "module $TOP (); sram_512x32_1rw_w4 m (); endmodule" > "out/$TOP.mapped.v"
[ "${FAKE:-}" != late ] || prompt
X
cat > "$out/bin/yosys" <<'X'
#!/bin/bash
case ${FAKE:-} in
stop) exit 1 ;;
none) exit 0 ;;
esac
sed -n 's/^write_[a-z]*.* \([^ ]*\)$/\1/p' "$3" | while read -r f; do echo '{"modules": {"chk": {"cells": {}, "netnames": {}}}}' > "$f"; done
X
cat > "$out/bin/sta" <<'X'
#!/bin/bash
[ "${FAKE:-}" = sta ] || { echo "STA done."; }
exit 0
X
chmod +x "$out"/bin/*
export PATH=$out/bin:$PATH VERILATOR=$out/bin/verilator YOSYS=$out/bin/yosys STA=$out/bin/sta CALLS=$out/calls

say() { if [ "$1" = 0 ]; then echo "ok: $2"; else echo "FAILED: $2"; tail -8 "$out/log" | sed 's/^/    /'; bad=1; fi; }
# expect <0 or fail> <what> <options of the DC flow>
expect() {
    local want=$1 what=$2 rc=0; shift 2
    : > "$CALLS"
    make -C "$syn/synopsys" PREFIX="$out/dc" TOP_LEVEL_ENTITY=chk "$@" > "$out/log" 2>&1 || rc=$?
    if [ "$want" = 0 ]; then [ $rc = 0 ]; else [ $rc != 0 ]; fi
    say $? "$what"
}
called() { local got; got=$(cat "$CALLS"); [ "$got" = "$1" ]; say $? "  DC sees: $1"; [ "$got" = "$1" ] || echo "    but: $got"; }
last() { grep -v 'make.*: \(Leaving\|Entering\)' "$out/log" | tail -1 | grep -q "$1"; say $? "  last line: $1"; }
age() { stat -c %y "$out/dc_chk/sources.txt"; }
macros=$home/hw/syn/sram/macros.tsv
touch "$out/a.db"
real="RAM_BACKEND=provisional SRAM_DB=$out/a.db"

expect fail "no backend named"                            synthesis
called ""
expect fail "a backend that does not exist"               synthesis RAM_BACKEND=flop
called ""
expect 0    "macros"                                      synthesis $real RAM_TABLES="$macros"
called "backend=provisional libs=$out/a.db bb= made=provisional"
last "RAM_BACKEND=provisional: 1 memory arrays with 16896 bits became flip-flops"
before=$(age)
expect 0    "the same again"                              synthesis $real RAM_TABLES="$macros"
[ "$before" = "$(age)" ]; say $? "  sources kept"
expect 0    "the same folder, now flip-flops"             synthesis RAM_BACKEND=flops
called "backend=flops libs= bb= made=flops"
grep -q "memory: bad/g_banks.*ram_flops/ram: 512 x 33: 16896 bits in flip-flops" "$out/log"; say $? "  names the array"
last "RAM_BACKEND=flops: 2 memory arrays with 33280 bits became flip-flops"
expect 0    "the same folder, now an estimate"            synthesis-estsram
called "backend=estimate libs= bb=VX_dp_ram_asic,VX_sp_ram_asic,VX_ram_array made=estimate"
last "RAM_BACKEND=estimate: 1 memory arrays with 16896 bits became flip-flops"
expect 0    "an estimate, no clock-gate cell"             synthesis-estsram ICG_MAP=
grep -q "VX_clockgate_has_no_library_cell" "$out/dc_chk/src/VX_clockgate_asic.v"; say $? "  only memories lose their contents: a clock gate still stops DC"
expect 0    "the same folder, flip-flops by target"       synthesis-nosram
called "backend=flops libs= bb= made=flops"
last "2 memory arrays with 33280 bits became flip-flops"
expect 0    "the same folder, back to macros"             synthesis $real RAM_TABLES="$macros"
called "backend=provisional libs=$out/a.db bb= made=provisional"
grep -q "g_sm_array" "$out/dc_chk/src/VX_ram_array.v"; say $? "  the table's memory is there"
cp "$macros" "$out/table.tsv"
expect 0    "a copy of the table"                         synthesis $real RAM_TABLES="$out/table.tsv"
sed -i '/^sm_array\t/d' "$out/table.tsv"
expect 0    "a changed table under the same name"         synthesis $real RAM_TABLES="$out/table.tsv"
! grep -q "g_sm_array" "$out/dc_chk/src/VX_ram_array.v"; say $? "  the memory it no longer has is gone"
expect fail "a table that does not exist"                 synthesis $real RAM_TABLES="$out/none.tsv"
expect 0    "the right table again"                       synthesis $real RAM_TABLES="$macros"
grep -q "g_sm_array" "$out/dc_chk/src/VX_ram_array.v"; say $? "  its memory is back"

expect 0    "the netlist holds the table's macros"        synthesis $real RAM_TABLES="$home/hw/unittest/ram/shapes.tsv" RAM_HAVE=b_masked=1
grep -q "memory: bad/g_banks.*ram_flops/ram: 512 x 33: 16896 bits in flip-flops" "$out/log"; say $? "  names the array in flip-flops"
last "PASSED: 1 macros in chk; .*1 memory arrays with 16896 bits became flip-flops"
expect fail "the netlist holds other macros"              synthesis $real RAM_TABLES="$home/hw/unittest/ram/shapes.tsv" RAM_HAVE=b_masked=2
FAKE=stop expect fail "DC stops, an old netlist is there" synthesis $real
FAKE=late expect fail "DC stops after the netlist"        synthesis $real
FAKE=none expect fail "DC writes nothing"                 synthesis $real
# one guard each: the other file is new, so only the missing one can stop the flow
expect 0    "both files are there again"                  synthesis $real
FAKE=regs expect fail "DC writes no netlist, an old one is there"        synthesis $real
expect 0    "both files are there again"                  synthesis $real
FAKE=net expect fail "DC writes no register list, an old one is there"   synthesis $real
FAKE=blind expect fail "DC finds no register, the design has some"       synthesis $real
grep -q "names no register, .* has 16896 sequential cells" "$out/log"; say $? "  says so"
FAKE=mute expect fail "the area report counts nothing"                   synthesis $real
FAKE=comb expect 0 "a design without registers"                          synthesis $real
last "0 memory arrays with 0 bits became flip-flops"

# project.tcl itself, up to its first DC command
tcl() {
    local want=$1; shift
    (cd "$out/dc_chk" && env TOP=chk SRC_FILE=sources.txt TOOL_DIR="$home/hw/scripts" "$@" "$tcl" "$home/hw/syn/synopsys/project.tcl") > "$out/log" 2>&1
    grep -q -- "$want" "$out/log"; say $? "project.tcl, ${*:-no backend}: $want"
}
tcl "made for RAM_BACKEND 'provisional', this run asks for ''"
tcl "made for RAM_BACKEND 'provisional', this run asks for 'flops'" RAM_BACKEND=flops
tcl "Set LIB_ROOT or LIB_TGT" RAM_BACKEND=provisional

yosys() {
    local want=$1 what=$2 rc=0
    make -C "$syn/yosys" timing PREFIX="$out/ys" TOP_LEVEL_ENTITY=chk PDK=nangate45 DUT_FILELIST="$out/chk.f" > "$out/log" 2>&1 || rc=$?
    if [ "$want" = 0 ]; then [ $rc = 0 ]; else [ $rc != 0 ] && grep -q "$want" "$out/log"; fi
    say $? "yosys flow: $what"
}
echo "module chk (); endmodule" > "$out/chk.v"; echo "$out/chk.v" > "$out/chk.f"
FAKE=sta  yosys "OpenSTA stopped"  "OpenSTA stops in its script"
FAKE=none yosys "yosys wrote no"   "yosys writes no netlist, an old one is there"
FAKE=stop yosys "Error"            "yosys stops"

# the real yosys on memories that become flip-flops, some in a wrapper and some not
real() {
    local blackboxes=$1 want=$2 rc=0
    RUN_MAP=0 make -C "$syn/yosys" synthesis YOSYS="$real_yosys" PREFIX="$out/real" TOP_LEVEL_ENTITY=chk_bare PDK=nangate45 \
        DUT_FILELIST="$out/bare.f" BB_MODULES="$blackboxes" > "$out/log" 2>&1 || rc=$?
    [ $rc = 0 ]; say $? "yosys counts, black boxes: ${blackboxes:-none}"
    last "$want"
}
lib=$home/hw/rtl/libs
mkdir -p "$out/no_mem"; python3 "$home/hw/syn/sram/ram_table.py" gen --backend flops --out "$out/no_mem" "$macros"
"$sv2v" -DSYNTHESIS -DASIC -DYOSYS -DNDEBUG -I"$syn/.." -I"$syn/../../sw" -I"$home/hw/rtl" -I"$lib" "$home/hw/unittest/ram/flops_top.sv" \
    "$lib/VX_ram.sv" "$lib/VX_ram_flops.sv" "$out"/no_mem/*.v > "$out/bare.v" 2> "$out/log"
say $? "sv2v"
echo "$out/bare.v" > "$out/bare.f"
real VX_ram_array "5 memory arrays with 25216 bits became flip-flops; 1 other registers of 2048 bits or more with 2520 bits"
grep -q "memory: half/bad/.*ram: 512 x 33: 16896 bits in flip-flops" "$out/log"; say $? "  names the array in a wrapper"
grep -q "memory: big: 64 x 32: 2048 bits in flip-flops" "$out/log"; say $? "  names the array without a wrapper"
grep -q "memory: g_twin.*\.twin/ram: 64 x 33, 2 times: 4224 bits in flip-flops" "$out/log"; say $? "  adds up the copies of an array"
grep -q "memory: grid: .*: 2048 bits in flip-flops" "$out/log"; say $? "  names the array with two dimensions"
# no_mem/VX_ram_array.v calls itself a black box, whatever BB_MODULES says; without that it is a third array
sed -i 's/(\*[^*]*blackbox[^*]*\*)//' "$out/bare.v"; ! grep -q blackbox "$out/bare.v"; say $? "no black box left"
real "" "6 memory arrays with 41600 bits became flip-flops; 1 other registers of 2048 bits or more with 2520 bits"
exit $bad
