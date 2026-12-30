#!/bin/bash
# In the tool image: preprocessed sources of one block (src/), and the design as elaborated by Verilator (tree/).
# The same shape is elaborated first with the RTL's STATIC_ASSERT checks on: a shape they refuse goes no further.
# usage: sources.sh OUT TOP BENCH "DEFINES" "PARAM=VALUE ..."
set -e
out=$1 top=$2 bench=$3 defines=$4 params=$5 here=$PWD; repo=$(realpath "$(dirname "$0")/../../..")
[ -f config.mk ] || "$repo/configure" --xlen=64 --tooldir="${TOOLDIR:-/opt}" > /dev/null

# preprocessed copy: PREFIX DEFINES; prints its directory
generate() {
  cd "$here/hw/syn/yosys"; rm -rf "$1_$top"
  make -s "$1_$top/src" GEN_FLAGS=-K PREFIX="$1" TOP_LEVEL_ENTITY="$top" EXTRA_CONFIGS="$2" \
    EXTRA_INCLUDE="$(for b in $bench; do printf -- '-I%s ' "$repo/hw/unittest/$b"; done)" > "$out/$1.log" 2>&1 \
    || { tail -20 "$out/$1.log" >&2; return 1; }
  echo "$PWD/$1_$top/src"
}
# elaboration: SRC TREE LOG
elaborate() {
  cd "$1"
  # packages that others import first
  local pk="" q; for q in VX_gpu_pkg VX_trace_pkg VX_tlb_pkg VX_fpu_pkg VX_dlmem_pkg VX_tcu_pkg VX_dxa_pkg; do [ -f $q.sv ] && pk="$pk $q.sv"; done
  for q in *_pkg.sv; do case " $pk " in *" $q "*) ;; *) pk="$pk $q";; esac; done
  # clock gates get their cell only later
  echo 'module VX_clockgate_has_no_library_cell (input clk_in, en, output clk_out); endmodule' > "$out/icg_later.v"
  verilator --json-only -Wno-fatal -Wno-lint -Wno-style --top-module "$top" $(for p in $params; do echo "-G$p"; done) \
    -y . +libext+.sv+.v -I. --Mdir "$2" $pk "$top.sv" "$out/icg_later.v" > "$3" 2>&1 || { grep -m 10 %Error "$3"; return 1; }
}

mkdir -p "$out/checks"
s=$(generate checked "$defines -DSTATIC_ASSERT_ELAB")
n=$(cat "$s"/*.sv "$s"/*.v | grep -c '\$error' || true)
[ "$n" -gt 0 ] || { echo "the shape checks of the RTL are not in the checked sources"; exit 1; }
elaborate "$s" "$out/checks" "$out/checks.log" || { echo "elaboration with the shape checks failed"; exit 1; }
# with -Wno-fatal a failed check is only a warning
! grep USERERROR "$out/checks.log" || { echo "SHAPE REFUSED by the checks above: $top $defines $params"; exit 1; }
echo "shape accepted: $n checks in the sources, those of the elaborated modules hold"
rm -rf "$s" "$out/checks"

s=$(generate layout "$defines")
rm -rf "$out/src" "$out/tree"; mkdir -p "$out/tree"; cp -r "$s" "$out/src"
elaborate "$out/src" "$out/tree" "$out/elaborate.log"
python3 "$repo/hw/syn/layout/ifslice.py" "$out/src"
