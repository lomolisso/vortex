#!/bin/bash
# One block from the RTL to timing after layout, in ASAP7. See README.md.
# usage, in an empty build folder:  run.sh BLOCK CLOCK_PS RESULT_DIR
#        UTIL=0.60  share of the core area filled by cells;  STAGES="syn pnr ext sta late"
#        FROM=dir   take the netlist of an earlier result and start at the layout; with STAGES="sta late" take its layout and wires
#        CORNER=tt  synthesise and lay out for setup at the typical corner (default ss, the slow one; with FROM the corner of that
#                   result); hold is always repaired at tt, ss and ff
#        LATE=100   ps more access time in stage late, for the memories that are not drawn and qualified
# Any stage that does not reach its last line, an empty or missing module, and any difference between the macros of the
# RTL, the netlist and the layout end the run with an error.
set -e -o pipefail
export FLOW="$(cd "$(dirname "$0")" && pwd)" KIT=${KIT:-asap7} PERIOD=$2 UTIL=${UTIL:-0.60} NCPU=${THREADS:-4} CORNER
[ -n "$CORNER" ] || CORNER=$([ -z "$FROM" ] || sed -n 's/^corner //p' "$FROM/run.txt"); CORNER=${CORNER:-ss}
block=$1 res=$3; [ -n "$res" ] || { sed -n 3,4p "$0"; exit 2; }
row=$(awk -F'\t' -v b="$block" 'NR > 1 && $1 == b' "$FLOW/blocks.tsv"); [ -n "$row" ] || { echo "no block $block in blocks.tsv"; exit 2; }
IFS=$'\t' read -r _ TOP bench shape defines params must one_port note <<< "$row"; [ "$params" = - ] && params=""
[ ! -e "$res/run.txt" ] || { echo "$res holds an earlier run"; exit 2; }
export TOP PARAMS=$params WORK=$PWD/layout TMPDIR=$PWD/layout/tmp; mkdir -p "$WORK/rpt" "$TMPDIR" "$res"; cd "$WORK"
[ -n "$SOURCE_ID" ] || SOURCE_ID="commit $(git -C "$FLOW" describe --always --dirty --abbrev=10 --exclude '*' 2> /dev/null || echo unknown)"
printf '%s\n' "block $block" "shape $shape" "note $note" "period $PERIOD" "corner $CORNER" "util $UTIL" "source $SOURCE_ID" "host $(hostname -s)" "started $(date '+%F %T')" > run.txt
finish() { rc=$?; cp -r run.txt times.txt rpt ram ./*.log design.sdc "$res/" 2>/dev/null || true; python3 "$FLOW/report.py" "$res" | tee "$res/line.txt"; exit $rc; }
trap finish EXIT

in_image() { (cd "$WORK/.." && $TOOL_IMAGE "$@"); }  # unquoted: a command with its arguments, or nothing
if [ -n "$FROM" ]; then
  STAGES=${STAGES:-pnr ext sta late}; echo "netlist $FROM" >> run.txt
  [ ! -s "$FROM/ram/expect.txt" ] || [ -d "$FROM/ram/ff" ] || { echo "$FROM has no memory files for ff: start again at the synthesis"; exit 1; }
  cp -r "$FROM/ram" "$FROM/design.sdc" .; cp "$FROM"/rpt/macros_* "$FROM"/rpt/syn_* rpt/; case " $STAGES " in
    *" pnr "*) gzip -dc "$FROM/netlist.v.gz" > netlist.v;;
    *) cp "$FROM"/rpt/* rpt/ 2> /dev/null || true; rm -f rpt/sta_* rpt/late_*; cp "$FROM/pnr.log" .; grep -E '^(pnr|ext) ok' "$FROM/times.txt" > times.txt
       for f in routed.v signoff.spef; do gzip -dc "$FROM/$f.gz" > $f; done;;
  esac
else
  in_image bash "$FLOW/sources.sh" "$WORK" "$TOP" "$bench" "$defines" "$params"
  in_image env KIT="$KIT" python3 "$FLOW/macros.py" "$WORK/tree" "$TOP" "$WORK/ram" "$must" "$one_port"
  rm -rf tree; cp ram/rtl/*.v src/; icg=$FLOW/../libs/icg/$KIT.v; [ ! -f "$icg" ] || cp "$icg" src/VX_clockgate_asic.v  # without it a gate stops synthesis
fi

source /etc/profile.d/lmod.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash
set +e; module load Synopsys_x86-64/2024 cadence/2024-08 > /dev/null 2>&1; source ~/pdks/setup_env.sh > /dev/null; set -e
export OA_UNSUPPORTED_PLAT=linux_rhel70_gcc93x LD_LIBRARY_PATH=$EDA_PDK_ROOT/extra_libs/usr/lib64:$LD_LIBRARY_PATH PATH=$EDA_PDK_ROOT/extra_bin:$PATH
python3 "$FLOW/$KIT/fix_techlef.py" ~/pdks/asap7/asap7sc7p5t_28/techlef_misc/asap7_tech_4x_201209.lef "$WORK/tech.lef"

# The tools return 0 after a Tcl error: a stage has passed when its last line is in the log.
stage() {
  local name=$1 last=$2 t0=$SECONDS ok=FAILED; shift 2
  "$@" > "$name.log" 2>&1 < /dev/null || true
  grep -q "^STAGE_DONE $last " "$name.log" && ok=ok
  echo "$name $ok $((SECONDS - t0)) s" | tee -a times.txt
  cp -r rpt times.txt "$name.log" "$res/"
  [ $ok = ok ] || { grep -E '^(ERROR|Error|\*\*ERROR)' "$name.log" | head -20; tail -5 "$name.log"; return 1; }
}
census() {
  awk '{print $1, $2}' ram/expect.txt | sort > rpt/macros_rtl.txt
  sort "rpt/$1" | diff rpt/macros_rtl.txt - > "rpt/$1.diff" || { echo "$1: macros differ from the RTL (< RTL, > found)"; cat "rpt/$1.diff"; return 1; }
}
for s in ${STAGES:-syn pnr ext sta late}; do case $s in
  syn) stage syn write genus -batch -no_gui -files "$FLOW/syn.tcl" -log genus_int; census macros_syn.txt; gzip -c netlist.v > "$res/netlist.v.gz";;
  pnr) stage pnr checks innovus -batch -no_gui -files "$FLOW/pnr.tcl" -log innovus_int
       # -L: the links of a saved design end in the job folder, which is deleted
       cp -rL final.enc final.enc.dat "$res/"; gzip -c routed.v > "$res/routed.v.gz"; census macros_pnr.txt; rm -rf floorplan.enc* place.enc* route.enc*;;
  ext) stage ext extract innovus -batch -no_gui -files "$FLOW/ext.tcl" -log ext_int; gzip -c signoff.spef > "$res/signoff.spef.gz";;
  sta) for c in tt ss ff; do LATE=0 CORNER=$c stage sta_$c sta tempus -batch -no_gui -files "$FLOW/sta.tcl" -log tempus_int; done;;
  late) if grep -qvE '^[^:]+: drawn ' ram/marks.txt; then for c in tt ss; do LATE=${LATE:-100} CORNER=$c stage late_$c sta tempus -batch -no_gui -files "$FLOW/sta.tcl" -log tempus_int; done; fi;;
  *) echo "no stage $s"; exit 2;;
esac; done
