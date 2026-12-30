# Settings of every stage, all from the environment (run.sh).
foreach v {TOP PERIOD UTIL NCPU FLOW WORK KIT} { set $v $::env($v) }
set CORNER [expr {[info exists ::env(CORNER)] ? $::env(CORNER) : "tt"}]
source $FLOW/$KIT/kit.tcl
set s $K(scale)
lappend K(libs) {*}[glob -nocomplain $WORK/ram/$CORNER/*.lib]
lappend K(lefs) {*}[glob -nocomplain $WORK/ram/lef/*.lef]
set T0 [clock seconds]; set TL $T0
proc stage {n} { global T0 TL; set t [clock seconds]; puts "STAGE_DONE $n sec=[expr $t-$TL] total=[expr $t-$T0]"; set TL $t }
# the macros in the design, for the comparison with the elaborated RTL
proc macro_census {file names} {
  set count [dict create]; foreach x $names { dict incr count $x }
  set o [open $file w]; foreach x [lsort [dict keys $count]] { puts $o "$x [dict get $count $x]" }; close $o
}
