# one corner (CORNER); wires extracted at the temperature of tt
source $::env(FLOW)/common.tcl
set_multi_cpu_usage -localCpu $NCPU
setLibraryUnit -time 1ps -cap 1fF
# Memories without a qualified drawn macro: every path from or to one is reported by itself. LATE adds that many ps to their access time.
set prov {}; set f [open ram/marks.txt]
foreach x [split [read $f] \n] { if {[regexp {^(\S+): (.*)} $x -> n m] && ![string match "drawn *" $m]} { lappend prov $n } }
close $f
set LATE [expr {[info exists ::env(LATE)] ? $::env(LATE) : 0}]; set out sta_$CORNER
if {$LATE} {
  puts "LATE_PS $LATE"
  set out late_$CORNER; set libs {}
  foreach l $K(libs) {
    if {[file rootname [file tail $l]] in $prov} {
      set f [open $l]; set t [read $f]; close $f; set l $out.[file tail $l]; set f [open $l w]; set in 0
      foreach x [split $t \n] {
        if {[regexp {cell_(rise|fall)} $x]} { set in 1 } elseif {$in && [regexp {^(\s*")([^"]*)(".*)$} $x -> a v b]} {
          set w {}; foreach y [split $v ,] { lappend w [expr {$y+$LATE}] }
          set x "$a[join $w {, }]$b"; if {[string first \} $b] >= 0} { set in 0 }
        }
        puts $f $x }
      close $f }
    lappend libs $l }
  set K(libs) $libs
}
read_lib $K(libs)
read_verilog routed.v
set_top_module $TOP
read_sdc design.sdc
set_propagated_clock [get_clocks clk]
read_spef signoff.spef
setAnalysisMode -analysisType onChipVariation -cppr both
setDelayCalMode -SIAware true
report_annotated_parasitics > rpt/$out.annot.rpt
report_timing -path_group reg2reg -max_paths 5 -path_type full_clock -net > rpt/$out.reg2reg.rpt
report_timing -max_paths 1 > rpt/$out.all.rpt
report_timing -early -max_paths 1 > rpt/$out.hold.rpt
report_timing -early -path_group reg2reg -max_paths 5 -path_type full_clock -net > rpt/$out.hold_reg2reg.rpt
report_constraint -all_violators > rpt/$out.violators.rpt
set pc {}; foreach_in_collection c [get_cells -hierarchical *] { if {[get_property $c ref_name] in $prov} { lappend pc [get_property $c hierarchical_name] } }
puts "PROVISIONAL_MACROS [llength $pc]"
if {[llength $pc]} {
  report_timing -path_group reg2reg -from $pc -max_paths 5 -path_type full_clock -net > rpt/$out.prov_from.rpt
  report_timing -path_group reg2reg -to $pc -max_paths 5 -path_type full_clock -net > rpt/$out.prov_to.rpt
  # last, because it changes the constraints
  set_false_path -from [get_cells $pc]; set_false_path -to [get_cells $pc]
  report_timing -path_group reg2reg -max_paths 5 -path_type full_clock -net > rpt/$out.rest.rpt
}
stage sta
exit
