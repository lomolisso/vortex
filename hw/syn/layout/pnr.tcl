source $::env(FLOW)/common.tcl
setMultiCpuUsage -localCpu $NCPU
set o [open mmmc.tcl w]
puts $o "create_constraint_mode -name func -sdc_files design.sdc"
# Setup is optimised at CORNER, hold at every corner that sta checks: a short path that holds at one corner can fail at another.
foreach c {tt ss ff} {
  puts $o "create_library_set -name ls_$c -timing \{[concat [kit_libs $c] [glob -nocomplain $WORK/ram/$c/*.lib]]\}"
  puts $o "create_rc_corner -name rc_$c -T [kit_temp $c] -qx_tech_file $K(qrc)"
  puts $o "create_delay_corner -name dc_$c -library_set ls_$c -rc_corner rc_$c"
  puts $o "create_analysis_view -name $c -constraint_mode func -delay_corner dc_$c" }
puts $o "set_analysis_view -setup $CORNER -hold {tt ss ff}"
close $o
setLibraryUnit -time 1ps -cap 1fF
set init_lef_file $K(lefs); set init_verilog netlist.v; set init_top_cell $TOP; set init_design_settop 1
set init_pwr_net $K(pwr); set init_gnd_net $K(gnd); set init_mmmc_file mmmc.tcl
init_design
setDesignMode -process $K(node) -topRoutingLayer $K(maxlayer) -bottomRoutingLayer $K(minlayer) -flowEffort standard
# before ccopt_design: set later, its latency update covers one side only and setup gains a false margin
setAnalysisMode -analysisType onChipVariation -cppr both
createBasicPathGroups
# Sign-off timing found up to 7 ps less hold slack than the optimiser (L2 bank, ff), so aim higher than zero by more than that.
# In ns whatever the library unit.
setOptMode -holdTargetSlack 0.010
foreach p $K(dont_use) { catch {setDontUse $p true} }
foreach {pin net} $K(pg_pins) { globalNetConnect $net -type pgpin -pin $pin -inst * -override }
globalNetConnect $K(pwr) -type tiehi -inst *; globalNetConnect $K(gnd) -type tielo -inst *
stage init
source $FLOW/floorplan.tcl
saveDesign floorplan.enc
stage floorplan
setTieHiLoMode -cell $K(tie)
setNanoRouteMode -routeTopRoutingLayer $K(maxlayer) -routeBottomRoutingLayer $K(minlayer) -routeWithTimingDriven true -routeWithSiDriven true
place_opt_design
addTieHiLo
saveDesign place.enc
timeDesign -preCTS -outDir rpt/prects
stage place
set_ccopt_property buffer_cells $K(cts_buf); set_ccopt_property inverter_cells $K(cts_inv)
if {[llength $K(icg)]} { set_ccopt_property clock_gating_cells $K(icg) }
create_ccopt_clock_tree_spec
ccopt_design
optDesign -postCTS -hold
report_ccopt_skew_groups -file rpt/skew.rpt
timeDesign -postCTS -outDir rpt/postcts
stage cts
routeDesign -globalDetail
saveDesign route.enc
stage route
# the medium extractor misses much of the coupling: repair with the one that signs off
setExtractRCMode -engine postRoute -effortLevel signoff -coupled true
optDesign -postRoute -setup -hold
addFiller -cell $K(fill) -prefix FILL
setNanoRouteMode -routeWithTimingDriven false -routeWithSiDriven false
ecoRoute
stage postroute_opt
# strap ends cut off by a macro hang on nothing; only now, with all cells in place, is it known which ends those are
editTrim -nets [list $K(pwr) $K(gnd)]
for {set i 0} {$i < 6} {incr i} {
  clearDrc
  verify_drc -limit 1000000 -report rpt/drc.rpt
  set f [open rpt/drc.rpt]; set t [read $f]; close $f
  set left [regexp -all -line {^Bounds} $t]; puts "DRC_LEFT round $i $left"
  if {!$left || $i == 5} { break }
  if {$i < 2} { ecoRoute -fix_drc; continue }
  # the router's own repair stalls on some nets: route them from nothing
  deselectAll
  foreach n [lsort -unique [lmap {a b} [regexp -all -inline {Regular (?:Wire|Via) of Net (\S+)} $t] {set b}]] {
    set p [dbGetNetByName $n]; dbSelectObj [dbGet $p.wires]; dbSelectObj [dbGet $p.vias] }
  editDelete -selected
  ecoRoute
}
verifyConnectivity -type regular -error 1000000 -report rpt/conn.rpt
verifyConnectivity -type special -noAntenna -error 1000000 -report rpt/conn_power.rpt
checkPlace rpt/checkplace.rpt
reportWire rpt/wire.rpt
set mn {}; set ma 0.0; set ca 0.0
foreach q [dbGet top.insts.cell] { set a [expr [dbGet $q.size_x]*[dbGet $q.size_y]]
  if {[dbGet $q.baseClass] eq "block"} { lappend mn [dbGet $q.name]; set ma [expr $ma+$a] } elseif {[dbGet $q.subClass] ne "coreSpacer"} { set ca [expr $ca+$a] } }
macro_census rpt/macros_pnr.txt $mn
puts "AREA cells_um2=[expr $ca/($s*$s)] macros_um2=[expr $ma/($s*$s)] die_um2=[expr $dx*$dy/($s*$s)]"
summaryReport -noHtml -outfile rpt/summary.rpt
saveNetlist routed.v
saveDesign final.enc
stage checks
exit
