source $::env(FLOW)/common.tcl
source $FLOW/sdc.tcl
set_db max_cpus_per_server $NCPU
set_db information_level 3
set_db library $K(libs)
set_db lef_library $K(lefs)
set_db qrc_tech_file $K(qrc)
set_db hdl_max_loop_limit 100000
foreach p $K(dont_use) { catch {set_db [get_db lib_cells */$p] .avoid true} }
set_db lp_insert_clock_gating [expr {[llength $K(icg)]>0}]
set_db hdl_unconnected_value 0
# packages first, in the order of their imports, then interfaces, then modules
set d $WORK/src; set_db init_hdl_search_path $d
set p1 {}; foreach q {VX_gpu_pkg VX_trace_pkg VX_tlb_pkg VX_fpu_pkg VX_dlmem_pkg} { if {[file exists $d/$q.sv]} { lappend p1 $d/$q.sv } }
set p2 {}; set p3 {}
foreach x [lsort [concat [glob $d/*.sv] [glob -nocomplain $d/*.v]]] {
  if {$x in $p1} { continue }
  if {[string match *_pkg.sv $x]} { lappend p1 $x } elseif {[string match *_if.sv $x]} { lappend p2 $x } else { lappend p3 $x }
}
read_hdl -sv [concat $p1 $p2 $p3]
set params {}; foreach p $::env(PARAMS) { lappend params [split $p =] }
if {[llength $params]} { elaborate -parameters $params $TOP } else { elaborate $TOP }
if {[get_db designs .base_name] ne $TOP} { rename_obj [get_db designs] $TOP }
check_design -unresolved
set un [get_db hinsts -if {.unresolved==true}]
if {[llength $un]} { puts "ERROR: modules without a description: $un"; exit 1 }
file mkdir rpt
check_design -undriven > rpt/undriven.rpt
stage elaborate
write_sdc_file design.sdc $PERIOD $K(io_slew) $K(io_load) $K(max_tran)
read_sdc design.sdc
set_db syn_generic_effort medium; set_db syn_map_effort high; set_db syn_opt_effort high
syn_generic; stage syn_generic
syn_map; stage syn_map
syn_opt; stage syn_opt
report_timing -group reg2reg -max_paths 3 > rpt/syn_reg2reg.rpt
report_timing -max_paths 1 > rpt/syn_all.rpt
report_qor > rpt/syn_qor.rpt
report_area > rpt/syn_area.rpt
report_gates > rpt/syn_gates.rpt
write_hdl > netlist.v
set mn {}; set ma 0.0; set ca 0.0
foreach x [get_db insts] {
  if {[get_db $x .is_macro]} { lappend mn [get_db $x .base_cell.base_name]; set ma [expr $ma+[get_db $x .area]] } else { set ca [expr $ca+[get_db $x .area]] }
}
macro_census rpt/macros_syn.txt $mn
puts "AREA cells_um2=[expr $ca/($s*$s)] macros_um2=[expr $ma/($s*$s)]"
# Activity from a test (README.md): the share of the pins that got a value, and those that did not
if {[info exists ::env(SAIF)] && $::env(SAIF) ne ""} {
  read_stimulus -file $::env(SAIF) -format saif -dut_instance $TOP
  report_sdb_annotation > rpt/activity.rpt
  report_sdb_annotation -show_details all:unasserted > rpt/activity_missing.rpt
  puts [exec cat rpt/activity.rpt]
}
stage write
exit
