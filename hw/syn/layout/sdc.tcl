# One set of constraints for every tool; periods in ps, loads in fF. A fifth of the period is spent outside at each port.
proc write_sdc_file {f period slew load tran} {
  set o [open $f w]
  puts $o "set_units -time ps -capacitance fF"
  puts $o "create_clock -name clk -period $period \[get_ports clk\]"
  puts $o "set_clock_uncertainty -setup [expr 0.03*$period] \[get_clocks clk\]"
  puts $o "set_clock_uncertainty -hold 5 \[get_clocks clk\]"
  puts $o "set ins \[remove_from_collection \[all_inputs\] \[get_ports clk\]\]"
  puts $o "set_input_delay [expr 0.2*$period] -clock clk \$ins"
  puts $o "set_output_delay [expr 0.2*$period] -clock clk \[all_outputs\]"
  puts $o "set_input_transition $slew \[all_inputs\]"
  puts $o "set_load $load \[all_outputs\]"
  puts $o "set_max_transition $tran \[current_design\]"
  puts $o "group_path -name reg2reg -from \[all_registers\] -to \[all_registers\]"
  close $o
}
