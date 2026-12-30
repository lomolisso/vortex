# ASAP7: laid out at 4x drawn scale (4x LEF + 4x-scaled QRC deck); all lengths in the flow are given in REAL um and multiplied by K(scale)
set a $::env(HOME)/pdks/asap7/asap7sc7p5t_28
set K(name) asap7
set K(scale) 4.0
set K(node) 7
# tt: 0.7 V 25 C. ss: 0.63 V 100 C. ff: 0.77 V 0 C, for hold only
proc kit_libs {c} { global a; set l {}; foreach vt {RVT LVT} { lappend l {*}[glob $a/LIB/NLDM/*_${vt}_[string toupper $c]_*.lib] }; return $l }
proc kit_temp {c} { expr {$c eq "ss" ? 100 : $c eq "ff" ? 0 : 25} }
set K(libs) [kit_libs $CORNER]; set K(temp) [kit_temp $CORNER]
set K(lefs) [list $::env(WORK)/tech.lef $a/LEF/scaled/asap7sc7p5t_28_R_4x_220121a.lef $a/LEF/scaled/asap7sc7p5t_28_L_4x_220121a.lef]
set K(qrc) $a/qrc/qrcTechFile_typ03_scaled4xV06
set K(pwr) VDD; set K(gnd) VSS
set K(pg_pins) {VDD VDD VSS VSS}
set K(site) asap7sc7p5t
set K(rowh) 0.270
set K(minlayer) 2; set K(maxlayer) 7
set K(wire_top) 9; set K(wire_bot) 6
set K(pin_h) M4; set K(pin_v) M5
set K(snapx) 0.576; set K(snapy) 8.64
set K(pin_h2) M6; set K(pin_v2) M7
set K(macsnapy) 2.16
set K(tap) TAPCELL_ASAP7_75t_R; set K(tap_dist) 25
set K(fill) {FILLER_ASAP7_75t_R FILLERxp5_ASAP7_75t_R}
set K(tie) {TIEHIx1_ASAP7_75t_R TIELOx1_ASAP7_75t_R}
set K(cts_buf) {BUFx4f_ASAP7_75t_L BUFx8_ASAP7_75t_L BUFx12f_ASAP7_75t_L BUFx16f_ASAP7_75t_L}
set K(cts_inv) {CKINVDCx8_ASAP7_75t_L CKINVDCx12_ASAP7_75t_L CKINVDCx16_ASAP7_75t_L CKINVDCx20_ASAP7_75t_L}
set K(icg) {ICGx1_ASAP7_75t_L ICGx2_ASAP7_75t_L ICGx3_ASAP7_75t_L}
set K(dont_use) {*x1p* *xp* SDF* ICG*DC* *DFFASRHQN* *DLL* *DHL*}
set K(io_slew) 20; set K(io_load) 4
set K(max_tran) 120
set K(drive) BUFx4f_ASAP7_75t_L; set K(drive_pin) Y
# M3 straps repeat every 31.68, M5 every 61.44 (drawn um): a gap between macros is at least that wide where cells may stand
set K(chan) 8.0
# power: follow-pin rails on M1/M2, straps M3..M6 on track (numbers = drawn um at 4x, from the kit's example_innovus.tcl)
proc kit_power {} {
  global K
  setGenerateViaMode -auto true
  setAddStripeMode -stacked_via_bottom_layer M1 -stacked_via_top_layer M2
  setViaGenMode -reset
  sroute -connect corePin -nets {VDD VSS} -corePinTarget none -layerChangeRange {M1 M1} -allowJogging 0 -allowLayerChange 0
  setAddStripeMode -reset
  setAddStripeMode -stacked_via_bottom_layer M1 -stacked_via_top_layer M3 -ignore_DRC 0
  addStripe -nets {VDD VSS} -layer M3 -direction vertical -width 0.936 -spacing 1.512 -set_to_set_distance 31.68 -start_offset 1.908
  setAddStripeMode -stacked_via_bottom_layer M3 -stacked_via_top_layer M4
  addStripe -nets {VDD VSS} -layer M4 -direction horizontal -width 0.864 -spacing 2.016 -set_to_set_distance 61.44 -start_offset 2.460
  setAddStripeMode -stacked_via_bottom_layer M4 -stacked_via_top_layer M5
  addStripe -nets {VDD VSS} -layer M5 -direction vertical -width 0.864 -spacing 2.016 -set_to_set_distance 61.44 -start_offset 6.744
  setAddStripeMode -stacked_via_bottom_layer M5 -stacked_via_top_layer M6
  addStripe -nets {VDD VSS} -layer M6 -direction horizontal -width 1.152 -spacing 2.688 -set_to_set_distance 56.32 -start_offset 6.408
}
