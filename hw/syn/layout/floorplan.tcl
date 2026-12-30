# Die, macros, ports, power. Lengths in drawn um (real um x $s).
proc up {v g} { expr {ceil($v/$g-1e-6)*$g} }
set m [expr 8*$K(rowh)*$s]; set gx [expr $K(snapx)*$s]; set gy [expr $K(snapy)*$s]
set macs {}; set sa 0.0
foreach q [dbGet top.insts] { set c [dbGet $q.cell]; set w [dbGet $c.size_x]; set h [dbGet $c.size_y]
  if {[dbGet $c.baseClass] eq "block"} { lappend macs [list [dbGet $q.name] $w $h $c] } else { set sa [expr $sa+$w*$h] } }
set np [llength [dbGet top.terms.name]]
# ports: each layer takes a share by its track density; the die grows if they would fill more than 70 % of the edge
set dens 0.0
foreach l {pin_h pin_h2 pin_v pin_v2} { set pt($l) [dbGet [dbGet -p head.layers.name $K($l)].[expr {[string match pin_h* $l] ? "pitchY" : "pitchX"}]]; set dens [expr $dens+2.0/$pt($l)] }
set port_side [expr $np/(0.70*0.88*$dens)]
set place {}
if {[llength $macs]} {
  # Stacks from the left and the right edge in turn, pins (the macro's left edge) towards the middle, where the cells stand.
  # Same size together; within a size by name, so that the slices of one memory are neighbours.
  set macs [lsort -real -decreasing -index 2 [lsort -real -decreasing -index 1 [lsort -dictionary -index 0 $macs]]]
  set gapx [expr $K(chan)*$s]; set gapy [expr 1.5*$s]; set py $K(macsnapy); set py [expr $py*$s]
  set ma 0.0; set hmax 0.0
  foreach q $macs { lassign $q n w h c; set ma [expr $ma+($w+$gapx)*($h+$gapy)]; set hmax [expr max($hmax,$h)] }
  set hh [up [expr max(sqrt($ma+$sa/$UTIL), $hmax+$gapy, $port_side-2*$m)] $py]
  set cols {}; set cur {}; set y 0.0; set cw 0.0
  foreach q $macs {
    lassign $q n w h c; set ph [up [expr $h+$gapy+0.2] $py]
    if {$y+$ph > $hh && [llength $cur]} { lappend cols [list $cw $cur]; set cur {}; set y 0.0; set cw 0.0 }
    lappend cur [list $n $w $y $c]; set y [expr $y+$ph]; set cw [expr max($cw,$w)]
  }
  lappend cols [list $cw $cur]
  set lw 0.0; set rw 0.0; set side L; set put {}
  foreach q $cols { lassign $q cw cur
    if {$side eq "L"} { lappend put [list L $lw $cur]; set lw [up [expr $lw+$cw+$gapx] $gx]; set side R } else { lappend put [list R $rw $cur]; set rw [up [expr $rw+$cw+$gapx] $gx]; set side L } }
  set x0 [up $m $gx]; set y0 [up $m $py]
  set mid [up [expr max($sa/$UTIL/$hh, 2*$gapx)] $gx]
  set dx [up [expr $x0+$lw+$mid+$rw+$m] $gx]; set dy [up [expr $y0+$hh+$m] $gy]
  # signal pins on the tracks of their layer
  set pl [dbGet -p head.layers.name $K(pin_h)]; set tp [dbGet $pl.pitchY]; set to [dbGet $pl.offsetY]
  foreach p $put { lassign $p side off cur
    foreach q $cur { lassign $q n w y c
      set yc [lindex [dbGet $c.terms.pt_y] 0]
      set y1 [expr $y0+$y]; set y1 [expr ceil(($y1+$yc-$to)/$tp-1e-6)*$tp+$to-$yc]
      if {$side eq "L"} { set x [expr $x0+$off]; set o MY; set px [expr $x+$w] } else { set x [expr floor(($dx-$x0-$off-$w)/$gx+1e-6)*$gx]; set o R0; set px $x }
      lappend place [list $n $x $y1 $o $px [expr $y1+[dbGet $c.size_y]] $side] } }
  puts "MACROS [llength $macs] stacks [llength $cols] middle_um [expr $mid/$s] height_um [expr $hh/$s]"
} else {
  set side [expr max(sqrt($sa/$UTIL)+2*$m, $port_side)]; set dx [up $side $gx]; set dy [up $side $gy]
}
puts "DIE_UM [expr $dx/$s] x [expr $dy/$s]"
floorPlan -site $K(site) -d $dx $dy $m $m $m $m
# ports over two layers per side, away from the corners
setPinAssignMode -pinEditInBatch true
set ps [dbGet top.terms.name]; set i 0
foreach {side kl} {Left pin_h Left pin_h2 Top pin_v Top pin_v2 Right pin_h Right pin_h2 Bottom pin_v Bottom pin_v2} {
  set q [expr {int(ceil($np/$pt($kl)/$dens))}]; set sub [lrange $ps $i [expr $i+$q-1]]; incr i $q
  if {![llength $sub]} { continue }
  set lr [expr {$side in {Left Right}}]; set e [expr {$lr ? $dy : $dx}]; set o [expr 0.06*$e]
  set at [expr {$side in {Left Bottom} ? 0 : $lr ? $dx : $dy}]
  set st [expr {$lr ? "$at $o" : "$o $at"}]; set en [expr {$lr ? "$at [expr $e-$o]" : "[expr $e-$o] $at"}]
  editPin -side $side -layer $K($kl) -pin $sub -spreadType range -spreadDirection [expr {$side in {Left Top} ? "clockwise" : "counterclockwise"}] -start $st -end $en -fixOverlap 1 -snap TRACK
}
setPinAssignMode -pinEditInBatch false
if {[llength $place]} {
  foreach q $place { lassign $q n x y o px top side
    placeInstance $n $x $y $o -fixed
    # The kit's power straps stay off the pins: one over them shorts the way out, one beside them on the pin layer ends in front of them.
    set in [expr {$side eq "L" ? 1.0 : -1.0}]; set a [expr $px-2*$in]; set b [expr $px+6*$in]
    createRouteBlk -name pg_$n -layer [list $K(pin_h) $K(pin_v)] -pgnetonly -box [list [expr min($a,$b)] $y [expr max($a,$b)] $top] }
  # no row in the gaps above and below a macro: too short to reach a power strap
  addHaloToBlock [expr 0.6*$s] [expr 0.8*$s] [expr 0.6*$s] [expr 0.8*$s] -allBlock; cutRow
}
addWellTap -cell $K(tap) -cellInterval [expr $K(tap_dist)*$s] -prefix WELLTAP
kit_power
# left in, they count as metal for the end-of-line rule of the signal wires that cross their edge
if {[llength $place]} { deleteRouteBlk -name pg_* }
