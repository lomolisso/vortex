#!/usr/bin/env python3
"""V3 and V5 are rectangular cuts; the kit states their enclosure as 'EOL 0.0 ...', which Innovus 21.19 flags on every via, including the kit's own.
Restate the design-rule-manual values (V3: 5 nm in M3, 11 nm in M4; V4-V5: 11 nm, at 4x scale) in END/SIDE form so the check is real. usage: in.lef out.lef"""
import sys
t=open(sys.argv[1]).read()
def sub(layer,old,new):
    global t
    i=t.index('LAYER '+layer); j=t.index('END '+layer,i); s=t[i:j]; assert s.count(old)==1,(layer,s.count(old)); t=t[:i]+s.replace(old,new)+t[j:]
sub('V3','ENCLOSURE CUTCLASS V3 BELOW EOL 0.0 0.020 0.0 ;','ENCLOSURE CUTCLASS V3 BELOW END 0.020 SIDE 0.0 ;')
sub('V3','ENCLOSURE CUTCLASS V3 ABOVE EOL 0.0 0.044 0.0 ;','ENCLOSURE CUTCLASS V3 ABOVE END 0.0 SIDE 0.044 ;')
sub('V5','\n  ENCLOSURE CUTCLASS Vx EOL 0.0 0.044 0.044 ;','\n  ENCLOSURE CUTCLASS Vx BELOW END 0.044 SIDE 0.0 ;\n  ENCLOSURE CUTCLASS Vx ABOVE END 0.0 SIDE 0.044 ;')
open(sys.argv[2],'w').write(t)
