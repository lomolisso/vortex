source $::env(FLOW)/common.tcl
setMultiCpuUsage -localCpu $NCPU
restoreDesign final.enc.dat $TOP
setExtractRCMode -engine postRoute -effortLevel signoff -coupled true -capFilterMode relOnly
extractRC
rcOut -spef signoff.spef -rc_corner rc_tt
stage extract
exit
