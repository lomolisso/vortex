ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

# Distributed local memory units: the feature is RV64 only. A unit is listed
# once its directory exists, so its bench can land without touching the lists.
DLMEM_UNIT_DIRS := dlmem_noc cta_gang cluster_dispatch bar_unit dlmem_xlate dlmem_ep
DLMEM_UNITS := $(if $(filter 64,$(XLEN)),$(patsubst %/Makefile,%,$(wildcard $(addsuffix /Makefile,$(DLMEM_UNIT_DIRS)))))
# The H100 SM path's units: RV64 only, listed once their directory exists.
H100_SM_UNIT_DIRS := sm_sram l1h100 sm_port
H100_SM_UNITS := $(if $(filter 64,$(XLEN)),$(patsubst %/Makefile,%,$(wildcard $(addsuffix /Makefile,$(H100_SM_UNIT_DIRS)))))
NOC_UNITS := noc_link noc_packet noc_adapter

all:
	$(MAKE) -C ram
	$(MAKE) -C generic_queue
	$(MAKE) -C mem_scheduler
	$(MAKE) -C cache
	$(MAKE) -C core
	$(MAKE) -C issue
	$(MAKE) -C local_mem
	$(MAKE) -C lmem_switch
	$(MAKE) -C mem_unit
	$(MAKE) -C tcu_fedp
	$(MAKE) -C cta_dispatcher
	$(MAKE) -C kmu
	$(MAKE) -C dxa_core
	$(MAKE) -C tcu_unit
	$(MAKE) -C cp_arbiter
	$(MAKE) -C cp_engine
	$(MAKE) -C cp_launch
	$(MAKE) -C cp_dcr_proxy
	$(MAKE) -C cp_unpack
	$(MAKE) -C cp_axil_regfile
	$(MAKE) -C afu_axil_demux
	$(MAKE) -C afu_reset_seq
	$(MAKE) -C cp_axi_path
	$(MAKE) -C cp_dma
	$(MAKE) -C cp_core
	$(foreach u,$(NOC_UNITS),$(MAKE) -C $(u) &&) true
	$(MAKE) -C fma_unit
	$(MAKE) -C fdiv_unit
	$(MAKE) -C fsqrt_unit
	$(MAKE) -C fcvt_unit
	$(MAKE) -C fdivsqrt_unit
	$(foreach u,$(DLMEM_UNITS),$(MAKE) -C $(u) &&) true
	$(foreach u,$(H100_SM_UNITS),$(MAKE) -C $(u) CONFIGS="$(CONFIGS) $(H100_SM_BASE)" &&) true

run:
	$(MAKE) -C ram run
	$(MAKE) -C generic_queue run
	$(MAKE) -C mem_scheduler run
	$(MAKE) -C cache run
	$(MAKE) -C core run
	$(MAKE) -C issue run
	$(MAKE) -C local_mem run
	$(MAKE) -C lmem_switch run
	$(MAKE) -C mem_unit run
	$(MAKE) -C tcu_fedp run
	$(MAKE) -C cta_dispatcher run
	$(MAKE) -C kmu run
	$(MAKE) -C dxa_core run
	$(MAKE) -C tcu_unit run
	$(MAKE) -C cp_arbiter run
	$(MAKE) -C cp_engine run
	$(MAKE) -C cp_launch run
	$(MAKE) -C cp_dcr_proxy run
	$(MAKE) -C cp_unpack run
	$(MAKE) -C cp_axil_regfile run
	$(MAKE) -C afu_axil_demux run
	$(MAKE) -C afu_reset_seq run
	$(MAKE) -C cp_axi_path run
	$(MAKE) -C cp_dma run
	$(MAKE) -C cp_core run
	$(foreach u,$(NOC_UNITS),$(MAKE) -C $(u) run &&) true
	$(MAKE) -C fma_unit run
	$(MAKE) -C fdiv_unit run
	$(MAKE) -C fsqrt_unit run
	$(MAKE) -C fcvt_unit run
	$(MAKE) -C fdivsqrt_unit run
	$(foreach u,$(DLMEM_UNITS),$(MAKE) -C $(u) run &&) true
	$(foreach u,$(H100_SM_UNITS),$(MAKE) -C $(u) run CONFIGS="$(CONFIGS) $(H100_SM_BASE)" &&) true

# FPU arithmetic units only — executed (not just built) so CI gates correctness.
run-fpu:
	$(MAKE) -C fma_unit run
	$(MAKE) -C fdiv_unit run
	$(MAKE) -C fsqrt_unit run
	$(MAKE) -C fcvt_unit run
	$(MAKE) -C fdivsqrt_unit run

# Local memory — LSU atomics racing the DMA row port, executed with the A
# extension, again with Zacas so the compare-and-swap operand path is covered,
# and once with atomics off so the load/store/DMA path runs with the atomic
# hardware compiled out.
# Each config rebuilds: CONFIGS is not a make dependency of the testbench.
LMEM_BASE := -DVX_CFG_EXT_A_ENABLE
define lmem_case
	$(MAKE) -C local_mem clean
	$(MAKE) -C local_mem CONFIGS="$(1)"
	$(MAKE) -C local_mem run CONFIGS="$(1)"
endef
# The LSU-side global/local switch, at each LSU lane count: mixed-lane
# requests under independent port back-pressure (one lane cannot mix, so it
# covers the single-port paths), and the widest attribute with Zacas.
define lmem_switch_case
	$(MAKE) -C lmem_switch clean
	$(MAKE) -C lmem_switch CONFIGS="$(1)"
	$(MAKE) -C lmem_switch run CONFIGS="$(1)"
endef
# With DLMEM (RV64 only) the switch gains its remote leg and round-robin
# response merge, the local memory a store-acknowledging ingress input and
# per-bank commit reports of every LSU-input access, and the memory unit is
# linted with all of them wired. With mbarriers the banks also run the mbarrier
# ops against mbar_ref, with the drop and noComplete operand flags, and report
# their waiter events; an input behind a second crossbar (the cp.async lanes')
# shares each bank round-robin; and each erroneous op must stop the last build with its
# assert; the final clean keeps a plain `run` from reusing it. Then the
# mbarrier waiter table (run-mbar-waiters).
DLMEM_LMEM := -DVX_CFG_EXT_DLMEM_ENABLE
MBAR_LMEM  := $(DLMEM_LMEM) $(LMEM_BASE) -DVX_CFG_EXT_MBAR_ENABLE
run-lmem:
	$(call lmem_case,$(LMEM_BASE))
	$(call lmem_case,$(LMEM_BASE) -DVX_CFG_EXT_ZACAS_ENABLE)
	$(call lmem_case,)
	$(call lmem_switch_case,-DVX_CFG_NUM_LSU_LANES=1)
	$(call lmem_switch_case,-DVX_CFG_NUM_LSU_LANES=2)
	$(call lmem_switch_case,-DVX_CFG_NUM_LSU_LANES=4 $(LMEM_BASE) -DVX_CFG_EXT_ZACAS_ENABLE)
ifeq ($(XLEN),64)
	$(call lmem_case,$(DLMEM_LMEM) $(LMEM_BASE))
	$(call lmem_case,$(DLMEM_LMEM) $(LMEM_BASE) -DVX_CFG_EXT_ZACAS_ENABLE)
	$(call lmem_case,$(DLMEM_LMEM))
	$(call lmem_case,$(MBAR_LMEM))
	! local_mem/local_mem --neg=underflow > local_mem/neg_underflow.log 2>&1
	grep -q "mbarrier pending underflow" local_mem/neg_underflow.log
	! local_mem/local_mem --neg=txrange > local_mem/neg_txrange.log 2>&1
	grep -q "mbarrier tx out of range" local_mem/neg_txrange.log
	! local_mem/local_mem --neg=align > local_mem/neg_align.log 2>&1
	grep -q "mbarrier op is not a naturally aligned doubleword" local_mem/neg_align.log
	! local_mem/local_mem --neg=nocomplete > local_mem/neg_nocomplete.log 2>&1
	grep -q "mbarrier.arrive.noComplete would complete the phase" local_mem/neg_nocomplete.log
	! local_mem/local_mem --neg=dropzero > local_mem/neg_dropzero.log 2>&1
	grep -q "mbarrier.arrive_drop would leave no expected arrivals" local_mem/neg_dropzero.log
	$(MAKE) -C local_mem clean
	$(MAKE) run-mbar-waiters
	$(call lmem_switch_case,$(DLMEM_LMEM) -DVX_CFG_NUM_LSU_LANES=1)
	$(call lmem_switch_case,$(DLMEM_LMEM) -DVX_CFG_NUM_LSU_LANES=2)
	$(call lmem_switch_case,$(DLMEM_LMEM) -DVX_CFG_NUM_LSU_LANES=4 $(LMEM_BASE) -DVX_CFG_EXT_ZACAS_ENABLE)
	$(MAKE) -C mem_unit lint CONFIGS="$(DLMEM_LMEM) $(LMEM_BASE)"
	$(MAKE) -C mem_unit lint CONFIGS="$(DLMEM_LMEM) $(LMEM_BASE) -DVX_CFG_ISSUE_WIDTH=2"
	$(MAKE) -C mem_unit lint CONFIGS="$(MBAR_LMEM)"
endif

# The mbarrier waiter table (RV64 only): directed release timings (wake on a
# flip, the time limit, every warp on one object and on many, a retire racing a
# flip, ...) and random try_wait lifecycles checked cycle by cycle against a
# model of the table. At the default time limit; with no suspension at all, 16
# warps and 8 banks; at a short limit, so the random runs reach it often, also
# with 8 warps and two LSU blocks. An insert for a retired warp must stop the last
# build with its assert; the final clean keeps a plain `run` from reusing it.
# $(1)=CONFIGS $(2)=OPTS
define mbar_waiters_case
	$(MAKE) -C mbar_waiters clean
	$(MAKE) -C mbar_waiters CONFIGS="$(MBAR_LMEM) $(1)"
	$(MAKE) -C mbar_waiters run CONFIGS="$(MBAR_LMEM) $(1)" OPTS="$(2)"
endef
run-mbar-waiters:
ifeq ($(XLEN),64)
	$(call mbar_waiters_case,,--seed=1 --cycles=5000)
	$(call mbar_waiters_case,-DVX_CFG_MBAR_SUSPEND_CYCLES=0 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_LMEM_NUM_BANKS=8,--seed=2)
	$(call mbar_waiters_case,-DVX_CFG_MBAR_SUSPEND_CYCLES=24,--seed=3)
	$(call mbar_waiters_case,-DVX_CFG_MBAR_SUSPEND_CYCLES=24 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2,--seed=4)
	! mbar_waiters/mbar_waiters --neg=insert > mbar_waiters/neg_insert.log 2>&1
	grep -q "mbarrier waiter insert after retire" mbar_waiters/neg_insert.log
	$(MAKE) -C mbar_waiters clean
else
	@echo "run-mbar-waiters: mbarriers are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The DXA completion unit (RV64 only, DXA with mbarriers): directed release and
# complete_tx timings, bursts of last beats, the two modes behind a stalled head,
# a full queue holding the DMA port's last beat, then random traffic against a
# model of the queue; at the default shape, with 8 warps, 8 banks and a 256 KB
# local memory, and with 2 warps (the shallowest queue). A beat or complete_tx
# for a freed or re-admitted slot, and an mbarrier outside the issuing block,
# must stop the last build with their asserts; the final clean keeps a plain
# `run` from reusing it.
# $(1)=CONFIGS $(2)=OPTS
define dxa_completion_case
	$(MAKE) -C dxa_completion clean
	$(MAKE) -C dxa_completion CONFIGS="$(MBAR_LMEM) -DVX_CFG_EXT_DXA_ENABLE $(1)"
	$(MAKE) -C dxa_completion run CONFIGS="$(MBAR_LMEM) -DVX_CFG_EXT_DXA_ENABLE $(1)" OPTS="$(2)"
endef
run-dxa-completion:
ifeq ($(XLEN),64)
	$(call dxa_completion_case,,--seed=1)
	$(call dxa_completion_case,-DVX_CFG_NUM_WARPS=8 -DVX_CFG_LMEM_NUM_BANKS=8 -DVX_CFG_LMEM_LOG_SIZE=18,--seed=2)
	$(call dxa_completion_case,-DVX_CFG_NUM_WARPS=2,--seed=3)
	! dxa_completion/dxa_completion --neg=retired > dxa_completion/neg_retired.log 2>&1
	grep -q "DXA write into a retired CTA slot" dxa_completion/neg_retired.log
	! dxa_completion/dxa_completion --neg=gen > dxa_completion/neg_gen.log 2>&1
	grep -q "DXA write into a retired CTA slot" dxa_completion/neg_gen.log
	! dxa_completion/dxa_completion --neg=compl > dxa_completion/neg_compl.log 2>&1
	grep -q "DXA write into a retired CTA slot" dxa_completion/neg_compl.log
	! dxa_completion/dxa_completion --neg=bounds > dxa_completion/neg_bounds.log 2>&1
	grep -q "mbarrier offset outside the block" dxa_completion/neg_bounds.log
	$(MAKE) -C dxa_completion clean
else
	@echo "run-dxa-completion: mbarriers are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# DXA bulk copies (RV64 only, DXA with mbarriers): the engine reads each
# source line from the issuer's local memory with a word narrower than, as wide
# as and wider than the line, under request back-pressure and in-order
# responses after a random delay; every local-memory byte and each copy's
# completion beat are checked. The final clean keeps a plain `run` from reusing
# the build.
# $(1)=CONFIGS
define dxa_bulk_case
	$(MAKE) -C dxa_core clean
	$(MAKE) -C dxa_core CONFIGS="$(MBAR_LMEM) -DVX_CFG_EXT_DXA_ENABLE $(1)"
	$(MAKE) -C dxa_core run CONFIGS="$(MBAR_LMEM) -DVX_CFG_EXT_DXA_ENABLE $(1)"
endef
run-dxa-bulk:
ifeq ($(XLEN),64)
	$(call dxa_bulk_case,-DVX_CFG_LMEM_NUM_BANKS=4)
	$(call dxa_bulk_case,-DVX_CFG_LMEM_NUM_BANKS=8)
	$(call dxa_bulk_case,-DVX_CFG_LMEM_NUM_BANKS=16 -DVX_CFG_NUM_WARPS=8)
	$(MAKE) -C dxa_core clean
else
	@echo "run-dxa-bulk: mbarriers are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The cp.async unit (RV64 only, mbarriers): directed timing (a store ack at T
# presents a waiting arrive at T+2 and unlocks a satisfied wait_group at T+3),
# the issue stalls (a full copy FIFO, full group boundaries, a second arrive, no
# free slot) and the zero fill of every cp-size x src-size x offset; then random
# copies, commits, waits and arrives against out-of-order lane acks, checking
# every written byte, each arrive after the warp's earlier copies, each unlock
# against the groups pending. At the default shape (7 slots), with 8 warps (the
# FIFO and boundaries fill), with two and four packets per warp, and 8 lanes.
# $(1)=CONFIGS
define cpa_unit_case
	$(MAKE) -C cpa_unit clean
	$(MAKE) -C cpa_unit CONFIGS="$(MBAR_LMEM) $(1)"
	$(MAKE) -C cpa_unit run CONFIGS="$(MBAR_LMEM) $(1)" OPTS="--seed=1"
	$(MAKE) -C cpa_unit run CONFIGS="$(MBAR_LMEM) $(1)" OPTS="--seed=2"
endef
run-cpa-unit:
ifeq ($(XLEN),64)
	$(call cpa_unit_case,)
	$(call cpa_unit_case,-DVX_CFG_NUM_WARPS=8)
	$(call cpa_unit_case,-DVX_CFG_NUM_THREADS=8 -DVX_CFG_NUM_LSU_LANES=4)
	$(call cpa_unit_case,-DVX_CFG_NUM_THREADS=8)
	$(call cpa_unit_case,-DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_LSU_LANES=4)
	$(MAKE) -C cpa_unit clean
else
	@echo "run-cpa-unit: mbarriers are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The bulk async-group unit (RV64 only, DXA with mbarriers): directed timing
# (a satisfied wait pulses its unlock at T+1, a completion at T satisfies a
# waiting warp's unlock at T+2, a commit at T gives the next operation the new
# group's seq at T+1, a completed head retires at T+2), the stalls at 63
# operations in the open group and at 8 committed groups, and the release
# order of two ready warps; then random operations, commits and waits of every
# warp against out-of-order read and write completions, every cycle compared
# with a model of the rule and every unlock checked against the warp's groups.
# $(1)=CONFIGS
define bg_unit_case
	$(MAKE) -C bg_unit clean
	$(MAKE) -C bg_unit CONFIGS="$(MBAR_LMEM) -DVX_CFG_EXT_DXA_ENABLE $(1)"
	$(MAKE) -C bg_unit run CONFIGS="$(MBAR_LMEM) -DVX_CFG_EXT_DXA_ENABLE $(1)" OPTS="--seed=1"
	$(MAKE) -C bg_unit run CONFIGS="$(MBAR_LMEM) -DVX_CFG_EXT_DXA_ENABLE $(1)" OPTS="--seed=2"
endef
run-bg-unit:
ifeq ($(XLEN),64)
	$(call bg_unit_case,)
	$(call bg_unit_case,-DVX_CFG_NUM_WARPS=8)
	$(call bg_unit_case,-DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_THREADS=16)
	$(MAKE) -C bg_unit clean
else
	@echo "run-bg-unit: mbarriers are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# CTA launch path: the KMU's cluster walk under launch-bus back-pressure, and
# the dispatcher's slot placement across launches checked against SimX's
# per-launch pointer reset, with 4 and 8 CTA slots. With DLMEM (RV64 only) both
# also carry the cluster rank to the CSR read-back, up to the largest cluster
# (8 cores) and with a 256 KB local memory; the KMU carries the sticky cluster
# policy, and the dispatcher takes pinned blocks into their forced slots, writes
# every block's peer row, and reports each pinned block's CTA_DONE event once,
# holding its slot until the event leaves. The H100 builds cap the slots at
# MAX_CTAS_PER_SM (SM_MAX_BLOCKS 4 of 8 warps). The refill gap of every launch
# kind is the retirement path's own, and the KMU walk issues a block per cycle.
define cta_case
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C cta_dispatcher CONFIGS="$(1)"
	$(MAKE) -C cta_dispatcher run CONFIGS="$(1)"
	$(MAKE) -C kmu clean
	$(MAKE) -C kmu CONFIGS="$(1)"
	$(MAKE) -C kmu run CONFIGS="$(1)"
endef
run-cta:
	$(call cta_case,)
	$(call cta_case,-DVX_CFG_NUM_WARPS=8)
ifeq ($(XLEN),64)
	$(call cta_case,-DVX_CFG_H100_ORG_ENABLE -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_SM_MAX_BLOCKS=4)
	$(call cta_case,-DVX_CFG_EXT_DLMEM_ENABLE)
	$(call cta_case,-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=8)
	$(call cta_case,-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_WARPS=8 -DVX_CFG_LMEM_LOG_SIZE=18)
	$(call cta_case,-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_H100_ORG_ENABLE -DVX_CFG_NUM_THREADS=16 -DVX_CFG_SMS_PER_TPC=2 -DVX_CFG_NUM_WARPS=8 \
		-DVX_CFG_SM_MAX_BLOCKS=4)
endif

# Chip-wide cluster dispatch (RV64 only): the admission next to the KMU under
# one scenario per shape of shapes.mk (clusters of 2 run twice back to back, the
# largest K with two-warp blocks, clusters of 1, plain blocks), checked against
# dlmem_ref::place_chip; the SimX CtaAdmit's run of the same scenario must write
# the same CSV line for line; the SM position functions are checked against
# vx_hier.h. Each shape builds its own SimX objects (CONFIGS shape the model).
include $(VORTEX_HOME)/tests/unittest/cluster_dispatch/shapes.mk
define cluster_dispatch_case
	$(MAKE) -C cluster_dispatch clean
	$(MAKE) -C cluster_dispatch CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(CD_$(1))"
	$(MAKE) -C cluster_dispatch run CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(CD_$(1))" OPTS="--csv=rtl_$(1).csv"
	$(MAKE) -C $(ROOT_DIR)/sim/simx DESTDIR=$(CURDIR)/cluster_dispatch/simx_$(1) \
		$(CURDIR)/cluster_dispatch/simx_$(1)/cluster_dispatch_test CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(CD_$(1))"
	cluster_dispatch/simx_$(1)/cluster_dispatch_test --csv=cluster_dispatch/simx_$(1).csv
	diff -q cluster_dispatch/rtl_$(1).csv cluster_dispatch/simx_$(1).csv || \
		{ diff cluster_dispatch/rtl_$(1).csv cluster_dispatch/simx_$(1).csv | head -20; false; }
endef
run-cluster-dispatch:
ifeq ($(XLEN),64)
	$(call cluster_dispatch_case,micro)
	$(call cluster_dispatch_case,nano)
	$(call cluster_dispatch_case,pocket)
	$(call cluster_dispatch_case,h100)
	$(call cluster_dispatch_case,npB)
	$(call cluster_dispatch_case,cpc4)
	$(call cluster_dispatch_case,degen)
	$(MAKE) -C cluster_dispatch clean
	rm -rf cluster_dispatch/simx_*
else
	@echo "run-cluster-dispatch: cluster dispatch is RV64 only; nothing to run at XLEN $(XLEN)"
endif

# Distributed local memory units, each over its parameter sets (RV64 only).
run-dlmem:
ifeq ($(XLEN),64)
	$(MAKE) run-dlmem-noc
	$(MAKE) run-dlmem-gang
	$(MAKE) run-dlmem-xlate
	$(MAKE) run-dlmem-ep
else
	@echo "run-dlmem: distributed local memory is RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The network at every cluster shape (sockets x socket size) and two packet
# widths: random traffic, then the fixed latency schedule, whose CSV must match
# the SimX model's run of the same schedule packet for packet (fabric parity).
# The width doubles as the random seed, so the two builds of a shape see
# different traffic. 16x1 and 2x16 also have stages above 12 ports (a 16-port
# crossbar, a 17-port switch), where the arbiters must stay flat.
# $(1)=NUM_CORES $(2)=SOCKET_SIZE $(3)=DATAW
DLMEM_NOC_SIMX := $(ROOT_DIR)/sim/simx/dlmem_noc_test
define dlmem_noc_case
	$(MAKE) -C dlmem_noc clean
	$(MAKE) -C dlmem_noc CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=$(1) -DVX_CFG_SOCKET_SIZE=$(2)" DATAW=$(3)
	$(MAKE) -C dlmem_noc run CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=$(1) -DVX_CFG_SOCKET_SIZE=$(2)" DATAW=$(3) \
		OPTS="--seed=$(3)"
	$(MAKE) -C dlmem_noc run CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=$(1) -DVX_CFG_SOCKET_SIZE=$(2)" DATAW=$(3) \
		OPTS="--mode=latency --csv=latency_c$(1)_s$(2)_w$(3).csv"
	$(DLMEM_NOC_SIMX) --shape=$(shell expr $(1) / $(2))x$(2) --mode=latency --dataw=$(3) \
		--csv=dlmem_noc/simx_latency_c$(1)_s$(2)_w$(3).csv
	python3 $(VORTEX_HOME)/hw/unittest/dlmem_noc/compare_latency.py --socket-size=$(2) \
		dlmem_noc/latency_c$(1)_s$(2)_w$(3).csv dlmem_noc/simx_latency_c$(1)_s$(2)_w$(3).csv
endef
run-dlmem-noc:
ifeq ($(XLEN),64)
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/dlmem_noc
	$(call dlmem_noc_case,1,1,160)
	$(call dlmem_noc_case,1,1,48)
	$(call dlmem_noc_case,2,2,160)
	$(call dlmem_noc_case,2,2,48)
	$(call dlmem_noc_case,4,4,160)
	$(call dlmem_noc_case,4,4,48)
	$(call dlmem_noc_case,2,1,160)
	$(call dlmem_noc_case,2,1,48)
	$(call dlmem_noc_case,4,2,160)
	$(call dlmem_noc_case,4,2,48)
	$(call dlmem_noc_case,4,1,160)
	$(call dlmem_noc_case,4,1,48)
	$(call dlmem_noc_case,8,2,160)
	$(call dlmem_noc_case,8,2,48)
	$(call dlmem_noc_case,16,1,160)
	$(call dlmem_noc_case,32,16,48)
else
	@echo "run-dlmem: distributed local memory is RV64 only; nothing to run at XLEN $(XLEN)"
endif

# Gang admission. The gang unit at every placement shape, also in a
# two-cluster build (wider dest field), over 6 cores (3 sockets, MAX_CLUSTER 3) and with 16 warps, and one
# GPC of the H100 shapes (least-occupied placement on distinct SMs: cpc4's 2
# CPCs of 2 TPCs, pocket's 2 CPCs of 2-SM TPCs, and an h100 GPC of 16 SMs at
# 16 warps, where the cluster-CTA cap of 8 per SM binds): directed
# scenarios and random traffic against dlmem_ref, then the deterministic
# schedule, whose placement CSV must match the SimX model's run of the same
# schedule row for row, commit cycles included (placement parity). The same
# event port carries the gangs' cluster-barrier arrivals: directed release
# scenarios, random phases against dlmem_ref, blocks that end inside a phase,
# and the deterministic barrier schedules' release tables (cbar_*.csv, and
# cbarx_*.csv with blocks that end early). Then the barrier units' shared
# request queue: CTA_DONE events against global barrier rounds under response
# stalls, cluster barriers (gangs, in-core clusters, split arrive/wait, stale
# releases, warp and block exits, all mixed) and both latencies, at 1 core, 2x2,
# 4x2 and 16x4; a warp that arrives twice in one phase must stop the run.
# $(1)=NUM_CORES $(2)=SOCKET_SIZE $(3)=NUM_WARPS $(4)=DLMEM_MAX_CLUSTER
# $(5)=LMEM_LOG_SIZE $(6)=seed $(7)=other CONFIGS $(8)=SimX twin (default: the shared one)
CTA_GANG_SIMX := cta_gang/simx/cta_gang_test
define cta_gang_case
	$(MAKE) -C cta_gang clean
	$(MAKE) -C cta_gang CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=$(1) \
		-DVX_CFG_SOCKET_SIZE=$(2) -DVX_CFG_NUM_WARPS=$(3) -DVX_CFG_DLMEM_MAX_CLUSTER=$(4) -DVX_CFG_LMEM_LOG_SIZE=$(5) $(7)"
	$(MAKE) -C cta_gang run CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=$(1) \
		-DVX_CFG_SOCKET_SIZE=$(2) -DVX_CFG_NUM_WARPS=$(3) -DVX_CFG_DLMEM_MAX_CLUSTER=$(4) -DVX_CFG_LMEM_LOG_SIZE=$(5) $(7)" \
		OPTS="--seed=$(6) --csv=placement_c$(1)s$(2)w$(3)m$(4)_$(6).csv --cbar-csv=cbar_c$(1)s$(2)w$(3)m$(4)_$(6).csv \
		--cbarx-csv=cbarx_c$(1)s$(2)w$(3)m$(4)_$(6).csv"
	$(or $(8),$(CTA_GANG_SIMX)) --shape=$(1),$(2),$(3),$(4),$(5) --csv=cta_gang/simx_placement_c$(1)s$(2)w$(3)m$(4)_$(6).csv \
		--cbar-csv=cta_gang/simx_cbar_c$(1)s$(2)w$(3)m$(4)_$(6).csv \
		--cbarx-csv=cta_gang/simx_cbarx_c$(1)s$(2)w$(3)m$(4)_$(6).csv
	python3 $(VORTEX_HOME)/hw/unittest/cta_gang/compare_placement.py \
		cta_gang/placement_c$(1)s$(2)w$(3)m$(4)_$(6).csv cta_gang/simx_placement_c$(1)s$(2)w$(3)m$(4)_$(6).csv
	python3 $(VORTEX_HOME)/hw/unittest/cta_gang/compare_cbar.py \
		cta_gang/cbar_c$(1)s$(2)w$(3)m$(4)_$(6).csv cta_gang/simx_cbar_c$(1)s$(2)w$(3)m$(4)_$(6).csv
	python3 $(VORTEX_HOME)/hw/unittest/cta_gang/compare_cbar.py \
		cta_gang/cbarx_c$(1)s$(2)w$(3)m$(4)_$(6).csv cta_gang/simx_cbarx_c$(1)s$(2)w$(3)m$(4)_$(6).csv
endef
# $(1)=CONFIGS $(2)=seed
define bar_unit_case
	$(MAKE) -C bar_unit clean
	$(MAKE) -C bar_unit CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(1)"
	$(MAKE) -C bar_unit run CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(1)" OPTS="--seed=$(2)"
endef
# The H100 shapes' timing knobs and policy are build-time, so each builds its own SimX twin.
define cta_gang_h100_case
	$(MAKE) -C $(ROOT_DIR)/sim/simx DESTDIR=$(CURDIR)/cta_gang/simx_h$(6) $(CURDIR)/cta_gang/simx_h$(6)/cta_gang_test \
		CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_H100_ORG_ENABLE -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_CORES=$(1) -DVX_CFG_SOCKET_SIZE=$(2) \
		-DVX_CFG_NUM_WARPS=$(3) -DVX_CFG_DLMEM_MAX_CLUSTER=$(4) -DVX_CFG_LMEM_LOG_SIZE=$(5) $(7)"
	$(call cta_gang_case,$(1),$(2),$(3),$(4),$(5),$(6),-DVX_CFG_H100_ORG_ENABLE -DVX_CFG_NUM_THREADS=16 $(7),cta_gang/simx_h$(6)/cta_gang_test)
endef
run-dlmem-gang:
ifeq ($(XLEN),64)
	$(MAKE) -C $(ROOT_DIR)/sim/simx DESTDIR=$(CURDIR)/cta_gang/simx $(CURDIR)/$(CTA_GANG_SIMX) \
		CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE"
	$(call cta_gang_case,1,1,4,1,14,1,)
	$(call cta_gang_case,2,1,4,2,14,2,)
	$(call cta_gang_case,2,2,8,2,14,3,)
	$(call cta_gang_case,4,2,4,2,14,4,)
	$(call cta_gang_case,4,4,8,4,14,5,)
	$(call cta_gang_case,8,2,4,8,14,6,)
	$(call cta_gang_case,8,4,8,4,14,7,)
	$(call cta_gang_case,8,1,8,8,14,8,)
	$(call cta_gang_case,4,2,4,4,14,9,-DVX_CFG_NUM_CLUSTERS=2)
	$(call cta_gang_case,6,2,4,3,14,10,)
	$(call cta_gang_case,4,2,16,4,17,11,-DVX_CFG_NUM_THREADS=8)
	$(call cta_gang_case,16,4,4,16,14,12,)
	$(call cta_gang_case,16,4,8,16,18,13,)
	$(call cta_gang_h100_case,4,1,4,4,18,14,-DVX_CFG_CPCS_PER_GPC=2 -DVX_CFG_TPCS_PER_CPC=2)
	$(call cta_gang_h100_case,4,2,4,4,18,15,-DVX_CFG_CPCS_PER_GPC=2 -DVX_CFG_SMS_PER_TPC=2)
	$(call cta_gang_h100_case,16,2,16,16,18,16,-DVX_CFG_CPCS_PER_GPC=2 -DVX_CFG_TPCS_PER_CPC=4 -DVX_CFG_SMS_PER_TPC=2)
	$(call bar_unit_case,-DVX_CFG_NUM_CORES=1 -DVX_CFG_SOCKET_SIZE=1,1)
	! bar_unit/bar_unit --mode=twice > bar_unit/twice.log 2>&1
	grep -q "warp arrived twice at the cluster barrier in one phase" bar_unit/twice.log
	$(call bar_unit_case,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2,2)
	$(call bar_unit_case,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_WARPS=8,3)
	$(call bar_unit_case,-DVX_CFG_NUM_CORES=16 -DVX_CFG_SOCKET_SIZE=4,4)
	$(MAKE) -C cta_gang clean
	rm -rf cta_gang/simx_h*
	$(MAKE) -C bar_unit clean
endif

# Aperture translation: one core's peer table and per-block stages, checked
# against dlmem_ref::translate on the shared vectors, then on random traffic.
# The shapes span every window size (LMEM_LOG 14..18), MAX_CLUSTER 1, 2, 3, 4,
# 8 and 16, core fields wider than the rank field (NCC 6, 8 and 16 over MAX 3,
# 4 and 8), second-cluster core ids, 1 to 8 lanes, 1 and 2 blocks, and Zacas.
# NCC 6 has no vectors, so it runs random traffic only. The full runs also feed
# a model of the LSU scheduler's queue, stressing back-pressure and handoffs,
# and every run models the core's remote-access and local-access trackers, so
# fences and release AMOs wait for their warp's remote accesses and local
# accesses. The bound-assert build must abort on an out-of-bounds lane; a build
# with mbarriers counts their ops on local lanes, holds an arrive like a
# release AMO, sends arrive and tx ops on remote lanes as remote AMOs, and must
# abort on an op on a global lane and on a wait on a remote lane or on another
# block of the same core; a build with
# DXA and mbarriers also reads a random slot's row, bases and stride on the
# table's DXA port every cycle and checks them against the rows written; the last
# build sends a remote lane, holds a fence until its store is acknowledged and
# a local access's fence until its bank commit, and holds a release AMO the
# same way; the final clean keeps a plain `run` from reusing it.
# Then the core elaborates and lints with the stages and the DLMEM endpoints in
# place, at 1 core, at 8 cores with two LSU blocks and two cores per socket,
# and at 4 cores in one socket.
# $(1)=CONFIGS $(2)=CORE_ID $(3)=OOB_ASSERT $(4)=OPTS $(5),$(6)=OPTS of extra runs
define dlmem_xlate_case
	$(MAKE) -C dlmem_xlate clean
	$(MAKE) -C dlmem_xlate CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(1)" CORE_ID=$(2) OOB_ASSERT=$(3)
	$(if $(4),$(MAKE) -C dlmem_xlate run CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(1)" CORE_ID=$(2) OOB_ASSERT=$(3) \
		OPTS="$(4)")
	$(if $(5),$(MAKE) -C dlmem_xlate run CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(1)" CORE_ID=$(2) OOB_ASSERT=$(3) \
		OPTS="$(5)")
	$(if $(6),$(MAKE) -C dlmem_xlate run CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE $(1)" CORE_ID=$(2) OOB_ASSERT=$(3) \
		OPTS="$(6)")
endef
run-dlmem-xlate:
ifeq ($(XLEN),64)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=1 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14,0,0,--seed=1)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 \
		-DVX_CFG_NUM_WARPS=4 -DVX_CFG_LMEM_LOG_SIZE=14,3,0,--seed=2)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_WARPS=8 \
		-DVX_CFG_LMEM_LOG_SIZE=16 -DVX_CFG_ISSUE_WIDTH=2,2,0,--seed=3,--mode=remote)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_WARPS=8 \
		-DVX_CFG_NUM_THREADS=8 -DVX_CFG_LMEM_LOG_SIZE=18,5,0,--seed=4)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=4 -DVX_CFG_NUM_WARPS=16 \
		-DVX_CFG_DLMEM_MAX_CLUSTER=4 -DVX_CFG_LMEM_LOG_SIZE=17 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_LANES=2,6,0,--seed=5)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=16 -DVX_CFG_SOCKET_SIZE=4 \
		-DVX_CFG_NUM_WARPS=16 -DVX_CFG_DLMEM_MAX_CLUSTER=8 -DVX_CFG_LMEM_LOG_SIZE=18 -DVX_CFG_EXT_A_ENABLE \
		-DVX_CFG_EXT_ZACAS_ENABLE,25,0,--seed=6)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=16 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_DLMEM_MAX_CLUSTER=16 -DVX_CFG_LMEM_LOG_SIZE=14,13,0,--mode=random --seed=12)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=16 -DVX_CFG_SOCKET_SIZE=4 \
		-DVX_CFG_NUM_WARPS=16 -DVX_CFG_DLMEM_MAX_CLUSTER=16 -DVX_CFG_LMEM_LOG_SIZE=18 -DVX_CFG_EXT_A_ENABLE \
		-DVX_CFG_EXT_ZACAS_ENABLE,25,0,--mode=random --seed=14)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=6 -DVX_CFG_SOCKET_SIZE=2 \
		-DVX_CFG_NUM_WARPS=4 -DVX_CFG_DLMEM_MAX_CLUSTER=3 -DVX_CFG_LMEM_LOG_SIZE=15 \
		-DVX_CFG_NUM_LSU_LANES=1,10,0,--mode=random --seed=7)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14,1,1,--mode=random --no-oob --seed=8)
	! dlmem_xlate/dlmem_xlate --mode=oob > dlmem_xlate/oob.log 2>&1
	grep -q "DLMEM access out of bounds" dlmem_xlate/oob.log
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14 -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_MBAR_ENABLE,1,0,--seed=9,--mode=mbar,--mode=mbar-remote)
	! dlmem_xlate/dlmem_xlate --mode=mbar-global > dlmem_xlate/mbar_global.log 2>&1
	grep -q "mbarrier op on a global address" dlmem_xlate/mbar_global.log
	! dlmem_xlate/dlmem_xlate --mode=mbar-remote-wait > dlmem_xlate/mbar_remote_wait.log 2>&1
	grep -q "remote mbarrier wait is not supported" dlmem_xlate/mbar_remote_wait.log
	! dlmem_xlate/dlmem_xlate --mode=mbar-remote-trywait > dlmem_xlate/mbar_remote_trywait.log 2>&1
	grep -q "remote mbarrier wait is not supported" dlmem_xlate/mbar_remote_trywait.log
	! dlmem_xlate/dlmem_xlate --mode=mbar-samecore-wait > dlmem_xlate/mbar_samecore_wait.log 2>&1
	grep -q "remote mbarrier wait is not supported" dlmem_xlate/mbar_samecore_wait.log
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_WARPS=8 \
		-DVX_CFG_LMEM_LOG_SIZE=16 -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_MBAR_ENABLE -DVX_CFG_EXT_DXA_ENABLE,2,0,--seed=11,--mode=mbar,--mode=remote)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14,0,0,--mode=remote,--mode=fence,--mode=rl)
	$(MAKE) -C dlmem_xlate clean
	$(MAKE) -C core lint CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=1"
	$(MAKE) -C core lint CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 \
		-DVX_CFG_ISSUE_WIDTH=2"
	$(MAKE) -C core lint CONFIGS="-DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=4"
endif

# Network endpoints: every core's egress, ingress and store tracker of one
# cluster, joined by a request and a response network, at each shape (sockets,
# socket size, LSU blocks, LSU lanes) and once with Zacas. Every traffic mode
# runs under random stalls, remote LR/SC as the defined hardware behaviour;
# then the fixed latency schedule, whose CSV must match the SimX endpoints' run
# of the same schedule packet for packet. The last build has the remote LR/SC
# assert on and must abort; the final clean keeps a plain `run` from reusing it.
# $(1)=shape tag of the SimX test (sockets, socket size, LSU blocks, LSU lanes)
# $(2)=that shape's CONFIGS $(3)=seed
DLMEM_EP_CFG  := -DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_EXT_A_ENABLE
DLMEM_EP_SIMX := $(ROOT_DIR)/tests/unittest/dlmem_ep
define dlmem_ep_case
	$(MAKE) -C dlmem_ep clean
	$(MAKE) -C dlmem_ep CONFIGS="$(DLMEM_EP_CFG) $(2)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=random --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=hotspot --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=storeflood --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=loadflood --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=backpressure --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=lrsc --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=latency --csv=latency_$(1).csv"
	$(MAKE) -C $(DLMEM_EP_SIMX) run SHAPES=$(1) OPTS="--mode=latency --csv=$(CURDIR)/dlmem_ep/simx_latency_$(1).csv"
	python3 $(VORTEX_HOME)/hw/unittest/dlmem_ep/compare_latency.py \
		dlmem_ep/latency_$(1).csv dlmem_ep/simx_latency_$(1).csv
endef
# Posted row flits of remote DXA copies (DXA with mbarriers), injected at each
# socket's row port: every data word on its core's DMA port and every copy's
# completion on its local-memory port after the copy's words, in send order
# per socket and core, with no response; random copies under DMA and
# local-memory stalls, the endpoints' own random traffic in the same build, and
# the fixed row schedule, whose CSV must match the SimX endpoints' run row for
# row. A flit into a free CTA slot must stop the last build.
# $(1)=shape tag of the SimX test $(2)=that shape's CONFIGS $(3)=seed
DLMEM_EP_ROWS_CFG := $(DLMEM_EP_CFG) -DVX_CFG_EXT_DXA_ENABLE
define dlmem_ep_rows_case
	$(MAKE) -C dlmem_ep clean
	$(MAKE) -C dlmem_ep CONFIGS="$(DLMEM_EP_ROWS_CFG) $(2)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_ROWS_CFG) $(2)" OPTS="--mode=rows-random --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_ROWS_CFG) $(2)" OPTS="--mode=random --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_ROWS_CFG) $(2)" OPTS="--mode=rows --csv=rows_$(1).csv"
	$(MAKE) -C $(DLMEM_EP_SIMX) run SHAPES=$(1) CONFIGS="$(DLMEM_EP_ROWS_CFG) -DVX_CFG_EXT_MBAR_ENABLE" \
		OPTS="--mode=rows --csv=$(CURDIR)/dlmem_ep/simx_rows_$(1).csv"
	python3 $(VORTEX_HOME)/hw/unittest/dlmem_ep/compare_latency.py \
		dlmem_ep/rows_$(1).csv dlmem_ep/simx_rows_$(1).csv
endef
# st.async / red.async lanes (mbarriers): each core sends translated async
# lanes into every core, its own included; each destination ingress performs
# the store or add, then after its response a complete_tx of its bytes on the
# lane's mbarrier, then acks; no ack reaches a store tracker. Random lanes
# under local-memory stalls and response delays, then the fixed schedule, whose
# CSV must match the SimX endpoints' run row for row.
# $(1)=shape tag of the SimX test $(2)=that shape's CONFIGS $(3)=seed
define dlmem_ep_async_case
	$(MAKE) -C dlmem_ep clean
	$(MAKE) -C dlmem_ep CONFIGS="$(DLMEM_EP_CFG) $(2)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=async-random --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=async --csv=async_$(1).csv"
	$(MAKE) -C $(DLMEM_EP_SIMX) run SHAPES=$(1) OPTS="--mode=async --csv=$(CURDIR)/dlmem_ep/simx_async_$(1).csv"
	python3 $(VORTEX_HOME)/hw/unittest/dlmem_ep/compare_latency.py \
		dlmem_ep/async_$(1).csv dlmem_ep/simx_async_$(1).csv
endef
run-dlmem-ep:
ifeq ($(XLEN),64)
	$(call dlmem_ep_case,s1214,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4,1)
	$(call dlmem_ep_case,s1422,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=4 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2 -DVX_CFG_NUM_LSU_LANES=2,2)
	$(call dlmem_ep_case,s2114,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_LSU_LANES=4,3)
	$(call dlmem_ep_case,s2224,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2 -DVX_CFG_NUM_LSU_LANES=4,4)
	$(call dlmem_ep_case,s4112,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_LSU_LANES=2,5)
	$(call dlmem_ep_case,s4214,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4,6)
	$(call dlmem_ep_case,s2214z,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4 \
		-DVX_CFG_EXT_ZACAS_ENABLE,7)
	$(MAKE) -C dlmem_ep clean
	$(MAKE) -C dlmem_ep CONFIGS="$(DLMEM_EP_CFG) -DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2" LRSC_ASSERT=1
	! dlmem_ep/dlmem_ep --mode=lrsc > dlmem_ep/lrsc_assert.log 2>&1
	grep -q "remote LR/SC is not supported" dlmem_ep/lrsc_assert.log
	$(call dlmem_ep_rows_case,s1214,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4,11)
	$(call dlmem_ep_rows_case,s2114,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_LSU_LANES=4,12)
	$(call dlmem_ep_rows_case,s2224,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2 -DVX_CFG_NUM_LSU_LANES=4,13)
	$(call dlmem_ep_rows_case,s4214,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4,14)
	! dlmem_ep/dlmem_ep --mode=rows-retired > dlmem_ep/rows_retired.log 2>&1
	grep -q "DXA write into a retired CTA slot" dlmem_ep/rows_retired.log
	$(call dlmem_ep_async_case,s1214,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4,21)
	$(call dlmem_ep_async_case,s2114,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_LSU_LANES=4,22)
	$(call dlmem_ep_async_case,s2224,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2 -DVX_CFG_NUM_LSU_LANES=4,23)
	$(call dlmem_ep_async_case,s4214,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4,24)
	$(call dlmem_ep_async_case,s2214f,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4 \
		-DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_FPAMO_ENABLE,25)
	$(MAKE) -C dlmem_ep clean
endif

# Cache bank in the last-level role: directed fill/replay races around the
# atomic engine and the MSHR chains plus randomized traffic, checked against a
# reference memory. Ten sets: the synthesis-gate DUT as configured; the L1
# dcache LLC as built (2 ports and 2 banks, behind an unbuffered request
# crossbar) with Zacas; one LSU channel into one bank; a deferred data stage
# (LATENCY=3); write-through, also with two deferred stages (LATENCY=4); the
# L2/L3 shape (word = sector, 2-sector lines, 2 memory ports); and atomics
# compiled out, write-back and write-through, as in the default build, whose
# load/store ordering is the same bank logic. Those nine are the device's
# shared level, where a fence drains; the tenth, write-through above that
# level (IS_LLC=0, so no atomics), is where a fence walks and invalidates.
# Each set rebuilds: CONFIGS and CACHE_PARAMS are not make dependencies, so an
# extra run goes in the call that builds its set.
CACHE_BASE := -DVX_CFG_EXT_A_ENABLE
CACHE_L2   := WORD_SIZE=64 LINE_SIZE=128 SECTOR_SIZE=64 NUM_WAYS=8 LATENCY=4 NUM_BANKS=2 MEM_PORTS=2 CACHE_SIZE=32768
# $(1)=CONFIGS $(2)=CACHE_PARAMS $(3)=OPTS of an extra run on the same build
define cache_case
	$(MAKE) -C cache clean
	$(MAKE) -C cache CONFIGS="$(1)" CACHE_PARAMS="$(2)"
	$(MAKE) -C cache run CONFIGS="$(1)" CACHE_PARAMS="$(2)"
	$(if $(3),$(MAKE) -C cache run CONFIGS="$(1)" CACHE_PARAMS="$(2)" OPTS="$(3)")
endef
# Long stress, memory accepting 30% of the time: it shifts when fills and
# replays arrive, and response stalls (85% ready) hold the pipe across an
# atomic's settling writeback, the case the settle sweep directs.
CACHE_STALL := --tests=stress --seed=2 --stress-seeds=16 --stress-cycles=40000 --mem-ready=30
# Randomized traffic with fences mixed in, each draining or walking per set.
CACHE_FENCE := --tests=stress --seed=3 --stress-seeds=4 --stress-fence=4
# A CTA-scope fence (DLMEM, RV64 only) drains the first cache level although it
# is not the shared level: write-through and write-back L1s, with CTA fences
# also mixed into the randomized traffic.
CACHE_CTA  := AMO_ENABLE=0 IS_LLC=0 NUM_REQS=2 CTA_FENCE=1
run-cache:
	$(call cache_case,$(CACHE_BASE),,$(CACHE_FENCE))
	$(call cache_case,$(CACHE_BASE) -DVX_CFG_EXT_ZACAS_ENABLE,NUM_REQS=2 NUM_BANKS=2,$(CACHE_STALL))
	$(call cache_case,$(CACHE_BASE),NUM_REQS=1 NUM_BANKS=1)
	$(call cache_case,$(CACHE_BASE) -DVX_CFG_EXT_ZACAS_ENABLE,NUM_BANKS=2 LATENCY=3)
	$(call cache_case,$(CACHE_BASE),WRITEBACK=0 NUM_REQS=2,$(CACHE_FENCE))
	$(call cache_case,$(CACHE_BASE),WRITEBACK=0 NUM_REQS=2 LATENCY=4)
	$(call cache_case,$(CACHE_BASE) -DVX_CFG_EXT_ZACAS_ENABLE,$(CACHE_L2))
	$(call cache_case,,AMO_ENABLE=0)
	$(call cache_case,,AMO_ENABLE=0 WRITEBACK=0 NUM_REQS=2)
	$(call cache_case,,AMO_ENABLE=0 IS_LLC=0 WRITEBACK=0 NUM_REQS=2,$(CACHE_FENCE))
ifeq ($(XLEN),64)
	$(call cache_case,-DVX_CFG_EXT_DLMEM_ENABLE,$(CACHE_CTA) WRITEBACK=0,$(CACHE_FENCE))
	$(call cache_case,-DVX_CFG_EXT_DLMEM_ENABLE,$(CACHE_CTA) WRITEBACK=1,$(CACHE_FENCE))
endif

# Float atomics (RV64 only): the float unit against amo_ref at the configured
# latency, then at 1 and 5 to cover its stage split; the last-level cache bank
# (f32 FTZ) with float and inc/dec atomics in the directed rounds, the bursts and
# the randomized traffic, also two-ported with response stalls and with a
# deferred data stage; the local memory with inc/dec, and a float atomic sent
# to it aborting the run at the site assert; the endpoints carrying the 5-bit
# op (random traffic and the latency CSV against the SimX endpoints' s2214f
# shape); the translation's mbarrier checks with the wider op; and the core and
# the memory unit linted with them.
FPAMO_CFG := -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_FPAMO_ENABLE
CACHE_FPAMO := --tests=fpamo,stress --seed=5
define amo_fpu_case
	$(MAKE) -C amo_fpu clean
	$(MAKE) -C amo_fpu CONFIGS="$(1)"
	$(MAKE) -C amo_fpu run CONFIGS="$(1)" OPTS="$(2)"
endef
run-amo-fpu:
ifeq ($(XLEN),64)
	$(call amo_fpu_case,,--seed=1)
	$(call amo_fpu_case,-DVX_CFG_FPAMO_LATENCY=1,--seed=2 --rounds=50000)
	$(call amo_fpu_case,-DVX_CFG_FPAMO_LATENCY=5,--seed=3 --rounds=50000)
	$(MAKE) -C amo_fpu clean
else
	@echo "run-amo-fpu: float atomics are RV64 only; nothing to run at XLEN $(XLEN)"
endif
run-fpamo: run-amo-fpu
ifeq ($(XLEN),64)
	$(call cache_case,$(FPAMO_CFG),,$(CACHE_FPAMO))
	$(call cache_case,$(FPAMO_CFG),NUM_REQS=2 NUM_BANKS=2,$(CACHE_STALL))
	$(call cache_case,$(FPAMO_CFG),NUM_BANKS=2 LATENCY=3)
	$(call lmem_case,$(FPAMO_CFG))
	! local_mem/local_mem --neg=fpsite > local_mem/neg_fpsite.log 2>&1
	grep -q "atomic not supported at this site" local_mem/neg_fpsite.log
	$(call lmem_case,$(DLMEM_LMEM) $(FPAMO_CFG))
	$(call lmem_case,$(MBAR_LMEM) $(FPAMO_CFG))
	$(MAKE) -C local_mem clean
	$(call dlmem_ep_case,s2214f,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=4 \
		-DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_FPAMO_ENABLE,8)
	$(MAKE) -C dlmem_ep clean
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14 $(FPAMO_CFG) -DVX_CFG_EXT_MBAR_ENABLE,1,0,--seed=9,--mode=mbar)
	$(MAKE) -C dlmem_xlate clean
	$(MAKE) -C core lint CONFIGS="$(FPAMO_CFG)"
	$(MAKE) -C core lint CONFIGS="$(FPAMO_CFG) -DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_EXT_MBAR_ENABLE"
	$(MAKE) -C mem_unit lint CONFIGS="$(DLMEM_LMEM) $(FPAMO_CFG)"
	$(MAKE) -C mem_unit lint CONFIGS="$(MBAR_LMEM) $(FPAMO_CFG)"
else
	@echo "run-fpamo: float atomics are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# TCU FEDP datapath — executed per format so a tcu/tfr change is gated by CI.
# Each format must enable its own RTL datapath (FP16-only is the default). Covers
# the native TFR and the DPI reference. Float formats compare against the windowed
# FEDP reference (USE_FEDP) with the datapath window --W=25 and the per-format
# NUM_REGS; DPI compares discrete mul/add (--no-fused). Integer formats use the
# exact reference (no window). Switches mirror ci/regression.sh's tensor() suite.
TCU_BASE := -DSIMULATION -DSV_DPI -DVX_CFG_EXT_TCU_ENABLE
# USE_DSP=1 maps the native-TFR FEDP multipliers onto DSP48 (vs the default
# LUT/Wallace path). Forwarded to tcu_fedp; ignored by the non-TFR datapaths.
USE_DSP ?= 0
# $(1)=NUM_REGS $(2)=extra CONFIGS $(3)=run OPTS
define tcu_case
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp NUM_REGS=$(1) USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(2)"
	$(MAKE) -C tcu_fedp run NUM_REGS=$(1) USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) $(2)" OPTS="$(3)"
endef
# integer pair on one build (int8/uint8 share INT8; int4/uint4 share INT4)
# $(1)=type $(2)=enable $(3)=fmtA $(4)=fmtB
define tcu_int_pair
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE"
	$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE" OPTS="--fmt=$(3)"
	$(MAKE) -C tcu_fedp run USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_TYPE_$(1) -DVX_CFG_TCU_$(2)_ENABLE" OPTS="--fmt=$(4)"
endef
# Native-TFR float + integer formats; USE_DSP comes from the caller.
# The testbench latency derives from the configured VX_CFG_TCU_LATENCY; the
# last case pins the 2-stage multiply used for FPGA synthesis
# (VX_CFG_TCU_LATENCY=5).
define tcu_tfr_suite
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_TF32_ENABLE,--fmt=1 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP,--fmt=3 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_FP8_ENABLE,--fmt=4 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_FP8_ENABLE,--fmt=5 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_TFR -DUSE_FEDP -DVX_CFG_TCU_LATENCY=5,--fmt=2 --W=25)
	$(call tcu_int_pair,TFR,INT8,17,18)
	$(call tcu_int_pair,TFR,INT4,19,20)
endef
# H100 WGMMA (VX_CFG_TCU_H100_ENABLE): f16 destination (f16 C in, one RNE
# rounding per call) and the f32 destination of every WGMMA source type, all
# compared bit-exactly with sw/common/tcu_fedp_ref.h at the WGMMA FEDP width
# (4 words: k8 for 16-bit, k16 for 8-bit inputs). The knob needs the WGMMA
# shape (RV64, 32 threads, ISSUE_WIDTH 4, DXA + MBAR) in CONFIGS.
TCU_H100 := -DVX_CFG_TCU_H100_ENABLE -DVX_CFG_TCU_WGMMA_ENABLE -DVX_CFG_TCU_FP8_ENABLE \
            -DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_DXA_ENABLE \
            -DVX_CFG_EXT_MBAR_ENABLE -DVX_CFG_NUM_THREADS=32 -DVX_CFG_ISSUE_WIDTH=4
TCU_H100_RUNS := "--fmt=2 --fmt-d=2 --tests=120000" "--fmt=2 --W=25 --ulp=0" \
                 "--fmt=3 --W=25 --ulp=0" "--fmt=4 --W=25 --ulp=0" "--fmt=5 --W=25 --ulp=0"
# $(1)=TCU type $(2)=extra CONFIGS; one build, every run of TCU_H100_RUNS
define tcu_h100_case
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C tcu_fedp NUM_REGS=4 USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_TYPE_$(1) -DUSE_FEDP $(TCU_H100) $(2)"
	for o in $(TCU_H100_RUNS); do \
	  $(MAKE) -C tcu_fedp run NUM_REGS=4 USE_DSP=$(USE_DSP) CONFIGS="$(TCU_BASE) -DVX_CFG_TCU_TYPE_$(1) -DUSE_FEDP $(TCU_H100) $(2)" OPTS="$$o" || exit 1; \
	done
endef
# $(1) = TFR or DPI; TFR also runs the 2-stage multiply latency (5)
ifeq ($(XLEN),64)
define tcu_h100_suite
	$(call tcu_h100_case,$(1),)
	$(call tcu_h100_case,$(1),$(if $(filter TFR,$(1)),-DVX_CFG_TCU_LATENCY=5))
endef
else
define tcu_h100_suite
	@echo "H100 WGMMA FEDP cases are RV64 only; nothing to run at XLEN $(XLEN)"
endef
endif
run-tcu:
	# native TFR — LUT/Wallace multipliers (USE_DSP=0)
	$(call tcu_tfr_suite)
	# DPI reference — float (discrete mul/add, --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI -DVX_CFG_TCU_TF32_ENABLE,--fmt=1 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI,--fmt=2 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI,--fmt=3 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI -DVX_CFG_TCU_FP8_ENABLE,--fmt=4 --no-fused)
	$(call tcu_case,1,-DVX_CFG_TCU_TYPE_DPI -DVX_CFG_TCU_FP8_ENABLE,--fmt=5 --no-fused)
	# DPI reference — integer
	$(call tcu_int_pair,DPI,INT8,17,18)
	$(call tcu_int_pair,DPI,INT4,19,20)
	$(call tcu_h100_suite,TFR)
	$(call tcu_h100_suite,DPI)

# The native TFR formats again with the plain arithmetic that every other
# simulation uses in place of the bit-level multipliers and adders.
run-tcu-plain: export ARITH := plain
run-tcu-plain:
	$(call tcu_tfr_suite)
	$(call tcu_h100_suite,TFR)

# Same native-TFR formats as run-tcu, but with the multipliers mapped onto DSP48
# (USE_DSP=1). USE_DSP is bit-identical to the LUT path by contract, so the same
# references apply — a mismatch here is a DSP-packing bug.
run-tcu-dsp: USE_DSP := 1
run-tcu-dsp:
	$(call tcu_tfr_suite)
	$(call tcu_h100_suite,TFR)

# Tile buffers through H100 wgmma descriptors: the bench's own Makefile sets
# the knob's shape. Three seeds of 80 phases each; the final clean keeps a
# plain build from reusing the H100 objects.
run-tcu-tbuf:
ifeq ($(XLEN),64)
	$(MAKE) -C tcu_tbuf clean
	$(MAKE) -C tcu_tbuf
	$(MAKE) -C tcu_tbuf run OPTS="--seed=1 --phases=80"
	$(MAKE) -C tcu_tbuf run OPTS="--seed=2 --phases=80"
	$(MAKE) -C tcu_tbuf run OPTS="--seed=3 --phases=80"
	$(MAKE) -C tcu_tbuf clean
else
	@echo "run-tcu-tbuf: H100 wgmma descriptors are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The WGMMA CTA gate: directed same-cycle starts and random runs, knob off and,
# at XLEN 64, with the H100 knob.
run-tcu-lockstep:
	$(MAKE) -C tcu_lockstep clean
	$(MAKE) -C tcu_lockstep
	$(MAKE) -C tcu_lockstep run OPTS="--seed=1"
	$(MAKE) -C tcu_lockstep clean
ifeq ($(XLEN),64)
	$(MAKE) -C tcu_lockstep H100=1
	$(MAKE) -C tcu_lockstep run H100=1 OPTS="--seed=2"
	$(MAKE) -C tcu_lockstep clean
endif

clean:
	$(MAKE) -C generic_queue clean
	$(MAKE) -C mem_scheduler clean
	$(MAKE) -C cache clean
	$(MAKE) -C core clean
	$(MAKE) -C issue clean
	$(MAKE) -C local_mem clean
	$(MAKE) -C lmem_switch clean
	$(MAKE) -C mem_unit clean
	$(MAKE) -C mbar_waiters clean
	$(MAKE) -C bg_unit clean
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C kmu clean
	$(MAKE) -C dxa_core clean
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C tcu_tbuf clean
	$(MAKE) -C tcu_lockstep clean
	$(MAKE) -C cp_arbiter clean
	$(MAKE) -C cp_engine clean
	$(MAKE) -C cp_launch clean
	$(MAKE) -C cp_dcr_proxy clean
	$(MAKE) -C cp_unpack clean
	$(MAKE) -C cp_axil_regfile clean
	$(MAKE) -C cp_axi_path clean
	$(MAKE) -C cp_dma clean
	$(MAKE) -C cp_core clean
	$(foreach u,$(NOC_UNITS),$(MAKE) -C $(u) clean &&) true
	$(MAKE) -C fma_unit clean
	$(MAKE) -C fdiv_unit clean
	$(MAKE) -C fsqrt_unit clean
	$(MAKE) -C fcvt_unit clean
	$(MAKE) -C fdivsqrt_unit clean
	$(foreach u,$(DLMEM_UNITS),$(MAKE) -C $(u) clean &&) true
	$(foreach u,$(H100_SM_UNITS),$(MAKE) -C $(u) clean &&) true

# The H100 SM path (RV64; VX_CFG_H100_SM_ENABLE). Each RTL bench runs with its
# SimX twin on the same cases, and their per-request timing CSVs must match.
H100_SM_COMMON := -DVX_CFG_H100_SM_ENABLE -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE
H100_SM_BASE := $(H100_SM_COMMON) -DVX_CFG_NUM_THREADS=32
# $(1)=bench dir $(2)=twin dir under tests/unittest $(3)=CONFIGS $(4)=OPTS $(5)=make variables of the bench
define h100_twin_case
	$(MAKE) -C $(1) clean $(5)
	$(MAKE) -C $(1) CONFIGS="$(3)" $(5)
	$(MAKE) -C $(1) run CONFIGS="$(3)" $(5) OPTS="$(4) --csv=$(CURDIR)/$(1)/rtl.csv"
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/$(2) clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/$(2) run CONFIGS="$(3)" OPTS="$(4) --csv=$(CURDIR)/$(1)/simx.csv"
	cmp $(1)/rtl.csv $(1)/simx.csv
endef
# The SM array's shared class: wavefronts over 4-B banks, atomic passes,
# per-request latency against smem_bank_ref.h, TCU row reads ahead of the LSU
# on the read port (SramPortRef), one wavefront a cycle over the LSU blocks
# (issue width 4), counted DLMEM lanes, data held by the array itself; with
# mbarriers, every op's response time, word and bank event against
# smem_bank_ref.h / mbar_ref.h, the op queue's issue intervals and depth, and
# one warp's phase checks over all lanes (one pass per word and token phase).
run-lmem-banks:
ifeq ($(XLEN),64)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE),--seed=1)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_ISSUE_WIDTH=4,--seed=2)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_EXT_DLMEM_ENABLE,--seed=3)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_COMMON) -DVX_CFG_NUM_THREADS=16,--seed=4)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_EXT_MBAR_ENABLE,--seed=5)
	$(MAKE) -C sm_sram clean
else
	@echo "run-lmem-banks: the H100 SM path is RV64 only (skipped at XLEN $(XLEN))"
endif

# Every client of the SM array's ports at once (TCU, DXA and DSMEM row reads,
# DXA row writes, merged DSMEM slots, cp.async warp writes, DXA and DSMEM
# one-lane atomics, LSU loads, stores and atomics): per cycle the read, write
# and AMO grants of SramPortRef, one RD_AMO grant over the bank pairs (with an
# mbarrier op under MBAR), a split change taking effect at once; again with
# non-default priority levels; directed global cases on a full L1 (same
# old-table index drawn twice, the victim looked up as it is drawn, a
# store-allocate beside another block's hit on its victim).
run-sm-sram:
ifeq ($(XLEN),64)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE),--unified --seed=11 --random=4000)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_SM_SRAM_RD_PRI_TCU=3 -DVX_CFG_SM_SRAM_WR_PRI_CPASYNC=0,--unified --seed=12 --random=4000)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_EXT_MBAR_ENABLE,--unified --seed=13 --random=4000)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE),--directed --seed=14)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_ISSUE_WIDTH=4,--directed --seed=15)
	$(MAKE) -C sm_sram clean
else
	@echo "run-sm-sram: the H100 SM path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The SM's L1 on the unified array (VX_sm_l1 beside VX_sm_sram): sector fills,
# word-valid store allocate, in-set and age-list victims, atomic clears,
# non-cacheable borrowed slots, whole-L1 invalidation and line requests with
# sector masks against l1_slot_ref.h; overlapped hazards against a flat memory
# in program order; both index hashes.
run-l1h100:
ifeq ($(XLEN),64)
	$(call h100_twin_case,l1h100,l1_sector,$(H100_SM_BASE),--seed=1)
	$(call h100_twin_case,l1h100,l1_sector,$(H100_SM_BASE) -DVX_CFG_L1_INDEX_HASH=0,--seed=2)
	$(MAKE) -C l1h100 clean
else
	@echo "run-l1h100: the H100 SM path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The SM port (VX_sm_port with its ingress gate): every leave cycle against
# sm_port_ref.h's SmEgressRef, each stream's rate against its flit formula, the
# 5 : 1 ingress gate, the ejection link, back-pressure from the L2 and
# SM-to-SM sinks; then a 64-B egress.
# The SimX twin runs the same scenarios against the same formulas; its port also
# splits items into memory blocks (the RTL's adapter), so no CSV is compared.
define sm_port_case
	$(MAKE) -C sm_port clean
	$(MAKE) -C sm_port CONFIGS="$(1)"
	$(MAKE) -C sm_port run CONFIGS="$(1)" OPTS="--csv=$(CURDIR)/sm_port/rtl.csv"
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/sm_port clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/sm_port run CONFIGS="$(1)"
endef
run-sm-port:
ifeq ($(XLEN),64)
	$(call sm_port_case,$(H100_SM_BASE))
	$(call sm_port_case,$(H100_SM_BASE) -DVX_CFG_EXT_DLMEM_ENABLE)
	$(call sm_port_case,$(H100_SM_BASE) -DVX_CFG_EXT_DLMEM_ENABLE -DVX_CFG_SM_EGRESS_BYTES=64)
	$(MAKE) -C sm_port clean
else
	@echo "run-sm-port: the H100 SM path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The network's link (VX_link): random stalls at 0, 1, 3 and 7 stages, 1:1, 2:1
# and 4:1, link clocks of 1/4 to 2 per core cycle and short credits, cycle for
# cycle against link_ref.h; then the SimX link against the same model.
run-noc-link:
	$(MAKE) -C noc_link run
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/noc_link run

# The packet format and the four policy modules against packet_ref.h, on the
# built-in shape and with 1, 2 and 4 partitions of 64 SMs.
NOC_SHAPE := -DVX_CFG_H100_ORG_ENABLE -DVX_CFG_NUM_THREADS=32 -DVX_CFG_GPCS_PER_PARTITION=4 -DVX_CFG_CPCS_PER_GPC=2 \
	-DVX_CFG_TPCS_PER_CPC=4 -DVX_CFG_SMS_PER_TPC=2 -DVX_CFG_LTCS_PER_MP=4 -DVX_CFG_SLICES_PER_LTC=4
define noc_packet_case
	$(MAKE) -C noc_packet clean
	$(MAKE) -C noc_packet run CONFIGS="$(1)"
endef
run-noc-packet:
	$(call noc_packet_case,)
ifeq ($(XLEN),64)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_NUM_PARTITIONS=1 -DVX_CFG_MPS_PER_PARTITION=4)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_NUM_PARTITIONS=2 -DVX_CFG_MPS_PER_PARTITION=4)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_NUM_PARTITIONS=4 -DVX_CFG_MPS_PER_PARTITION=2)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_NUM_PARTITIONS=4 -DVX_CFG_MPS_PER_PARTITION=4 -DVX_CFG_DRAM_MODEL_HBM2 -DVX_CFG_DRAM_CHANNELS=64)
endif
	$(MAKE) -C noc_packet clean

# The two adapters back to back (VX_noc_mem_path) between today's memory buses:
# what enters leaves unchanged, at the link's rate; the built-in shape, then the
# H100 SM path with float atomics. Then the fence over several ports in SimX, on
# full-rate links and on slow ones.
define noc_adapter_case
	$(MAKE) -C noc_adapter clean
	$(MAKE) -C noc_adapter run $(1)
endef
define noc_adapter_simx
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/noc_adapter clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/noc_adapter run CONFIGS="$(1)"
endef
run-noc-adapter:
	$(call noc_adapter_case,)
ifeq ($(XLEN),64)
	$(call noc_adapter_case,CONFIGS="$(H100_SM_BASE) -DVX_CFG_L2_ENABLE -DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_EXT_FPAMO_ENABLE")
endif
	$(MAKE) -C noc_adapter clean
	$(call noc_adapter_simx,)
	$(call noc_adapter_simx,-DVX_CFG_NOC_LINK_SER=2 -DVX_CFG_NOC_LINK_STAGES=3)

# The front end's PEs; the benches and their SimX twins build with the switch on. Each bench's
# CSV must equal its twin's row for row (the twins check themselves against the goldens):
# the warp-op unit and its per-warp issue hold under random streams at the default knobs and with
# every knob at its floor (completion-queue pressure); the uniform datapath (UR file, scoreboard UR mask, operand
# substitution, uniform PE) at the default latency and at a long one.
# $(1)=bench dir $(2)=CONFIGS $(3)=rows compared (grep pattern)
define fe_bench_case
	$(MAKE) -C $(1) clean
	$(MAKE) -C $(1) CONFIGS="$(2)"
	$(MAKE) -C $(1) run CONFIGS="$(2)" OPTS="--csv=hw.csv"
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/$(1) clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/$(1) CONFIGS="$(2)"
	$(ROOT_DIR)/tests/unittest/$(1)/$(1) --csv=$(CURDIR)/$(1)/sw.csv
	grep '$(3)' $(1)/hw.csv > $(1)/hw_cmp.csv
	grep '$(3)' $(1)/sw.csv > $(1)/sw_cmp.csv
	diff -q $(1)/hw_cmp.csv $(1)/sw_cmp.csv || { diff $(1)/hw_cmp.csv $(1)/sw_cmp.csv | head -20; false; }
endef
comma := ,
WARP_OPS_SHAPE := -DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=8
run-warp-ops:
	$(call fe_bench_case,warp_ops,$(WARP_OPS_SHAPE),^[01]$(comma))
	$(call fe_bench_case,warp_ops,-DVX_CFG_NUM_THREADS=4 -DVX_CFG_NUM_WARPS=4,^[01]$(comma))
	$(call fe_bench_case,warp_ops,$(WARP_OPS_SHAPE) -DWOP_BENCH_PORTS=2,^[0-3]$(comma))
	$(call fe_bench_case,warp_ops,$(WARP_OPS_SHAPE) -DWOP_BENCH_PORTS=4,^[0-7]$(comma))
	$(MAKE) -C warp_ops clean

UNIFORM_SHAPE := -DVX_CFG_NUM_THREADS=8 -DVX_CFG_NUM_WARPS=4
run-uniform:
	$(call fe_bench_case,uniform,$(UNIFORM_SHAPE),.)
	$(MAKE) -C uniform clean
