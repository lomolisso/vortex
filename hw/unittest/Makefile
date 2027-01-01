ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

# Distributed local memory units: the feature is RV64 only. A unit is listed
# once its directory exists, so its bench can land without touching the lists.
DLMEM_UNIT_DIRS := cta_gang cluster_dispatch bar_unit dlmem_xlate dlmem_ep
DLMEM_UNITS := $(if $(filter 64,$(XLEN)),$(patsubst %/Makefile,%,$(wildcard $(addsuffix /Makefile,$(DLMEM_UNIT_DIRS)))))
# The H100 SM path's units: RV64 only, listed once their directory exists.
H100_SM_UNIT_DIRS := sm_sram l1h100 sm_port
H100_SM_UNITS := $(if $(filter 64,$(XLEN)),$(patsubst %/Makefile,%,$(wildcard $(addsuffix /Makefile,$(H100_SM_UNIT_DIRS)))))
# These set their own machine shape: a CONFIGS on make's command line would
# replace it.
TCU_UNITS := $(if $(filter 64,$(XLEN)),tcu_fetch)
# The shared L2's slice, and slices of several partitions with the links between
# them: their benches build the machine shape of the H100 path.
L2_UNITS := $(if $(filter 64,$(XLEN)),l2_slice part_link ltc hub)
NOC_UNITS := noc_link noc_packet noc_adapter noc_switch noc_xbar noc_xbar_chk noc_fence noc_mem_bus sm2sm

all:
	$(MAKE) -C ram
	$(MAKE) -C generic_queue
	$(MAKE) -C mem_scheduler
	$(MAKE) -C cache
	$(MAKE) -C hash
	$(MAKE) -C cache_mem_bp
	$(MAKE) -C cache_rand
	$(MAKE) -C mem_to_axi
	$(MAKE) -C core
	$(MAKE) -C issue
	$(MAKE) -C issue_credit
	$(MAKE) -C lmem_switch
	$(MAKE) -C mem_unit
	$(MAKE) -C tcu_fedp
	$(MAKE) -C cta_dispatcher
	$(MAKE) -C kmu
	$(MAKE) -C dxa_core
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
	$(MAKE) -C stream_arb
	$(MAKE) -C stream_arb_fair
	$(MAKE) -C stream_arb_model
	$(MAKE) -C cp_core
	$(foreach u,$(NOC_UNITS),$(MAKE) -C $(u) &&) true
	$(MAKE) -C fma_unit
	$(MAKE) -C fdiv_unit
	$(MAKE) -C fsqrt_unit
	$(MAKE) -C fcvt_unit
	$(MAKE) -C fdivsqrt_unit
	$(foreach u,$(L2_UNITS),$(MAKE) -C $(u) &&) true
	$(foreach u,$(DLMEM_UNITS),$(MAKE) -C $(u) &&) true
	$(foreach u,$(H100_SM_UNITS),$(MAKE) -C $(u) CONFIGS="$(CONFIGS) $(H100_SM_BASE)" &&) true
	$(foreach u,$(TCU_UNITS),$(MAKE) -C $(u) &&) true
	$(MAKE) -C serial_muldiv
	$(MAKE) -C serial_div_shapes
	$(MAKE) -C fpu_rand

run:
	$(MAKE) -C ram run
	$(MAKE) -C generic_queue run
	$(MAKE) -C mem_scheduler run
	$(MAKE) -C cache run
	$(MAKE) -C hash run-all
	$(MAKE) -C cache_mem_bp run
	$(MAKE) -C mem_to_axi run
	$(MAKE) -C core run
	$(MAKE) -C issue run
	$(MAKE) -C issue_credit run
	$(MAKE) -C lmem_switch run
	$(MAKE) -C mem_unit run
	$(MAKE) -C tcu_fedp run
	$(MAKE) -C cta_dispatcher run
	$(MAKE) -C kmu run
	$(MAKE) -C dxa_core run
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
	$(MAKE) -C stream_arb run
	$(MAKE) -C stream_arb_fair run
	$(MAKE) -C stream_arb_model run
	$(MAKE) -C cp_core run
	$(foreach u,$(NOC_UNITS),$(MAKE) -C $(u) run &&) true
	$(MAKE) -C fma_unit run
	$(MAKE) -C fdiv_unit run
	$(MAKE) -C fsqrt_unit run
	$(MAKE) -C fcvt_unit run
	$(MAKE) -C fdivsqrt_unit run
	$(foreach u,$(L2_UNITS),$(MAKE) -C $(u) run &&) true
	$(foreach u,$(DLMEM_UNITS),$(MAKE) -C $(u) run &&) true
	$(foreach u,$(H100_SM_UNITS),$(MAKE) -C $(u) run CONFIGS="$(CONFIGS) $(H100_SM_BASE)" &&) true
	$(foreach u,$(TCU_UNITS),$(MAKE) -C $(u) run &&) true
	$(MAKE) -C serial_muldiv run
	$(MAKE) -C serial_div_shapes run

# FPU arithmetic units only — executed (not just built) so CI gates correctness.
run-fpu:
	$(MAKE) -C fma_unit run
	$(MAKE) -C fma_unit clean
	$(MAKE) -C fma_unit run FLEN=64 LATENCY=8
	$(MAKE) -C fma_unit clean
	$(MAKE) -C fma_unit run FLEN=64 LATENCY=12
	$(MAKE) -C fma_unit clean
	$(MAKE) -C fdiv_unit run
	$(MAKE) -C fdiv_unit clean
	$(MAKE) -C fdiv_unit run FLEN=64 LATENCY=32
	$(MAKE) -C fdiv_unit clean
	$(MAKE) -C fsqrt_unit run
	$(MAKE) -C fsqrt_unit clean
	$(MAKE) -C fsqrt_unit run FLEN=64 LATENCY=32
	$(MAKE) -C fsqrt_unit clean
	$(MAKE) -C fcvt_unit run
	$(MAKE) -C fcvt_unit clean
	$(MAKE) -C fcvt_unit run FLEN=64
	$(MAKE) -C fcvt_unit clean
	$(MAKE) -C fdivsqrt_unit run
	$(MAKE) -C fdivsqrt_unit clean
	$(MAKE) -C fdivsqrt_unit run FLEN=64 LATENCY=32
	$(MAKE) -C fdivsqrt_unit clean

MBAR_LMEM := -DVX_CFG_EXT_A_ENABLE
# The LSU-side global/local switch, at each LSU lane count: mixed-lane
# requests under independent port back-pressure, and the widest attribute with
# Zacas.
define lmem_switch_case
	$(MAKE) -C lmem_switch clean
	$(MAKE) -C lmem_switch CONFIGS="$(1)"
	$(MAKE) -C lmem_switch run CONFIGS="$(1)"
endef
# The memory unit is linted with the switch's remote leg, the store-acknowledging
# ingress input and the commit reports wired. The shared-memory array itself is
# tested by run-lmem-banks and run-sm-sram.
run-lmem:
	$(call lmem_switch_case,-DVX_CFG_NUM_LSU_LANES=16)
	$(call lmem_switch_case,-DVX_CFG_NUM_LSU_LANES=32)
	$(call lmem_switch_case,-DVX_CFG_NUM_LSU_LANES=16 $(MBAR_LMEM) -DVX_CFG_EXT_ZACAS_ENABLE)
ifeq ($(XLEN),64)
	$(MAKE) run-mbar-waiters
	$(MAKE) -C mem_unit lint CONFIGS="$(MBAR_LMEM)"
	$(MAKE) -C mem_unit lint CONFIGS="$(MBAR_LMEM) -DVX_CFG_ISSUE_WIDTH=2"
endif

# The mbarrier waiter table (RV64 only): directed release timings (wake on a
# flip, the time limit, every warp on one object and on many, a retire racing a
# flip, ...) and random try_wait lifecycles checked cycle by cycle against a
# model of the table. At the default time limit; with no suspension at all and 16
# warps; at a short limit, so the random runs reach it often, also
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
	$(call mbar_waiters_case,-DVX_CFG_MBAR_SUSPEND_CYCLES=0 -DVX_CFG_NUM_WARPS=16,--seed=2)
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
# model of the queue; at the default shape, with 8 warps and a 256 KB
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
	$(call dxa_completion_case,-DVX_CFG_NUM_WARPS=8 -DVX_CFG_LMEM_LOG_SIZE=18,--seed=2)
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
# source line from the issuer's local memory under request back-pressure and in-order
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
	$(call dxa_bulk_case,)
	$(call dxa_bulk_case,-DVX_CFG_NUM_WARPS=8)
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
# against the groups pending. At the default shape, with 8 warps (the FIFO
# and boundaries fill), with 7 slots (they fill), with two packets per warp, and
# with 16 threads.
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
	$(call cpa_unit_case,-DVX_CFG_LSU_PENDING_SIZE=8)
	$(call cpa_unit_case,-DVX_CFG_NUM_LSU_LANES=16)
	$(call cpa_unit_case,-DVX_CFG_NUM_THREADS=16)
	$(call cpa_unit_case,-DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_LSU_LANES=16)
	$(MAKE) -C cpa_unit clean
else
	@echo "run-cpa-unit: mbarriers are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The bulk async-group unit (RV64 only, DXA with mbarriers): directed timing
# (a satisfied wait pulses its unlock at T+1, a completion at T satisfies a
# waiting warp's unlock at T+2, a commit at T gives the next operation the new
# group's seq at T+1, a completed head retires at T+2), the stalls at 63
# operations in the open group and with every group number committed, and the release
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
	$(call bg_unit_case,-DVX_CFG_NUM_WARPS=8 -DVX_CFG_BULK_GROUPS=8)
	$(call bg_unit_case,-DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_THREADS=16)
	$(MAKE) -C bg_unit clean
else
	@echo "run-bg-unit: mbarriers are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# CTA launch path: the KMU's cluster walk under launch-bus back-pressure, and
# the dispatcher's slot placement across launches checked against SimX's
# per-launch pointer reset, with 4 and 8 CTA slots. Both
# also carry the cluster rank to the CSR read-back, up to the largest cluster
# (8 cores) and with a 256 KB local memory; the KMU carries the sticky cluster
# policy, and the dispatcher takes pinned blocks into their forced slots, writes
# every block's peer row, and reports each pinned block's CTA_DONE event once,
# holding its slot until the event leaves. Two builds cap the slots at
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
	$(call cta_case,-DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_SM_MAX_BLOCKS=4)
	$(call cta_case,-DVX_CFG_NUM_CORES=8)
	$(call cta_case,-DVX_CFG_NUM_WARPS=8 -DVX_CFG_LMEM_LOG_SIZE=18)
	$(call cta_case,-DVX_CFG_NUM_THREADS=16 -DVX_CFG_SMS_PER_TPC=2 -DVX_CFG_NUM_WARPS=8 \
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
	$(MAKE) -C cluster_dispatch CONFIGS="$(CD_$(1))"
	$(MAKE) -C cluster_dispatch run CONFIGS="$(CD_$(1))" OPTS="--csv=rtl_$(1).csv"
	$(MAKE) -C $(ROOT_DIR)/sim/simx DESTDIR=$(CURDIR)/cluster_dispatch/simx_$(1) \
		$(CURDIR)/cluster_dispatch/simx_$(1)/cluster_dispatch_test CONFIGS="$(CD_$(1))"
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
	$(MAKE) run-dlmem-gang
	$(MAKE) run-dlmem-xlate
	$(MAKE) run-dlmem-ep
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
# $(5)=LMEM_LOG_SIZE $(6)=seed $(7)=other CONFIGS
# The placement's caps are build-time, so each shape builds its own SimX twin.
define cta_gang_case
	$(MAKE) -C $(ROOT_DIR)/sim/simx DESTDIR=$(CURDIR)/cta_gang/simx_h$(6) $(CURDIR)/cta_gang/simx_h$(6)/cta_gang_test \
		CONFIGS="-DVX_CFG_NUM_CORES=$(1) -DVX_CFG_SOCKET_SIZE=$(2) \
		-DVX_CFG_NUM_WARPS=$(3) -DVX_CFG_DLMEM_MAX_CLUSTER=$(4) -DVX_CFG_LMEM_LOG_SIZE=$(5) -DVX_CFG_L2_ENABLE $(7)"
	$(MAKE) -C cta_gang clean
	$(MAKE) -C cta_gang CONFIGS="-DVX_CFG_NUM_CORES=$(1) \
		-DVX_CFG_SOCKET_SIZE=$(2) -DVX_CFG_NUM_WARPS=$(3) -DVX_CFG_DLMEM_MAX_CLUSTER=$(4) -DVX_CFG_LMEM_LOG_SIZE=$(5) $(7)"
	$(MAKE) -C cta_gang run CONFIGS="-DVX_CFG_NUM_CORES=$(1) \
		-DVX_CFG_SOCKET_SIZE=$(2) -DVX_CFG_NUM_WARPS=$(3) -DVX_CFG_DLMEM_MAX_CLUSTER=$(4) -DVX_CFG_LMEM_LOG_SIZE=$(5) $(7)" \
		OPTS="--seed=$(6) --csv=placement_c$(1)s$(2)w$(3)m$(4)_$(6).csv --cbar-csv=cbar_c$(1)s$(2)w$(3)m$(4)_$(6).csv \
		--cbarx-csv=cbarx_c$(1)s$(2)w$(3)m$(4)_$(6).csv"
	cta_gang/simx_h$(6)/cta_gang_test --shape=$(1),$(2),$(3),$(4),$(5) --csv=cta_gang/simx_placement_c$(1)s$(2)w$(3)m$(4)_$(6).csv \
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
	$(MAKE) -C bar_unit CONFIGS="$(1)"
	$(MAKE) -C bar_unit run CONFIGS="$(1)" OPTS="--seed=$(2)"
endef
run-dlmem-gang:
ifeq ($(XLEN),64)
	$(call cta_gang_case,1,1,4,1,18,1,)
	$(call cta_gang_case,2,1,4,2,18,2,)
	$(call cta_gang_case,2,2,8,2,18,3,)
	$(call cta_gang_case,4,2,4,2,18,4,)
	$(call cta_gang_case,4,4,8,4,18,5,)
	$(call cta_gang_case,8,2,4,8,18,6,)
	$(call cta_gang_case,8,4,8,4,18,7,)
	$(call cta_gang_case,8,1,8,8,18,8,)
	$(call cta_gang_case,4,2,4,4,18,9,-DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_L3_ENABLE)
	$(call cta_gang_case,6,2,4,3,18,10,)
	$(call cta_gang_case,4,2,16,4,18,11,-DVX_CFG_NUM_THREADS=16)
	$(call cta_gang_case,16,4,4,16,18,12,)
	$(call cta_gang_case,16,4,8,16,18,13,)
	$(call cta_gang_case,4,1,4,4,18,14,-DVX_CFG_NUM_THREADS=16 -DVX_CFG_CPCS_PER_GPC=2 -DVX_CFG_TPCS_PER_CPC=2)
	$(call cta_gang_case,4,2,4,4,18,15,-DVX_CFG_NUM_THREADS=16 -DVX_CFG_CPCS_PER_GPC=2 -DVX_CFG_SMS_PER_TPC=2)
	$(call cta_gang_case,16,2,16,16,18,16,-DVX_CFG_NUM_THREADS=16 -DVX_CFG_CPCS_PER_GPC=2 -DVX_CFG_TPCS_PER_CPC=4 -DVX_CFG_SMS_PER_TPC=2)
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
# 8 and 16, core fields wider than the rank field (NCC 8 and 16 over MAX 3, 4
# and 8), second-cluster core ids, 16 and 32 lanes, 1 and 2 blocks, and Zacas.
# MAX 3 has no vectors, so it runs random traffic only. The full runs also feed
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
# build sends a remote lane, holds a fence until the release unit grants it and
# a local access's fence until its bank commit, and holds a release AMO the
# same way; the final clean keeps a plain `run` from reusing it.
# Then the core elaborates and lints with the stages and the DLMEM endpoints in
# place, at 1 core, at 8 cores with two LSU blocks and two cores per socket,
# and at 4 cores in one socket.
# $(1)=CONFIGS $(2)=CORE_ID $(3)=OOB_ASSERT $(4)=OPTS $(5),$(6)=OPTS of extra runs
define dlmem_xlate_case
	$(MAKE) -C dlmem_xlate clean
	$(MAKE) -C dlmem_xlate CONFIGS="$(1)" CORE_ID=$(2) OOB_ASSERT=$(3)
	$(if $(4),$(MAKE) -C dlmem_xlate run CONFIGS="$(1)" CORE_ID=$(2) OOB_ASSERT=$(3) \
		OPTS="$(4)")
	$(if $(5),$(MAKE) -C dlmem_xlate run CONFIGS="$(1)" CORE_ID=$(2) OOB_ASSERT=$(3) \
		OPTS="$(5)")
	$(if $(6),$(MAKE) -C dlmem_xlate run CONFIGS="$(1)" CORE_ID=$(2) OOB_ASSERT=$(3) \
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
		-DVX_CFG_NUM_THREADS=16 -DVX_CFG_LMEM_LOG_SIZE=18,5,0,--seed=4)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=4 -DVX_CFG_NUM_WARPS=16 \
		-DVX_CFG_DLMEM_MAX_CLUSTER=4 -DVX_CFG_LMEM_LOG_SIZE=17 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_LANES=16,6,0,--seed=5)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=16 -DVX_CFG_SOCKET_SIZE=4 \
		-DVX_CFG_NUM_WARPS=16 -DVX_CFG_DLMEM_MAX_CLUSTER=8 -DVX_CFG_LMEM_LOG_SIZE=18 -DVX_CFG_EXT_A_ENABLE \
		-DVX_CFG_EXT_ZACAS_ENABLE,25,0,--seed=6)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=16 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_DLMEM_MAX_CLUSTER=16 -DVX_CFG_LMEM_LOG_SIZE=14,13,0,--mode=random --seed=12)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=16 -DVX_CFG_SOCKET_SIZE=4 \
		-DVX_CFG_NUM_WARPS=16 -DVX_CFG_DLMEM_MAX_CLUSTER=16 -DVX_CFG_LMEM_LOG_SIZE=18 -DVX_CFG_EXT_A_ENABLE \
		-DVX_CFG_EXT_ZACAS_ENABLE,25,0,--mode=random --seed=14)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 \
		-DVX_CFG_NUM_WARPS=4 -DVX_CFG_DLMEM_MAX_CLUSTER=3 -DVX_CFG_LMEM_LOG_SIZE=15 \
		-DVX_CFG_NUM_LSU_LANES=16,10,0,--mode=random --seed=7)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14,1,1,--mode=random --no-oob --seed=8)
	! dlmem_xlate/dlmem_xlate --mode=oob > dlmem_xlate/oob.log 2>&1
	grep -q "DLMEM access out of bounds" dlmem_xlate/oob.log
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14 -DVX_CFG_EXT_A_ENABLE,1,0,--seed=9,--mode=mbar,--mode=mbar-remote)
	! dlmem_xlate/dlmem_xlate --mode=mbar-global > dlmem_xlate/mbar_global.log 2>&1
	grep -q "mbarrier op on a global address" dlmem_xlate/mbar_global.log
	! dlmem_xlate/dlmem_xlate --mode=mbar-remote-wait > dlmem_xlate/mbar_remote_wait.log 2>&1
	grep -q "remote mbarrier wait is not supported" dlmem_xlate/mbar_remote_wait.log
	! dlmem_xlate/dlmem_xlate --mode=mbar-remote-trywait > dlmem_xlate/mbar_remote_trywait.log 2>&1
	grep -q "remote mbarrier wait is not supported" dlmem_xlate/mbar_remote_trywait.log
	! dlmem_xlate/dlmem_xlate --mode=mbar-samecore-wait > dlmem_xlate/mbar_samecore_wait.log 2>&1
	grep -q "remote mbarrier wait is not supported" dlmem_xlate/mbar_samecore_wait.log
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_WARPS=8 \
		-DVX_CFG_LMEM_LOG_SIZE=16 -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_DXA_ENABLE,2,0,--seed=11,--mode=mbar,--mode=remote)
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14,0,0,--mode=remote,--mode=fence,--mode=rl)
	$(MAKE) -C dlmem_xlate clean
	$(MAKE) -C core lint CONFIGS="-DVX_CFG_NUM_CORES=1"
	$(MAKE) -C core lint CONFIGS="-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 \
		-DVX_CFG_ISSUE_WIDTH=2"
	$(MAKE) -C core lint CONFIGS="-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=4"
endif

# Network endpoints: every SM's egress, ingress, store acknowledgements and
# releases, joined by the SM-to-SM network, at each shape (TPCs, SMs per TPC, LSU
# blocks, LSU lanes), at a whole GPC and once with Zacas. Every traffic mode
# runs under random stalls, remote LR/SC as the defined hardware behaviour;
# then the fixed latency schedule, whose CSV must match the SimX endpoints' run
# of the same schedule packet for packet. The last build has the remote LR/SC
# assert on and must abort; the final clean keeps a plain `run` from reusing it.
# $(1)=name of the shape's CSV files $(2)=its CONFIGS $(3)=seed
DLMEM_EP_CFG := -DVX_CFG_EXT_A_ENABLE
DLMEM_EP_GPC := -DVX_CFG_CPCS_PER_GPC=4 -DVX_CFG_TPCS_PER_CPC=2 -DVX_CFG_SMS_PER_TPC=2 -DVX_CFG_NUM_LSU_LANES=16
DLMEM_EP_SIMX := $(ROOT_DIR)/tests/unittest/dlmem_ep
# $(1)=CONFIGS $(2)=mode $(3)=name: the fixed schedule `mode` on both models, row for row
define dlmem_ep_twin
	$(MAKE) -C dlmem_ep run CONFIGS="$(1)" OPTS="--mode=$(2) --csv=$(2)_$(3).csv"
	$(MAKE) -C $(DLMEM_EP_SIMX) clean
	$(MAKE) -C $(DLMEM_EP_SIMX) run CONFIGS="$(1)" OPTS="--mode=$(2) --csv=$(CURDIR)/dlmem_ep/simx_$(2)_$(3).csv"
	python3 $(VORTEX_HOME)/hw/unittest/dlmem_ep/compare_latency.py \
		dlmem_ep/$(2)_$(3).csv dlmem_ep/simx_$(2)_$(3).csv
endef
# $(1)=CONFIGS $(2)=seed: both models, built by the case that calls it. st.async, red.async
# and loads of one core on one line of another are performed in issue order, and a store does
# not wait for an atomic on another line: directed, then random on two lines.
define dlmem_ep_order
	$(MAKE) -C dlmem_ep run CONFIGS="$(1)" OPTS="--mode=async-order"
	$(MAKE) -C dlmem_ep run CONFIGS="$(1)" OPTS="--mode=async-lines --seed=$(2)"
	$(MAKE) -C $(DLMEM_EP_SIMX) run CONFIGS="$(1)" OPTS="--mode=async-order"
	$(MAKE) -C $(DLMEM_EP_SIMX) run CONFIGS="$(1)" OPTS="--mode=async-lines --seed=$(2)"
endef
define dlmem_ep_case
	$(MAKE) -C dlmem_ep clean
	$(MAKE) -C dlmem_ep CONFIGS="$(DLMEM_EP_CFG) $(2)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=random --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=hotspot --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=storeflood --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=loadflood --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=backpressure --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=lrsc --seed=$(3)"
	$(call dlmem_ep_twin,$(DLMEM_EP_CFG) $(2),latency,$(1))
endef
# Lines of remote DXA copies (DXA with mbarriers), injected at each SM's line
# port: every line on its target's DMA port, then a completion of that line's
# bytes on its local-memory port, whatever the order the lines arrive in, with no
# reply; random copies under DMA and local-memory stalls, the endpoints' own
# random traffic in the same build, and the fixed schedule, whose CSV must match
# the SimX endpoints' run row for row. A line into a free CTA slot must stop the
# last build.
# $(1)=name of the shape's CSV files $(2)=its CONFIGS $(3)=seed
DLMEM_EP_ROWS_CFG := $(DLMEM_EP_CFG) -DVX_CFG_EXT_DXA_ENABLE
define dlmem_ep_rows_case
	$(MAKE) -C dlmem_ep clean
	$(MAKE) -C dlmem_ep CONFIGS="$(DLMEM_EP_ROWS_CFG) $(2)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_ROWS_CFG) $(2)" OPTS="--mode=rows-random --seed=$(3)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_ROWS_CFG) $(2)" OPTS="--mode=random --seed=$(3)"
	$(call dlmem_ep_twin,$(DLMEM_EP_ROWS_CFG) $(2),rows,$(1))
	$(call dlmem_ep_order,$(DLMEM_EP_ROWS_CFG) $(2),$(3))
endef
# st.async / red.async lanes (mbarriers): each core sends translated async
# lanes into every core, its own included; each destination ingress performs
# the store or add, then after its response a complete_tx of its bytes on the
# lane's mbarrier, and no acknowledgement goes back. Random lanes
# under local-memory stalls and response delays, then the fixed schedule, whose
# CSV must match the SimX endpoints' run row for row.
# $(1)=name of the shape's CSV files $(2)=its CONFIGS $(3)=seed
define dlmem_ep_async_case
	$(MAKE) -C dlmem_ep clean
	$(MAKE) -C dlmem_ep CONFIGS="$(DLMEM_EP_CFG) $(2)"
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_CFG) $(2)" OPTS="--mode=async-random --seed=$(3)"
	$(call dlmem_ep_twin,$(DLMEM_EP_CFG) $(2),async,$(1))
	$(call dlmem_ep_order,$(DLMEM_EP_CFG) $(2),$(3))
endef
run-dlmem-ep:
ifeq ($(XLEN),64)
	$(call dlmem_ep_case,s121x32,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32,1)
	$(call dlmem_ep_case,s142x16,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=4 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2 -DVX_CFG_NUM_LSU_LANES=16,2)
	$(call dlmem_ep_case,s211x32,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_LSU_LANES=32,3)
	$(call dlmem_ep_case,s222x32,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2 -DVX_CFG_NUM_LSU_LANES=32,4)
	$(call dlmem_ep_case,s411x16,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_LSU_LANES=16,5)
	$(call dlmem_ep_case,s421x32,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32,6)
	$(call dlmem_ep_case,s221x32z,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32 \
		-DVX_CFG_EXT_ZACAS_ENABLE,7)
	$(call dlmem_ep_case,s422x16,$(DLMEM_EP_GPC),9)
	$(MAKE) -C dlmem_ep clean
	$(MAKE) -C dlmem_ep CONFIGS="$(DLMEM_EP_CFG) -DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2" LRSC_ASSERT=1
	! dlmem_ep/dlmem_ep --mode=lrsc > dlmem_ep/lrsc_assert.log 2>&1
	grep -q "remote LR/SC is not supported" dlmem_ep/lrsc_assert.log
	$(call dlmem_ep_rows_case,s121x32,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32,11)
	$(call dlmem_ep_rows_case,s211x32,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_LSU_LANES=32,12)
	$(call dlmem_ep_rows_case,s222x32,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2 -DVX_CFG_NUM_LSU_LANES=32,13)
	$(call dlmem_ep_rows_case,s421x32,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32,14)
	$(call dlmem_ep_rows_case,s422x16,$(DLMEM_EP_GPC),15)
	$(MAKE) -C dlmem_ep run CONFIGS="$(DLMEM_EP_ROWS_CFG) $(DLMEM_EP_GPC)" OPTS="--mode=rows-overtake"
	$(MAKE) -C $(DLMEM_EP_SIMX) run CONFIGS="$(DLMEM_EP_ROWS_CFG) $(DLMEM_EP_GPC)" OPTS="--mode=rows-overtake"
	! dlmem_ep/dlmem_ep --mode=rows-retired > dlmem_ep/rows_retired.log 2>&1
	grep -q "DXA write into a retired CTA slot" dlmem_ep/rows_retired.log
	$(call dlmem_ep_async_case,s121x32,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32,21)
	$(call dlmem_ep_async_case,s211x32,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_LSU_LANES=32,22)
	$(call dlmem_ep_async_case,s222x32,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_ISSUE_WIDTH=2 \
		-DVX_CFG_NUM_LSU_BLOCKS=2 -DVX_CFG_NUM_LSU_LANES=32,23)
	$(call dlmem_ep_async_case,s421x32,-DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32,24)
	$(call dlmem_ep_async_case,s221x32f,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32 \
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
# The write-back L2 bank against a memory that bounds its reads in flight and
# takes no request while a response waits, and the AXI adapter against an
# out-of-order slave.
run-cache-mem-bp:
	$(MAKE) -C cache_mem_bp clean
	set -e; for seed in 1 2 3 4; do $(MAKE) -C cache_mem_bp run OPTS="0 $$seed"; done
	$(MAKE) -C cache_mem_bp clean
	set -e; for seed in 1 2 3 4; do $(MAKE) -C cache_mem_bp run WB=0 OPTS="0 $$seed"; done
	$(MAKE) -C mem_to_axi clean
	$(MAKE) -C mem_to_axi run

# Random loads, partial stores, atomics, fences and flushes on a cache against a
# memory that pushes back in every way; each byte is checked. Write-back shared
# levels at three latencies, and a write-through level above one that takes no
# request while its replies wait. REPL_POLICY=2 is pseudo least recently used.
CACHE_RAND_AMO := -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE
CACHE_RAND_SH  := WORD_SIZE=64 LINE_SIZE=128 MSHR_SIZE=16
define cache_rand_case
	$(MAKE) -C cache_rand clean
	$(MAKE) -C cache_rand run CONFIGS="$(CACHE_RAND_AMO)" CACHE_PARAMS="$(1)" OPTS="$(2)"
endef
run-cache-rand:
	$(call cache_rand_case,$(CACHE_RAND_SH) NUM_WAYS=8 CACHE_SIZE=32768 LATENCY=4,8 1)
	$(call cache_rand_case,$(CACHE_RAND_SH) NUM_WAYS=1 CACHE_SIZE=2048 LATENCY=5 NUM_BANKS=2,8 1)
	$(call cache_rand_case,$(CACHE_RAND_SH) NUM_WAYS=2 CACHE_SIZE=4096 LATENCY=2,8 1)
	$(call cache_rand_case,$(CACHE_RAND_SH) NUM_WAYS=8 CACHE_SIZE=32768 LATENCY=4 REPL_POLICY=2,8 1)
	$(call cache_rand_case,$(CACHE_RAND_SH) NUM_WAYS=8 CACHE_SIZE=32768 LATENCY=4 AMO_ENABLE=0 IS_LLC=0 WRITEBACK=0,8 1)

# The whole FPU of a core, every operation, both formats and all rounding modes
# against softfloat, results and flags.
run-fpu-rand:
	$(MAKE) -C fpu_rand clean
	$(MAKE) -C fpu_rand run FPU=STD LANES=1 OPTS="400000 1"
	$(MAKE) -C fpu_rand clean
	$(MAKE) -C fpu_rand run FPU=DSP LANES=1 OPTS="400000 2"

# The conversion unit as a core of this XLEN builds it, against the conversion
# instructions of the host: operations mixed back to back, masked lanes, stalls.
run-fcvt-x86:
	$(MAKE) -C fcvt_x86 clean
	$(MAKE) -C fcvt_x86 run

# The F32 and F64 multiply-add units against an exact sum and the host's own
# instructions: the 53x53 product's carries, cancellation, stalls, mixed formats.
run-fma-x86:
	$(MAKE) -C fma_x86 clean
	$(MAKE) -C fma_x86 run

run-cache:
	$(call cache_case,$(CACHE_BASE),,$(CACHE_FENCE))
	$(call cache_case,$(CACHE_BASE) -DVX_CFG_EXT_ZACAS_ENABLE,WORD_SIZE=32 NUM_REQS=2 NUM_BANKS=2,$(CACHE_STALL))
	$(call cache_case,$(CACHE_BASE),NUM_REQS=1 NUM_BANKS=1)
	$(call cache_case,$(CACHE_BASE) -DVX_CFG_EXT_ZACAS_ENABLE,WORD_SIZE=32 NUM_BANKS=2 LATENCY=3)
	$(call cache_case,$(CACHE_BASE),WRITEBACK=0 NUM_REQS=2,$(CACHE_FENCE))
	$(call cache_case,$(CACHE_BASE),WRITEBACK=0 NUM_REQS=2 LATENCY=4)
	$(call cache_case,$(CACHE_BASE) -DVX_CFG_EXT_ZACAS_ENABLE,$(CACHE_L2))
	$(call cache_case,,AMO_ENABLE=0)
	$(call cache_case,,AMO_ENABLE=0 WRITEBACK=0 NUM_REQS=2)
	$(call cache_case,,AMO_ENABLE=0 IS_LLC=0 WRITEBACK=0 NUM_REQS=2,$(CACHE_FENCE))
ifeq ($(XLEN),64)
	$(call cache_case,,$(CACHE_CTA) WRITEBACK=0,$(CACHE_FENCE))
	$(call cache_case,,$(CACHE_CTA) WRITEBACK=1,$(CACHE_FENCE))
endif

# Float atomics (RV64 only): the float unit against amo_ref at the configured
# latency, then at 1 and 5 to cover its stage split; the last-level cache bank
# (f32 FTZ) with float and inc/dec atomics in the directed rounds, the bursts and
# the randomized traffic, also two-ported with response stalls and with a
# deferred data stage; the shared-memory array with the 5-bit op, and a float
# atomic sent to it aborting the run at the site assert; the endpoints carrying the 5-bit
# op (random traffic and the latency CSV against the SimX endpoints' s221x32f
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
	$(call amo_fpu_case,-DVX_CFG_FPAMO_LATENCY=4,--seed=4)
	$(call amo_fpu_case,-DVX_CFG_FPAMO_LATENCY=5,--seed=3 --rounds=50000)
	$(call amo_fpu_case,-DVX_CFG_FPAMO_LATENCY=6,--seed=5 --rounds=50000)
	$(MAKE) -C amo_fpu clean
else
	@echo "run-amo-fpu: float atomics are RV64 only; nothing to run at XLEN $(XLEN)"
endif
run-fpamo: run-amo-fpu
ifeq ($(XLEN),64)
	$(call cache_case,$(FPAMO_CFG),WORD_SIZE=32,$(CACHE_FPAMO))
	$(call cache_case,$(FPAMO_CFG),WORD_SIZE=32 NUM_REQS=2 NUM_BANKS=2,$(CACHE_STALL))
	$(call cache_case,$(FPAMO_CFG),WORD_SIZE=32 NUM_BANKS=2 LATENCY=3)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_EXT_FPAMO_ENABLE,--seed=6)
	$(call sm_sram_neg,fpsite,atomic not supported at this site)
	$(MAKE) -C sm_sram clean
	$(call dlmem_ep_case,s221x32f,-DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_LSU_LANES=32 \
		-DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_FPAMO_ENABLE,8)
	$(MAKE) -C dlmem_ep clean
	$(call dlmem_xlate_case,-DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1 -DVX_CFG_NUM_WARPS=4 \
		-DVX_CFG_LMEM_LOG_SIZE=14 $(FPAMO_CFG),1,0,--seed=9,--mode=mbar)
	$(MAKE) -C dlmem_xlate clean
	$(MAKE) -C core lint CONFIGS="$(FPAMO_CFG)"
	$(MAKE) -C mem_unit lint CONFIGS="$(FPAMO_CFG)"
else
	@echo "run-fpamo: float atomics are RV64 only; nothing to run at XLEN $(XLEN)"
endif

# TCU FEDP datapath — executed per format so a tcu/tfr change is gated by CI.
# Each format must enable its own RTL datapath (FP16-only is the default). Covers
# the native TFR and the DPI reference. Float formats compare against the windowed
# FEDP reference (USE_FEDP) with the datapath window --W=25 and the per-format
# NUM_REGS. Integer formats use the
# exact reference (no window). Switches mirror ci/regression.sh's tensor() suite.
TCU_BASE := -DSIMULATION -DSV_DPI -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE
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
# H100 WGMMA: f16 destination (f16 C in, one RNE
# rounding per call) and the f32 destination of every WGMMA source type, all
# compared bit-exactly with sw/common/tcu_fedp_ref.h at the WGMMA FEDP width
# (4 words: k8 for 16-bit, k16 for 8-bit inputs). It needs RV64, 32 threads,
# ISSUE_WIDTH 4 and DXA in CONFIGS.
TCU_H100 := -DVX_CFG_TCU_FP8_ENABLE \
             -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_DXA_ENABLE \
             -DVX_CFG_NUM_THREADS=32 -DVX_CFG_ISSUE_WIDTH=4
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
	# DPI reference — float (the bit-accurate model of the TFR datapath, so the
	# windowed reference applies as for TFR)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_DPI -DUSE_FEDP -DVX_CFG_TCU_TF32_ENABLE,--fmt=1 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_DPI -DUSE_FEDP,--fmt=2 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_DPI -DUSE_FEDP,--fmt=3 --W=25)
	$(call tcu_case,4,-DVX_CFG_TCU_TYPE_DPI -DUSE_FEDP -DVX_CFG_TCU_FP8_ENABLE,--fmt=4 --W=25)
	$(call tcu_case,2,-DVX_CFG_TCU_TYPE_DPI -DUSE_FEDP -DVX_CFG_TCU_FP8_ENABLE,--fmt=5 --W=25)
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

# One issue slice between the hazard check and the units, with one operand
# collector per slice, with two and with four, then with instructions of two
# packets. A failure does not end the loop.
ISSUE_CREDIT_CONFIGS := -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_SIMD_WIDTH=4 -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE
ISSUE_CREDIT_CONFIGS += -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_TCU_ENABLE
run-issue-credit:
	rc=0; for s in "8 4" "32 4" "64 4" "8 8" "32 8"; do \
	  c="$(ISSUE_CREDIT_CONFIGS) -DVX_CFG_NUM_WARPS=$${s% *} -DVX_CFG_NUM_THREADS=$${s#* }"; \
	  $(MAKE) -C issue_credit clean && \
	  $(MAKE) -C issue_credit CONFIGS="$$c" && \
	  $(MAKE) -C issue_credit run CONFIGS="$$c" || rc=1; \
	done; exit $$rc

# The issue stage up to the units' inputs, the RTL's and SimX's under the same
# instructions, cycle by cycle: 8 warps have one collector per slice, the last shape an FPU and an SFU of
# half the width (two packets): there SimX's cycles are printed, not checked (known gap), and
# the RTL's rate is the one with VX_nz_iterator's empty cycle per instruction.
# 32 threads cost the RTL compile time only.
ISSUE_MODEL_HALF := -DVX_CFG_NUM_FPU_LANES=16 -DVX_CFG_NUM_SFU_LANES=16
run-issue-model:
	rc=0; for s in "8 4" "32 4" "64 4" "32 32 $(ISSUE_MODEL_HALF)"; do \
	  set -- $$s; w=$$1; t=$$2; shift 2; \
	  $(MAKE) -C issue_model clean && \
	  $(MAKE) -C issue_model compare SHAPE="-DVX_CFG_NUM_WARPS=$$w -DVX_CFG_NUM_THREADS=32 $$*" \
	    RTL_SHAPE="-DVX_CFG_NUM_WARPS=$$w -DVX_CFG_NUM_THREADS=$$t $$*" || rc=1; \
	done; exit $$rc

# The operand stage with the tensor unit's own accesses to the accumulators, with
# one collector per slice, with two and with four (RV64 only).
run-operands:
ifeq ($(XLEN),64)
	rc=0; for w in 8 32 64; do \
	  c="$(ISSUE_CREDIT_CONFIGS) -DVX_CFG_NUM_THREADS=4 -DVX_CFG_NUM_WARPS=$$w"; \
	  $(MAKE) -C operands clean && \
	  $(MAKE) -C operands CONFIGS="$$c" && \
	  $(MAKE) -C operands run CONFIGS="$$c" || rc=1; \
	done; exit $$rc
else
	@echo "run-operands: the bench's registers have 64 bits; nothing to run at XLEN $(XLEN)"
endif

# One whole issue slice with WGMMAs against a machine that executes each warp in
# order, with one collector per slice and with four (RV64 only; a WGMMA needs 32
# lanes).
run-acc-order:
ifeq ($(XLEN),64)
	rc=0; for w in 8 64; do \
	  c="$(filter-out -DVX_CFG_SIMD_WIDTH=%,$(ISSUE_CREDIT_CONFIGS)) -DVX_CFG_SIMD_WIDTH=32 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=$$w"; \
	  $(MAKE) -C acc_order clean && \
	  $(MAKE) -C acc_order CONFIGS="$$c" && \
	  $(MAKE) -C acc_order run CONFIGS="$$c" || rc=1; \
	done; exit $$rc
else
	@echo "run-acc-order: WGMMA is RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The tensor unit's operand fetch (RV64 only), alone and against the SimX engine
# cycle by cycle, then the SimX engine alone on the same scenarios.
run-tcu-fetch:
ifeq ($(XLEN),64)
	$(MAKE) -C tcu_fetch clean
	$(MAKE) -C tcu_fetch
	$(MAKE) -C tcu_fetch run
	$(MAKE) -C tcu_fetch clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/tcu_fetch run
else
	@echo "run-tcu-fetch: WGMMA is RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The wait groups of a tensor block, two and sixteen warps (RV64 only, as WGMMA).
run-tcu-groups:
ifeq ($(XLEN),64)
	rc=0; for w in 8 64; do \
	  c="$(ISSUE_CREDIT_CONFIGS) -DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=$$w"; \
	  $(MAKE) -C tcu_groups clean && \
	  $(MAKE) -C tcu_groups CONFIGS="$$c" && \
	  $(MAKE) -C tcu_groups run CONFIGS="$$c" || rc=1; \
	done; exit $$rc
else
	@echo "run-tcu-groups: WGMMA is RV64 only; nothing to run at XLEN $(XLEN)"
endif

# The WGMMA sequencer with the row port taken away in many patterns, for both
# latencies of the dot product, with two and sixteen warpgroups (RV64 only).
run-tcu-wgmma:
ifeq ($(XLEN),64)
	rc=0; for s in "8 4" "8 5" "64 4"; do \
	  c="$(ISSUE_CREDIT_CONFIGS) -DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=$${s% *} -DVX_CFG_TCU_LATENCY=$${s#* }"; \
	  $(MAKE) -C tcu_wgmma clean && \
	  $(MAKE) -C tcu_wgmma CONFIGS="$$c" && \
	  $(MAKE) -C tcu_wgmma run CONFIGS="$$c" || rc=1; \
	done; exit $$rc
else
	@echo "run-tcu-wgmma: WGMMA is RV64 only; nothing to run at XLEN $(XLEN)"
endif

clean:
	$(MAKE) -C generic_queue clean
	$(MAKE) -C tcu_wgmma clean
	$(MAKE) -C mem_scheduler clean
	$(MAKE) -C cache clean
	$(MAKE) -C hash clean
	$(MAKE) -C cache_mem_bp clean
	$(MAKE) -C cache_rand clean
	$(MAKE) -C mem_to_axi clean
	$(MAKE) -C core clean
	$(MAKE) -C issue clean
	$(MAKE) -C issue_credit clean
	$(MAKE) -C operands clean
	$(MAKE) -C acc_order clean
	$(MAKE) -C lmem_switch clean
	$(MAKE) -C mem_unit clean
	$(MAKE) -C lane_dispatch clean
	$(MAKE) -C mbar_waiters clean
	$(MAKE) -C bg_unit clean
	$(MAKE) -C tcu_fedp clean
	$(MAKE) -C cta_dispatcher clean
	$(MAKE) -C kmu clean
	$(MAKE) -C dxa_core clean
	$(MAKE) -C tcu_unit clean
	$(MAKE) -C tcu_groups clean
	$(MAKE) -C cp_arbiter clean
	$(MAKE) -C cp_engine clean
	$(MAKE) -C cp_launch clean
	$(MAKE) -C cp_dcr_proxy clean
	$(MAKE) -C cp_unpack clean
	$(MAKE) -C cp_axil_regfile clean
	$(MAKE) -C cp_axi_path clean
	$(MAKE) -C cp_dma clean
	$(MAKE) -C stream_arb clean
	$(MAKE) -C serial_muldiv clean
	$(MAKE) -C stream_arb_fair clean
	$(MAKE) -C stream_arb_model clean
	$(MAKE) -C serial_div_shapes clean
	$(MAKE) -C fpu_rand clean
	$(MAKE) -C fcvt_x86 clean
	$(MAKE) -C fma_x86 clean
	$(MAKE) -C cp_core clean
	$(foreach u,$(NOC_UNITS),$(MAKE) -C $(u) clean &&) true
	$(MAKE) -C fma_unit clean
	$(MAKE) -C fdiv_unit clean
	$(MAKE) -C fsqrt_unit clean
	$(MAKE) -C fcvt_unit clean
	$(MAKE) -C fdivsqrt_unit clean
	$(foreach u,$(L2_UNITS),$(MAKE) -C $(u) clean &&) true
	$(foreach u,$(DLMEM_UNITS),$(MAKE) -C $(u) clean &&) true
	$(foreach u,$(H100_SM_UNITS),$(MAKE) -C $(u) clean &&) true
	$(foreach u,$(TCU_UNITS),$(MAKE) -C $(u) clean &&) true

# The SM path (RV64). Each RTL bench runs with its
# SimX twin on the same cases, and their per-request timing CSVs must match.
H100_SM_COMMON := -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE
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
# $(1)=kind $(2)=the assert's text: one bad access must abort the sm_sram build in place.
define sm_sram_neg
	! sm_sram/sm_sram --neg=$(1) > sm_sram/neg_$(1).log 2>&1
	grep -q "$(2)" sm_sram/neg_$(1).log
endef
# The SM array's shared class: wavefronts over 4-B banks, atomic passes,
# per-request latency against smem_bank_ref.h, TCU row reads ahead of the LSU
# on the read port (SramPortRef), one wavefront a cycle over the LSU blocks
# (issue width 4), counted DLMEM lanes, data held by the array itself;
# every mbarrier op's response time, word and bank event against
# smem_bank_ref.h / mbar_ref.h, the op queue's issue intervals and depth, and
# one warp's phase checks over all lanes (one pass per word and token phase).
# Each erroneous mbarrier op must stop the last build with its error code
# (mbar_ref.h ERR_*).
run-lmem-banks:
ifeq ($(XLEN),64)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_ISSUE_WIDTH=4,--seed=2)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_COMMON) -DVX_CFG_NUM_THREADS=16,--seed=4)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE),--seed=1 --random=6000)
	$(call sm_sram_neg,underflow,mbarrier pending underflow)
	$(call sm_sram_neg,txrange,mbarrier tx out of range)
	$(call sm_sram_neg,nocomplete,mbarrier.arrive.noComplete would complete the phase)
	$(call sm_sram_neg,dropzero,mbarrier.arrive_drop would leave no expected arrivals)
	$(call sm_sram_neg,align,mbarrier op is not a naturally aligned doubleword)
	$(MAKE) -C sm_sram clean
else
	@echo "run-lmem-banks: the SM path is RV64 only (skipped at XLEN $(XLEN))"
endif

# Every client of the SM array's ports at once (TCU, DXA and DSMEM row reads,
# DXA row writes, merged DSMEM slots, cp.async warp writes, DXA and DSMEM
# one-lane atomics, LSU loads, stores and atomics): per cycle the read, write
# and AMO grants of SramPortRef, one RD_AMO grant over the bank pairs
# (mbarrier ops included), a split change taking effect at once; again with
# non-default priority levels; directed global cases on a full L1 (same
# old-table index drawn twice, the victim looked up as it is drawn, a
# store-allocate beside another block's hit on its victim). Steady streams of
# row reads and writes against their design rates, the wait of every client
# beside a tensor stream; the other sub-bank function; 128- and 64-KB arrays.
# A memory that reads and writes in one cycle stops the run (VX_ram).
run-sm-sram:
ifeq ($(XLEN),64)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE),--unified --seed=11 --random=8000)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_SM_SRAM_RD_PRI_TCU=3 -DVX_CFG_SM_SRAM_WR_PRI_CPASYNC=0,--unified --seed=12 --random=4000)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE),--directed --seed=14)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_ISSUE_WIDTH=4,--directed --seed=15)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_HASH_SM_SRAM_SUB=0,--unified --seed=13 --random=4000)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_SM_SRAM_BYTES=131072,--unified --seed=16 --random=2000)
	$(call h100_twin_case,sm_sram,smem_bank,$(H100_SM_BASE) -DVX_CFG_SM_SRAM_BYTES=65536,--unified --seed=17 --random=2000)
	$(MAKE) -C sm_sram clean
else
	@echo "run-sm-sram: the SM path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The SM's L1 on the unified array (VX_sm_l1 beside VX_sm_sram): sector fills,
# word-valid store allocate, in-set and age-list victims, atomic clears,
# non-cacheable borrowed slots, whole-L1 invalidation and line requests with
# sector masks against l1_slot_ref.h; overlapped hazards against a flat memory
# in program order; every set function.
run-l1h100:
ifeq ($(XLEN),64)
	$(call h100_twin_case,l1h100,l1_sector,$(H100_SM_BASE),--seed=1)
	$(call h100_twin_case,l1h100,l1_sector,$(H100_SM_BASE) -DVX_CFG_HASH_L1_SET=0,--seed=2)
	$(call h100_twin_case,l1h100,l1_sector,$(H100_SM_BASE) -DVX_CFG_HASH_L1_SET=2,--seed=3)
	$(MAKE) -C l1h100 clean
else
	@echo "run-l1h100: the SM path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The SM port (VX_sm_port with its ingress gate): every leave cycle against
# sm_port_ref.h's SmEgressRef, each stream's rate against its flit formula, the
# ingress link, back-pressure from the L2; then a 64-B egress.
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
	$(call sm_port_case,$(H100_SM_BASE) -DVX_CFG_SM_EGRESS_BYTES=64)
	$(MAKE) -C sm_port clean
else
	@echo "run-sm-port: the SM path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The L1's slot pool alone (VX_sm_l1_slots), cycle for cycle against l1_slot_ref.h:
# a line per cycle into a full L1, then random misses, borrowed slots, invalidates.
run-l1-slots:
	$(MAKE) -C l1_slots clean
	$(MAKE) -C l1_slots run
	$(MAKE) -C l1_slots clean

# The L1's tag store alone (VX_sm_l1_tags) against l1_slot_ref.h: a slot changes its
# line in one bank while the old tag's clear still waits in another.
run-l1-tags:
	$(MAKE) -C l1_tags clean
	$(MAKE) -C l1_tags run
	$(MAKE) -C l1_tags clean

# An SM's port to the L2 that speaks packets (VX_sm_l2_port) and its SimX twin, both
# cycle for cycle against sm_l2_port_ref.h: bytes and rates counted by hand, a full
# table, stopped takers, random traffic; then with a table that is always full.
# sm_l2_port_chk sees both from outside, without that file: two memories, one before
# the port and one behind it, and rates and flit counts counted by hand.
SM_L2_PORT_BASE := -DVX_CFG_L2_ENABLE -DVX_CFG_NUM_CORES=4 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_FPAMO_ENABLE
define sm_l2_port_case
	$(MAKE) -C sm_l2_port clean
	$(MAKE) -C sm_l2_port run CONFIGS="$(SM_L2_PORT_BASE) $(1)"
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/sm_l2_port clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/sm_l2_port run CONFIGS="$(SM_L2_PORT_BASE) $(1)"
	$(MAKE) -C sm_l2_port_chk clean
	$(MAKE) -C sm_l2_port_chk run CONFIGS="$(SM_L2_PORT_BASE) $(1)"
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/sm_l2_port_chk clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/sm_l2_port_chk run CONFIGS="$(SM_L2_PORT_BASE) $(1)"
endef
run-sm-l2-port:
	$(call sm_l2_port_case,)
	$(call sm_l2_port_case,-DVX_CFG_SM_L2_ENTRIES=16)
	$(MAKE) -C sm_l2_port clean
	$(MAKE) -C sm_l2_port_chk clean

# One slice of the shared L2 (VX_l2_slice) and its SimX class on the same inputs:
# every output of every cycle and every counter must be equal, and both must
# agree with a memory that knows nothing of caches. All cases on the default
# shape, then 1 and 4 partitions with the narrow and the wide memory port, the
# shortest and the longest memories, memories that rest a cycle after an access
# (which take 8 lanes for the full rate), and every queue at its smallest.
# $(1)=machine shape $(2)=settings of the slice $(3)=arguments of the bench $(4)=other settings
L2_SHAPE = -DVX_CFG_NUM_PARTITIONS=$(1) -DVX_CFG_GPCS_PER_PARTITION=2 -DVX_CFG_MPS_PER_L2_BLOCK=2
define l2_slice_case
	$(MAKE) -C l2_slice clean
	$(MAKE) -C l2_slice run SHAPE="$(1)" CONFIGS="$(patsubst %,-DVX_CFG_L2_SLICE_%,$(2)) $(4)" OPTS="percent=20 window=5000 $(3)"
endef
run-l2-slice:
ifeq ($(XLEN),64)
	$(call l2_slice_case,$(call L2_SHAPE,2),,)
	$(call l2_slice_case,$(call L2_SHAPE,1),MEM_BYTES=32,part=0 index=3 link waiting blanks halves victim io random outside)
	$(call l2_slice_case,$(call L2_SHAPE,4),MEM_BYTES=128 FETCH_BYTES=128,part=3 index=5 link waiting blanks halves victim io random outside)
	$(call l2_slice_case,$(call L2_SHAPE,2),TAG_LATENCY=1 DATA_LATENCY=1 OPER_LATENCY=1 FETCH_BYTES=32,link waiting blanks halves random outside rates blank_rates reads_beside_stores)
	$(call l2_slice_case,$(call L2_SHAPE,2),TAG_LATENCY=3 DATA_LATENCY=3,link waiting blanks random outside rates blank_rates reads_beside_stores)
	$(call l2_slice_case,$(call L2_SHAPE,2),TAG_INTERVAL=2 DATA_INTERVAL=2 LANES=8 GROUPS=4 SETS=64 ENTRIES=32,link waiting blanks random outside rates blank_rates reads_beside_stores)
	$(call l2_slice_case,$(call L2_SHAPE,4),ENTRIES=2 RECORDS=4 LINES=2 FETCHES=1 LANE_QUEUE=1 BANK_QUEUE=2 SLOTS=8 RATED=0 IOS=1 BLANKS=1 BEATS=1 WRITES=1,part=2 index=7 link waiting blanks random outside)
	$(call l2_slice_case,$(call L2_SHAPE,2),,part=1 index=2 blanks victim io random outside,-DVX_CFG_HASH_L2_SET=0 -DVX_CFG_HASH_HOME=1 -DVX_CFG_HASH_SLICE=1)
	$(call l2_slice_case,$(call L2_SHAPE,4),,part=1 index=6 blanks victim io random outside rates,-DVX_CFG_HASH_L2_SET=2 -DVX_CFG_HASH_HOME=2 -DVX_CFG_HASH_SLICE=2)
	$(MAKE) -C l2_slice clean
else
	@echo "run-l2-slice: the H100 path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The links between partitions (VX_part_port, VX_part_wires) with real slices at
# both ends, 4 per partition, and SimX's beside them on the same inputs: every
# operation from all partitions on the same lines, rates and latency. 2 and 4
# partitions; wires of 0 to 7 flops, of a half and a quarter of the width, and
# clocks of a half and twice the slice's; replies in blocks; the least buffers,
# which hold one packet and are slow by design, without the rates.
# $(1)=partitions $(2)=settings of the links $(3)=arguments of the bench $(4)=other settings
define part_link_case
	$(MAKE) -C part_link clean
	$(MAKE) -C part_link run PARTS=$(1) LINKS="$(patsubst %,-DVX_CFG_PARTLINK_%,$(2))" OPTS="percent=10 $(3)" CONFIGS="$(4)"
endef
run-part-link:
ifeq ($(XLEN),64)
	$(call part_link_case,2,,)
	$(call part_link_case,4,,)
	$(call part_link_case,4,REQ_STAGES=0 RSP_STAGES=0,)
	$(call part_link_case,2,REQ_STAGES=7 RSP_STAGES=7 RSP_BYTES=64,)
	$(call part_link_case,4,REQ_STAGES=1 REQ_SER=2 RSP_SER=2,)
	$(call part_link_case,2,REQ_SER=4 RSP_BYTES=32,)
	$(call part_link_case,2,REQ_CLK_DIV=2 RSP_CLK_DIV=2 REQ_STAGES=1,)
	$(call part_link_case,2,REQ_SER=2 REQ_CLK_MUL=2 REQ_STAGES=6 RSP_SER=2 RSP_CLK_MUL=2 RSP_STAGES=6,)
	$(call part_link_case,4,REQ_CREDITS=8 RSP_CREDITS=1,latency message random)
	$(call part_link_case,4,,,-DVX_CFG_HASH_HOME=1 -DVX_CFG_HASH_SLICE=1)
	$(call part_link_case,2,,,-DVX_CFG_HASH_HOME=2 -DVX_CFG_HASH_SLICE=2 -DVX_CFG_HASH_L2_SET=2)
	$(MAKE) -C part_link clean
else
	@echo "run-part-link: the H100 path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The L2 controllers of all partitions with their links (VX_ltc, VX_part_fabric)
# beside SimX's LtcLane on the same inputs, DRAM on the memory bus and a
# stand-in for the hub: two memory controllers per memory partition, then two
# blocks of two memory partitions, four partitions, one without links, and hashed homes and slices.
# $(1)=partitions $(2)=settings of the links $(3)=levels $(4)=arguments of the bench $(5)=hashes
define ltc_case
	$(MAKE) -C ltc clean
	$(MAKE) -C ltc run PARTS=$(1) LINKS="$(patsubst %,-DVX_CFG_PARTLINK_%,$(2))" $(if $(3),SHAPE="$(patsubst %,-DVX_CFG_%,$(3))") OPTS="percent=10 $(4)" CONFIGS="$(patsubst %,-DVX_CFG_HASH_%,$(5))"
endef
run-ltc:
ifeq ($(XLEN),64)
	$(call ltc_case,2,,,)
	$(call ltc_case,2,REQ_STAGES=1 REQ_SER=2 RSP_SER=2,L2_BLOCKS_PER_PARTITION=2 MPS_PER_L2_BLOCK=2 LTCS_PER_MP=1 SLICES_PER_LTC=1,latency random)
	$(call ltc_case,4,REQ_STAGES=0 RSP_STAGES=0,,latency message random)
	$(call ltc_case,1,,,random)
	$(call ltc_case,4,,,random,HOME=1 SLICE=1)
	$(call ltc_case,2,,,random,HOME=2 SLICE=2 L2_SET=2)
	$(MAKE) -C ltc clean
else
	@echo "run-ltc: the H100 path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The network's link (VX_link): random stalls at 0, 1, 3 and 7 stages, 1:1, 2:1
# and 4:1, link clocks of 1/4 to 2 per core cycle and short credits, cycle for
# cycle against link_ref.h, with the receiver's output from a mux and from a
# register; then the SimX link against the same model.
run-noc-link:
	$(MAKE) -C noc_link clean
	$(MAKE) -C noc_link run
	$(MAKE) -C noc_link clean
	$(MAKE) -C noc_link run CONFIGS="-DLINK_OUT_REG=1"
	$(MAKE) -C noc_link clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/noc_link run

# The packet format and the four policy modules against packet_ref.h, on the
# built-in shape and with 1, 2 and 4 partitions of 64 SMs, plain and hashed homes.
NOC_SHAPE := -DVX_CFG_GPCS_PER_PARTITION=4 -DVX_CFG_CPCS_PER_GPC=2 \
	-DVX_CFG_TPCS_PER_CPC=4 -DVX_CFG_SMS_PER_TPC=2 -DVX_CFG_SLICES_PER_LTC=4
define noc_packet_case
	$(MAKE) -C noc_packet clean
	$(MAKE) -C noc_packet run CONFIGS="$(1)"
endef
run-noc-packet:
	$(call noc_packet_case,)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_LTCS_PER_MP=4 -DVX_CFG_NUM_PARTITIONS=1 -DVX_CFG_MPS_PER_L2_BLOCK=4)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_LTCS_PER_MP=4 -DVX_CFG_NUM_PARTITIONS=2 -DVX_CFG_MPS_PER_L2_BLOCK=4)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_LTCS_PER_MP=4 -DVX_CFG_NUM_PARTITIONS=4 -DVX_CFG_MPS_PER_L2_BLOCK=2)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_LTCS_PER_MP=4 -DVX_CFG_NUM_PARTITIONS=4 -DVX_CFG_MPS_PER_L2_BLOCK=4 -DVX_CFG_DRAM_MODEL_HBM2 -DVX_CFG_DRAM_CHANNELS=64)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_NUM_PARTITIONS=1 -DVX_CFG_MPS_PER_L2_BLOCK=8 -DVX_CFG_HASH_HOME=1 -DVX_CFG_HASH_SLICE=1)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_NUM_PARTITIONS=2 -DVX_CFG_MPS_PER_L2_BLOCK=8 -DVX_CFG_HASH_HOME=1 -DVX_CFG_HASH_SLICE=1)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_NUM_PARTITIONS=4 -DVX_CFG_MPS_PER_L2_BLOCK=4 -DVX_CFG_HASH_HOME=1 -DVX_CFG_HASH_SLICE=1)
	$(call noc_packet_case,$(NOC_SHAPE) -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_NUM_PARTITIONS=4 -DVX_CFG_MPS_PER_L2_BLOCK=8 -DVX_CFG_HASH_HOME=1 -DVX_CFG_HASH_SLICE=1 -DVX_CFG_DRAM_MODEL_HBM2 -DVX_CFG_DRAM_CHANNELS=64)
	$(MAKE) -C noc_packet clean

# The two adapters back to back (VX_noc_mem_path) between today's memory buses:
# what enters leaves unchanged, at the link's rate. Then the fence over several
# ports in SimX, on full-rate links and on slow ones.
define noc_adapter_simx
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/noc_adapter clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/noc_adapter run CONFIGS="$(1)"
endef
run-noc-adapter:
	$(MAKE) -C noc_adapter run
	$(call noc_adapter_simx,)
	$(call noc_adapter_simx,-DVX_CFG_NOC_LINK_SER=2 -DVX_CFG_NOC_LINK_STAGES=3)

# A partition's switches (VX_cpc_noc, VX_mp_noc) with the lanes between them, and their
# SimX twin, both cycle for cycle against xbar_ref.h: rates and random stalls at 16
# and 64 SMs; then the stalls, a lone packet and the rates under other wires, with
# macros in the first row, the whole payload width and one MP of four slices. Then
# long reply queues in macros, requests that leave only with a place there, and replies
# to several SMs of a GPC, the last with SM indices that count CPCs before TPCs.
XBAR_64 := -DXB_GPCS=4 -DXB_CPCS=16 -DXB_MPS=8 -DXB_LANES=1
XBAR_RPL := -DXB_RPL_DEPTH=128 -DXB_RPL_SRAM=1
define noc_xbar_case
	$(MAKE) -C noc_xbar clean
	$(MAKE) -C noc_xbar run CONFIGS="$(1)" OPTS="$(2)"
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/noc_xbar clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/noc_xbar run CONFIGS="$(1)" OPTS="$(2)"
endef
# The same RTL as a black box, without the golden: a scoreboard, credits, waiting
# bounds and rates of its own, resets and stopped slices in mid traffic.
define noc_xbar_chk_case
	$(MAKE) -C noc_xbar_chk clean
	$(MAKE) -C noc_xbar_chk run $(1)
endef
run-noc-xbar:
	$(call noc_xbar_case,,)
	$(call noc_xbar_case,$(XBAR_64),)
	$(call noc_xbar_case,-DXB_STAGES_1=0,--only=stalls+lone)
	$(call noc_xbar_case,-DXB_STAGES_0=1 -DXB_STAGES_1=1 -DXB_STAGES_2=1,)
	$(call noc_xbar_case,-DXB_STAGES_1=7 -DXB_MP_DEPTH=128 -DXB_EGR_DEPTH=32,)
	$(call noc_xbar_case,-DXB_CLK_DIV=2 -DXB_ENDS_TOO=0,--only=stalls+lone+random+hot)
	$(call noc_xbar_case,-DXB_SER=4 -DXB_CLK_MUL=2 -DXB_STAGES_1=2,--only=stalls+lone+random+hot)
	$(call noc_xbar_case,-DXB_CPC_SRAM=1,)
	$(call noc_xbar_case,-DXB_REQ_W=389 -DXB_RSP_W=1130 -DXB_DST_HIGH=1,--only=stalls)
	$(call noc_xbar_case,-DXB_CPCS=1 -DXB_MPS=1 -DXB_MP_SLICES=4,)
	$(call noc_xbar_case,-DXB_SLICE_QUEUES=0,)
	$(call noc_xbar_case,$(XBAR_64) -DXB_SLICE_QUEUES=0,--only=lone)
	$(call noc_xbar_case,$(XBAR_RPL),--only=stalls+lone)
	$(call noc_xbar_case,-DXB_PLACES=1 -DXB_ROUND_TRIP=60 $(XBAR_RPL),)
	$(call noc_xbar_case,-DXB_PLACES=1 -DXB_ROUND_TRIP=60 $(XBAR_RPL) $(XBAR_64),)
	$(call noc_xbar_case,-DXB_PLACES=1 -DXB_ROUND_TRIP=60,--only=places+stalls+lone)
	$(call noc_xbar_case,-DXB_MULTICAST=1 -DXB_PLACES=1 -DXB_ROUND_TRIP=60 $(XBAR_RPL),)
	$(call noc_xbar_case,-DXB_MULTICAST=1 -DXB_PLACES=1 -DXB_ROUND_TRIP=60 $(XBAR_RPL) $(XBAR_64),--only=copies+places+stalls)
	$(call noc_xbar_case,-DXB_MULTICAST=1 -DXB_PLACES=1 -DXB_ROUND_TRIP=60 -DXB_TPCS=2 -DXB_REQ_W=389 -DXB_RSP_W=1130 -DXB_DST_HIGH=1,--only=copies+places+stalls)
	$(MAKE) -C noc_xbar clean
	$(call noc_xbar_chk_case,)
	$(call noc_xbar_chk_case,ST=0)
	$(call noc_xbar_chk_case,SQ=0)
	$(call noc_xbar_chk_case,CPCS=2 TPCS=4 LANES=1 OPTS="--only=stress+lone+rounds+periodic")
	$(call noc_xbar_chk_case,GPCS=4 MPS=8 LANES=1 OPTS="--only=stress+reset+table+apart+lone+rounds+share --trials=20")
	$(MAKE) -C noc_xbar_chk clean

# The network between the SMs of a GPC, RTL and SimX against sm2sm_ref.h: both
# topologies, half the uplinks, the other path hash, longer links, and the
# smallest GPCs.
define sm2sm_case
	$(MAKE) -C sm2sm clean
	$(MAKE) -C sm2sm run CONFIGS="$(1)"
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/sm2sm clean
	$(MAKE) -C $(ROOT_DIR)/tests/unittest/sm2sm run CONFIGS="$(1)"
endef
SM2SM_GPC := -DVX_CFG_CPCS_PER_GPC=4 -DVX_CFG_TPCS_PER_CPC=2 -DVX_CFG_SMS_PER_TPC=2
SM2SM_1X1 := -DVX_CFG_TPCS_PER_CPC=1 -DVX_CFG_SMS_PER_TPC=1
run-sm2sm:
	$(call sm2sm_case,$(SM2SM_GPC))
	$(call sm2sm_case,$(SM2SM_GPC) -DVX_CFG_SM2SM_LINKS_PER_CPC=4)
	$(call sm2sm_case,$(SM2SM_GPC) -DVX_CFG_SM2SM_TOPOLOGY=FLAT)
	$(call sm2sm_case,$(SM2SM_GPC) -DVX_CFG_HASH_SM2SM_PATH=0)
	$(call sm2sm_case,$(SM2SM_GPC) -DVX_CFG_SM2SM_STAGES_CPC=3 -DVX_CFG_SM2SM_DEPTH=32)
	$(call sm2sm_case,$(SM2SM_1X1) -DVX_CFG_CPCS_PER_GPC=1)
	$(call sm2sm_case,$(SM2SM_1X1) -DVX_CFG_CPCS_PER_GPC=2)
	$(MAKE) -C sm2sm clean

# Counted acknowledgements of stores into other SMs, both ends against
# dsm_release_ref.h: a whole GPC, few SMs with other limits, one SM.
define dlmem_release_case
	$(MAKE) -C dlmem_release clean
	$(MAKE) -C dlmem_release run CONFIGS="$(1)"
endef
run-dlmem-release:
	$(call dlmem_release_case,$(SM2SM_GPC))
	$(call dlmem_release_case,$(SM2SM_1X1) -DVX_CFG_CPCS_PER_GPC=2 -DVX_CFG_DSM_ACK_THRESHOLD=1 -DVX_CFG_DSM_ACK_FLUSH=16)
	$(call dlmem_release_case,$(SM2SM_1X1) -DVX_CFG_CPCS_PER_GPC=1)
	$(MAKE) -C dlmem_release clean

# One switch alone, with sizes the crossbars do not use: buffers behind it that are
# shorter than a packet, as between SMs, or of one flit; macros; two blocks. Then
# flits with several outputs, in the shapes of an MP's and a CPC's reply switch, of
# several outputs per group in two blocks, and with packets of several flits.
define noc_switch_case
	$(MAKE) -C noc_switch clean
	$(MAKE) -C noc_switch run CONFIGS="$(1)"
endef
run-noc-switch:
	$(call noc_switch_case,)
	$(call noc_switch_case,-DSW_BLOCKS=2 -DSW_CREDITS=8)
	$(call noc_switch_case,-DSW_INPUTS=16 -DSW_OUTPUTS=8 -DSW_DEPTH=64 -DSW_SRAM=1 -DSW_CREDITS=8)
	$(call noc_switch_case,-DSW_INPUTS=8 -DSW_OUTPUTS=8 -DSW_CREDITS=1)
	$(call noc_switch_case,-DSW_INPUTS=8 -DSW_OUTPUTS=16 -DSW_MAX_LEN=1 -DSW_CREDITS=16)
	$(call noc_switch_case,-DSW_INPUTS=8 -DSW_OUTPUTS=16 -DSW_MAX_LEN=1 -DSW_CREDITS=16 -DSW_COPIES=4 -DSW_DEPTH=128 -DSW_SRAM=1)
	$(call noc_switch_case,-DSW_INPUTS=8 -DSW_OUTPUTS=4 -DSW_MAX_LEN=1 -DSW_COPIES=4 -DSW_BLOCKS=2)
	$(call noc_switch_case,-DSW_INPUTS=8 -DSW_OUTPUTS=16 -DSW_MAX_LEN=1 -DSW_CREDITS=8 -DSW_COPIES=2 -DSW_BLOCKS=2)
	$(call noc_switch_case,-DSW_COPIES=4)
	$(MAKE) -C noc_switch clean

# The fences of one SM over several slices, every cycle against fence_ref.h: 4
# slices, one, and 16 in two partitions.
run-noc-fence:
	$(MAKE) -C noc_fence clean
	$(MAKE) -C noc_fence run
	$(MAKE) -C noc_fence clean
	$(MAKE) -C noc_fence run CONFIGS="-DVX_CFG_L2_ENABLE"
	$(MAKE) -C noc_fence clean
	$(MAKE) -C noc_fence run CONFIGS="-DVX_CFG_L2_ENABLE -DVX_CFG_NUM_PARTITIONS=2 -DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_MPS_PER_L2_BLOCK=2 -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_SLICES_PER_LTC=2 -DVX_CFG_NOC_FENCES=2"
	$(MAKE) -C noc_fence clean

run-noc-mem-bus:
	$(MAKE) -C noc_mem_bus clean
	$(MAKE) -C noc_mem_bus run
	$(MAKE) -C noc_mem_bus clean
	$(MAKE) -C noc_mem_bus run MEM_BYTES=32
	$(MAKE) -C noc_mem_bus clean
	$(MAKE) -C noc_mem_bus run MEM_BYTES=128
	$(MAKE) -C noc_mem_bus clean

# The hub: random reads and writes of every slice with stalls on all sides, each
# request answered once at its own slice; the serialised links, links of whole
# packets with the least room for answers, and 32 slices at 7 stages.
run-hub:
ifeq ($(XLEN),64)
	$(MAKE) -C hub clean
	$(MAKE) -C hub run
	$(MAKE) -C hub clean
	$(MAKE) -C hub run CONFIGS="-DVX_CFG_NOC_HUB_SER=1 -DVX_CFG_NOC_HUB_STAGES=0 -DVX_CFG_NOC_HUB_ROOM=2"
	$(MAKE) -C hub clean
	$(MAKE) -C hub run SHAPE="-DVX_CFG_MPS_PER_L2_BLOCK=2 -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_SLICES_PER_LTC=4" CONFIGS="-DVX_CFG_NOC_HUB_STAGES=7"
	$(MAKE) -C hub clean
else
	@echo "run-hub: the H100 path is RV64 only (skipped at XLEN $(XLEN))"
endif

# The front end's PEs. Each bench's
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
	$(call fe_bench_case,warp_ops,-DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=4,^[01]$(comma))
	$(call fe_bench_case,warp_ops,$(WARP_OPS_SHAPE) -DWOP_BENCH_PORTS=2,^[0-3]$(comma))
	$(call fe_bench_case,warp_ops,$(WARP_OPS_SHAPE) -DWOP_BENCH_PORTS=4,^[0-7]$(comma))
	$(MAKE) -C warp_ops clean

UNIFORM_SHAPE := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=4
run-uniform:
	$(call fe_bench_case,uniform,$(UNIFORM_SHAPE),.)
	$(MAKE) -C uniform clean

# The lane dispatcher against a golden queue of packets: every split of a warp
# into packets that a unit can have, with one block for all issue slots and with
# one per slot. MAX_FANOUT 10 and 11 put 16 threads just above and just below
# the width from which its packet iterator has an output register.
# $(1)=CONFIGS $(2)=NUM_LANES $(3)=BLOCK_SIZE $(4)=MAX_FANOUT
define lane_dispatch_case
	$(MAKE) -C lane_dispatch clean
	$(MAKE) -C lane_dispatch run CONFIGS="$(1)" NUM_LANES=$(2) BLOCK_SIZE=$(3) MAX_FANOUT=$(4)
endef
LANE_DISPATCH_T32 := -DVX_CFG_NUM_THREADS=32 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_ISSUE_WIDTH=4
LANE_DISPATCH_T16 := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=8 -DVX_CFG_ISSUE_WIDTH=2
run-lane-dispatch:
	$(call lane_dispatch_case,$(LANE_DISPATCH_T32),32,4,8)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T32),16,4,8)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T32),16,1,8)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T32),16,2,8)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T32),8,4,8)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T32),8,1,8)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T32),2,4,8)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T16),8,2,10)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T16),8,2,11)
	$(call lane_dispatch_case,$(LANE_DISPATCH_T16),4,1,11)
	$(MAKE) -C lane_dispatch clean
