ROOT_DIR := $(realpath ../..)
include $(ROOT_DIR)/config.mk

# --- master list ------------------------------------------------------
TESTS := \
    minimal                                                           \
    basic demo dogfood dropout dotproduct dotproduct2 mstress io_addr \
    arith printf diverge sort fence cache_order                       \
    vecadd vecadd_v1 sgemm sgemmx sgemm_v1 conv3 relu sgemv           \
    sgemm2 sgemm2_v1 madmax stencil3d raycast bfs jacobi pathfinder   \
    softmax fp_flags fcsr_order fpu_rate half_cvt switch_join issue_rate \
    sgemm2_dxa sgemm2_dxa_mcast                                       \
    dxa_copy dxa_copy_mcast dxa_kmajor_check lmem_amo_dma lmem_lrsc_dma \
    lmem_fairness warp_fair                                           \
    async_barrier async_gbarrier gbar_phase gbar_retire bar_slot_phase packld wgather wsync quad_lod \
    occupancy multikernel reopen module_reload single_cta warp_lanes cache_ways relaunch_dirty \
    vm_test vm_fault vm_stress

# Distributed local memory tests: the feature is RV64 only. cta_gang builds
# without DLMEM too, so it runs first and shares the default-config driver.
ifeq ($(XLEN),64)
TESTS += dlmem_cross
TESTS += cta_gang cluster_rank cluster_sync dlmem_local \
         dlmem_store dlmem_load dlmem_atomic dlmem_stress lmem_bar_order \
         dlmem_amo_order mbar_local mbar_wait mbar_remote \
         dxa_mbar dxa_load dxa_store dxa_bulk_mix dxa_rate dxa_crowd dxa_tmap dlmem_dxa dlmem_st_async dlmem_bulk atomic_fp mbar_ops cp_async \
         mbar_init_fence traffic code_miss
endif

# --- common exclude list ---------------------------------------------
EXCLUDE :=

# --- per-backend exclude lists ---------------------------------------
EXCLUDE_simx   :=
EXCLUDE_rtlsim :=
EXCLUDE_opae   :=
EXCLUDE_xrt    :=

BACKENDS := simx rtlsim opae xrt

# --- aggregate targets ------------------------------------------------
.PHONY: all clean $(addprefix run-,$(BACKENDS))

# `all` and every `run-<backend>` honor BOTH the common EXCLUDE and the
# backend-specific EXCLUDE_<backend>. `clean` walks the FULL list so a
# disabled tree still gets scrubbed.
ACTIVE_TESTS = $(filter-out $(EXCLUDE),$(TESTS))
backend_tests = $(filter-out $(EXCLUDE) $(EXCLUDE_$(1)),$(TESTS))

all:   $(addprefix build-,$(ACTIVE_TESTS))
clean: $(addprefix clean-,$(TESTS))

define backend_rule
.PHONY: run-$(1)
run-$(1): $$(addprefix run-$(1)-,$$(call backend_tests,$(1)))
endef
$(foreach b,$(BACKENDS),$(eval $(call backend_rule,$(b))))

# --- pattern recipes --------------------------------------------------
.PHONY: build-% clean-%

build-%:
	$(MAKE) -C $* all

clean-%:
	$(MAKE) -C $* clean

# run-<backend>-<test>: split "<backend>-<test>" on the first dash.
# Subdir names must not contain '-' (none currently do).
run-%:
	$(MAKE) -C $(word 2,$(subst -, ,$*)) run-$(word 1,$(subst -, ,$*))
