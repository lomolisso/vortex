include ../common.mk

DESTDIR ?= $(CURDIR)
USE_SST ?= 0
USE_GEM5 ?= 0
#SST_PKG ?= SST-14.1 # default SST package name

# USE_SST and USE_GEM5 are mutually exclusive — different external
# simulator wrappers with different LDFLAGS; building both into one
# binary makes no sense.
ifeq ($(USE_SST)$(USE_GEM5),11)
$(error USE_SST=1 and USE_GEM5=1 are mutually exclusive)
endif

OBJ_DIR = $(DESTDIR)/obj
CONFIG_FILE = $(DESTDIR)/simx_config.stamp
SRC_DIR = $(VORTEX_HOME)/sim/simx

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -fPIC -Wno-maybe-uninitialized
CXXFLAGS += -I$(SRC_DIR) -I$(SRC_DIR)/dxa -I$(SRC_DIR)/tex -I$(SRC_DIR)/om -I$(SRC_DIR)/raster -I$(SRC_DIR)/rtu -I$(SRC_DIR)/kmu -I$(SRC_DIR)/mem -I$(SRC_DIR)/dtm -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(THIRD_PARTY_DIR)
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
CXXFLAGS += $(CONFIGS)

LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')

# VX_config.h selects on enum companions, which raw CONFIGS lacks for a value override.
CXXFLAGS += $(filter -DVX_CFG_DRAM_MODEL_% -DVX_CFG_DRAM_PAGE_POLICY_% -DVX_CFG_DRAM_RW_POLICY_% -DVX_CFG_DRAM_SCHED_% -DVX_CFG_DRAM_REFRESH_%,$(XCONFIGS))

# Source files definition
SRCS = $(SW_COMMON_DIR)/util.cpp $(SIM_COMMON_DIR)/mem.cpp $(SW_COMMON_DIR)/softfloat_ext.cpp $(SW_COMMON_DIR)/rvfloats.cpp $(SIM_COMMON_DIR)/cmd_processor.cpp $(SIM_COMMON_DIR)/elf_loader.cpp $(SIM_COMMON_DIR)/host_monitor.cpp $(SIM_COMMON_DIR)/cout_drainer.cpp
SRCS += $(SRC_DIR)/processor.cpp $(SRC_DIR)/partition.cpp $(SRC_DIR)/cluster.cpp $(SRC_DIR)/cpc.cpp $(SRC_DIR)/socket.cpp $(SRC_DIR)/core.cpp $(SRC_DIR)/scheduler.cpp $(SRC_DIR)/cta_dispatcher.cpp $(SRC_DIR)/barrier_unit.cpp
SRCS += $(SRC_DIR)/kmu/kmu.cpp
SRCS += $(SRC_DIR)/decode.cpp $(SRC_DIR)/decompressor.cpp $(SRC_DIR)/scoreboard.cpp $(SRC_DIR)/sequencer.cpp $(SRC_DIR)/opc_unit.cpp $(SRC_DIR)/dispatcher.cpp
SRCS += $(SRC_DIR)/alu_unit.cpp $(SRC_DIR)/fpu_unit.cpp $(SRC_DIR)/lsu_unit.cpp $(SRC_DIR)/sfu_unit.cpp $(SRC_DIR)/wctl_unit.cpp $(SRC_DIR)/csr_unit.cpp
SRCS += $(SRC_DIR)/mem/cache.cpp $(SRC_DIR)/mem/cache_cluster.cpp $(SRC_DIR)/mem/memory.cpp $(SRC_DIR)/mem/local_mem.cpp $(SRC_DIR)/mem/mem_coalescer.cpp
# The SM array; its atomic path (shared atomics, DXA completions, mbarrier ops) is built with or without the A extension.
ifneq ($(filter -DVX_CFG_H100_SM_ENABLE, $(XCONFIGS)),)
	CXXFLAGS += -I$(SRC_DIR)/amo
	SRCS += $(SRC_DIR)/mem/sm_sram.cpp $(SRC_DIR)/mem/sm_l1.cpp
endif
SRCS += $(SRC_DIR)/mem/local_mem_switch.cpp $(SRC_DIR)/mem/lsu_mem_adapter.cpp
SRCS += $(SRC_DIR)/dtm/debug_module.cpp $(SRC_DIR)/dtm/jtag_dtm.cpp $(SRC_DIR)/dtm/remote_bitbang.cpp

# Add A extension sources
ifneq ($(filter -DVX_CFG_EXT_A_ENABLE, $(XCONFIGS)),)
	CXXFLAGS += -I$(SRC_DIR)/amo
	SRCS += $(SRC_DIR)/amo/amo_unit.cpp
endif

SRCS += $(SRC_DIR)/operands.cpp
# Add TCU extension sources
ifneq ($(filter -DVX_CFG_EXT_TCU_ENABLE, $(XCONFIGS)),)
	CXXFLAGS += -I$(SRC_DIR)/tcu
	SRCS += $(SRC_DIR)/tcu/tcu_unit.cpp
	SRCS += $(SRC_DIR)/tcu/tcu_tbuf.cpp
endif

# Add VM sources
ifneq ($(filter -DVX_CFG_VM_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/mem/mmu.cpp
	SRCS += $(SRC_DIR)/mem/mmu_tlb.cpp
	SRCS += $(SRC_DIR)/mem/tlb_l2.cpp
	SRCS += $(SRC_DIR)/mem/ptw.cpp
endif

# Add DXA extension sources
ifneq ($(filter -DVX_CFG_EXT_DXA_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/dxa/dxa_core.cpp
	SRCS += $(SRC_DIR)/dxa/dxa_unit.cpp
	SRCS += $(SRC_DIR)/dxa/dxa_compl.cpp
endif

# Add DLMEM extension sources; a unit joins once its source exists.
ifneq ($(filter -DVX_CFG_EXT_DLMEM_ENABLE, $(XCONFIGS)),)
	SRCS += $(wildcard $(SRC_DIR)/kmu/cta_gang.cpp)
	SRCS += $(wildcard $(SRC_DIR)/kmu/cta_admit.cpp)
	SRCS += $(wildcard $(SRC_DIR)/dlmem/dlmem_xlate.cpp)
	SRCS += $(SRC_DIR)/dlmem/dlmem_egress.cpp $(SRC_DIR)/dlmem/dlmem_ingress.cpp $(SRC_DIR)/dlmem/dlmem_wtrack.cpp
	SRCS += $(SRC_DIR)/dlmem/dlmem_switch.cpp $(SRC_DIR)/dlmem/dlmem_xbar.cpp
endif

ifneq ($(filter -DVX_CFG_EXT_MBAR_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/mbar_waiters.cpp
	SRCS += $(SRC_DIR)/cpa_unit.cpp
endif

ifneq ($(and $(filter -DVX_CFG_EXT_DXA_ENABLE, $(XCONFIGS)),$(filter -DVX_CFG_EXT_MBAR_ENABLE, $(XCONFIGS))),)
	SRCS += $(SRC_DIR)/bg_unit.cpp
endif

# Graphics SW helpers (TextureSampler / DepthTencil / Blender / Rasterizer).
# Added once if any of TEX/OM/RASTER is enabled.
ifneq ($(or $(filter -DVX_CFG_EXT_TEX_ENABLE, $(XCONFIGS)),$(filter -DVX_CFG_EXT_OM_ENABLE, $(XCONFIGS)),$(filter -DVX_CFG_EXT_RASTER_ENABLE, $(XCONFIGS))),)
	SRCS += $(SW_COMMON_DIR)/gfx_ff_model.cpp
endif

# Add TEX extension sources (functional cluster-shared TexCore + per-core TexUnit)
ifneq ($(filter -DVX_CFG_EXT_TEX_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/tex/tex_core.cpp
	SRCS += $(SRC_DIR)/tex/tex_unit.cpp
endif

# Add OM extension sources
ifneq ($(filter -DVX_CFG_EXT_OM_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/om/om_core.cpp
	SRCS += $(SRC_DIR)/om/om_unit.cpp
endif

# Add RASTER extension sources
ifneq ($(filter -DVX_CFG_EXT_RASTER_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/raster/raster_core.cpp
endif

# Add RTU extension sources
ifneq ($(filter -DVX_CFG_EXT_RTU_ENABLE, $(XCONFIGS)),)
	SRCS += $(SRC_DIR)/rtu/rtu_core.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_unit.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_isect.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_classifier.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_walker.cpp
	SRCS += $(SRC_DIR)/rtu/rtu_memory.cpp
endif

# SST integration: build libvortex.so as the SST element library and
# include the SST::Component wrapper. Requires SST 15.x in PATH.
# -Wno-deprecated-declarations: SST 15.1 deprecated Handler<> in favor
# of Handler2<>; the upstream-shaped Component code uses Handler<>.
# Suppress until vortex_gpgpu.cpp is migrated to Handler2.
ifeq ($(USE_SST),1)
	CXXFLAGS += $(shell sst-config --ELEMENT_CXXFLAGS) -Wno-deprecated-declarations
	LDFLAGS  += $(shell sst-config --ELEMENT_LDFLAGS)
	SRCS     += $(SRC_DIR)/sst/vortex_simulator.cpp $(SRC_DIR)/sst/vortex_gpgpu.cpp
endif

# gem5 integration: build libvortex-gem5.so (the C ABI library loaded
# by the gem5 VortexGPGPU SimObject). The gem5 wrapper source is kept
# out of the default SRCS list and pulled into VORTEX_GEM5_SRCS so the
# default simx binary does not carry it.
VORTEX_GEM5_SRCS := $(SRC_DIR)/gem5/vortex_gpgpu.cpp $(SRC_DIR)/gem5/dev_mem.cpp

# Optimization of a release build. libsimx is a shared library: without
# -fno-semantic-interposition the compiler may not inline a call to any of its
# own exported functions, and -fno-plt calls them without a PLT stub.
SIMX_OPT ?= -O3 -fno-semantic-interposition -fno-plt

# Debugging
ifdef DEBUG
	CXXFLAGS += -g -O0 -DVX_DBG_DEBUG_LEVEL=$(DEBUG)
else
	CXXFLAGS += $(SIMX_OPT) -DNDEBUG
endif

# Enable perf counters
ifdef PERF
	CXXFLAGS += -DPERF_ENABLE
endif

# Convert sources to object files (in build directory)
COMMON_SRCS     := $(filter $(SW_COMMON_DIR)/%.cpp,$(SRCS))
SIM_COMMON_SRCS := $(filter $(SIM_COMMON_DIR)/%.cpp,$(SRCS))
SRC_SRCS        := $(filter $(SRC_DIR)/%.cpp,$(SRCS))
COMMON_OBJS     := $(patsubst $(SW_COMMON_DIR)/%.cpp,$(OBJ_DIR)/common/%.o,$(COMMON_SRCS))
SIM_COMMON_OBJS := $(patsubst $(SIM_COMMON_DIR)/%.cpp,$(OBJ_DIR)/sim_common/%.o,$(SIM_COMMON_SRCS))
SRC_OBJS        := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(SRC_SRCS))
OBJS            := $(COMMON_OBJS) $(SIM_COMMON_OBJS) $(SRC_OBJS)
MAIN_OBJ    := $(OBJ_DIR)/main.o
DXA_OOO_TEST_OBJ  := $(OBJ_DIR)/tests/dxa_ooo_test.o
DXA_OOO_TEST      := $(DESTDIR)/dxa_ooo_test
RVC_TEST_OBJ      := $(OBJ_DIR)/tests/rvc_decompress_test.o
RVC_TEST          := $(DESTDIR)/rvc_decompress_test

# The DLMEM network links standalone into its unit test, outside libsimx.
DLMEM_NOC_SRCS     := $(SRC_DIR)/dlmem/dlmem_switch.cpp $(SRC_DIR)/dlmem/dlmem_xbar.cpp
DLMEM_NOC_OBJS     := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(DLMEM_NOC_SRCS))
DLMEM_NOC_TEST_OBJ := $(OBJ_DIR)/tests/dlmem_noc_test.o
DLMEM_NOC_TEST     := $(DESTDIR)/dlmem_noc_test

# The gang unit test links libsimx, which carries the gang in DLMEM builds.
CTA_GANG_TEST_OBJ := $(OBJ_DIR)/tests/cta_gang_test.o
CTA_GANG_TEST     := $(DESTDIR)/cta_gang_test

# The cluster-dispatch test drives the admission unit (kmu/cta_admit) from libsimx.
CLUSTER_DISPATCH_TEST_OBJ := $(OBJ_DIR)/tests/cluster_dispatch_test.o
CLUSTER_DISPATCH_TEST     := $(DESTDIR)/cluster_dispatch_test

# The DLMEM translation and endpoints link standalone into their unit tests.
DLMEM_XLATE_SRCS     := $(SRC_DIR)/dlmem/dlmem_xlate.cpp $(SRC_DIR)/dlmem/dlmem_wtrack.cpp
DLMEM_XLATE_OBJS     := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(DLMEM_XLATE_SRCS))
DLMEM_XLATE_TEST_OBJ := $(OBJ_DIR)/tests/dlmem_xlate_test.o
DLMEM_XLATE_TEST     := $(DESTDIR)/dlmem_xlate_test

DLMEM_EP_SRCS     := $(SRC_DIR)/dlmem/dlmem_egress.cpp $(SRC_DIR)/dlmem/dlmem_ingress.cpp $(SRC_DIR)/dlmem/dlmem_wtrack.cpp $(DLMEM_NOC_SRCS)
DLMEM_EP_OBJS     := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(DLMEM_EP_SRCS))
DLMEM_EP_TEST_OBJ := $(OBJ_DIR)/tests/dlmem_ep_test.o
DLMEM_EP_TEST     := $(DESTDIR)/dlmem_ep_test

# The local-memory switch test links libsimx, whose switch has the remote leg in DLMEM builds.
LMEM_SWITCH_TEST_OBJ := $(OBJ_DIR)/tests/lmem_switch_test.o
LMEM_SWITCH_TEST     := $(DESTDIR)/lmem_switch_test
MBAR_WAITERS_TEST_OBJ := $(OBJ_DIR)/tests/mbar_waiters_test.o
MBAR_WAITERS_TEST     := $(DESTDIR)/mbar_waiters_test
DXA_COMPL_TEST_OBJ := $(OBJ_DIR)/tests/dxa_compl_test.o
DXA_COMPL_TEST     := $(DESTDIR)/dxa_compl_test
DXA_BULK_TEST_OBJ  := $(OBJ_DIR)/tests/dxa_bulk_test.o
DXA_BULK_TEST      := $(DESTDIR)/dxa_bulk_test
CPA_UNIT_TEST_OBJ  := $(OBJ_DIR)/tests/cpa_unit_test.o
CPA_UNIT_TEST      := $(DESTDIR)/cpa_unit_test
BG_UNIT_TEST_OBJ   := $(OBJ_DIR)/tests/bg_unit_test.o
BG_UNIT_TEST       := $(DESTDIR)/bg_unit_test
DXA_TMAP_CORE_TEST_OBJ := $(OBJ_DIR)/tests/dxa_tmap_core_test.o
DXA_TMAP_CORE_TEST     := $(DESTDIR)/dxa_tmap_core_test

DEPS := $(OBJS:.o=.d) $(MAIN_OBJ:.o=.d) $(DXA_OOO_TEST_OBJ:.o=.d) $(RVC_TEST_OBJ:.o=.d)
DEPS += $(DLMEM_NOC_OBJS:.o=.d) $(DLMEM_NOC_TEST_OBJ:.o=.d)
DEPS += $(CTA_GANG_TEST_OBJ:.o=.d)
DEPS += $(DLMEM_XLATE_OBJS:.o=.d) $(DLMEM_XLATE_TEST_OBJ:.o=.d)
DEPS += $(DLMEM_EP_OBJS:.o=.d) $(DLMEM_EP_TEST_OBJ:.o=.d)
DEPS += $(LMEM_SWITCH_TEST_OBJ:.o=.d)
DEPS += $(MBAR_WAITERS_TEST_OBJ:.o=.d)
DEPS += $(DXA_COMPL_TEST_OBJ:.o=.d)
DEPS += $(DXA_BULK_TEST_OBJ:.o=.d)
DEPS += $(CPA_UNIT_TEST_OBJ:.o=.d)
DEPS += $(BG_UNIT_TEST_OBJ:.o=.d)
DEPS += $(DXA_TMAP_CORE_TEST_OBJ:.o=.d)

# generate .d files alongside .o files
CXXFLAGS += -MMD -MP -MF $(@:.o=.d)

ifeq ($(USE_SST), 1)
VORTEX_SST_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(VORTEX_SST_SRCS))
DEPS += $(VORTEX_SST_OBJS:.o=.d)
endif

ifeq ($(USE_GEM5), 1)
VORTEX_GEM5_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(VORTEX_GEM5_SRCS))
DEPS             += $(VORTEX_GEM5_OBJS:.o=.d)
endif


# optional: pipe through ccache if you have it
CXX := $(if $(shell which ccache),ccache $(CXX),$(CXX))

PROJECT := simx
VORTEX_LIB := libvortex.so
VORTEX_GEM5_LIB := libvortex-gem5.so

.PHONY: all force test-dxa-ooo test-rvc-decompress test-dlmem-noc test-cta-gang test-cluster-dispatch test-dlmem-xlate test-dlmem-ep test-lmem-switch test-mbar-waiters test-dxa-compl test-dxa-bulk test-cpa-unit test-bg-unit test-dxa-tmap-core clean clean-lib clean-exe clean-obj libvortex clean-libvortex libvortex-gem5 clean-libvortex-gem5

ifeq ($(USE_SST), 1)
all: $(DESTDIR)/$(PROJECT) $(DESTDIR)/$(VORTEX_LIB)
else ifeq ($(USE_GEM5), 1)
all: $(DESTDIR)/$(PROJECT) $(DESTDIR)/$(VORTEX_GEM5_LIB)
else
all: $(DESTDIR)/$(PROJECT)
endif

include $(SIM_COMMON_DIR)/dram/ramulator.mk
LDFLAGS += $(VXDRAM_LDFLAGS)

$(DESTDIR)/$(PROJECT) $(DESTDIR)/lib$(PROJECT).so $(DESTDIR)/$(VORTEX_LIB) $(DESTDIR)/$(VORTEX_GEM5_LIB): $(VXDRAM_LIB)
$(DXA_OOO_TEST) $(RVC_TEST) $(DLMEM_NOC_TEST) $(CTA_GANG_TEST) $(CLUSTER_DISPATCH_TEST) $(DLMEM_XLATE_TEST) $(DLMEM_EP_TEST): $(VXDRAM_LIB)
$(LMEM_SWITCH_TEST) $(MBAR_WAITERS_TEST) $(DXA_COMPL_TEST) $(DXA_BULK_TEST) $(CPA_UNIT_TEST) $(BG_UNIT_TEST) $(DXA_TMAP_CORE_TEST): $(VXDRAM_LIB)

# build common object files
$(OBJ_DIR)/common/%.o: $(SW_COMMON_DIR)/%.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# build sim-only common object files
$(OBJ_DIR)/sim_common/%.o: $(SIM_COMMON_DIR)/%.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# build source object files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# build SST-specific source object files
$(VORTEX_SST_OBJS): $(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(SST_CFLAGS) -c $< -o $@

# build main object file
$(MAIN_OBJ): $(SRC_DIR)/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(DXA_OOO_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/dxa_ooo/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(RVC_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/rvc_decompress/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(DLMEM_NOC_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/dlmem_noc/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CTA_GANG_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/cta_gang/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CLUSTER_DISPATCH_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/cluster_dispatch/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(DLMEM_XLATE_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/dlmem_xlate/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(DLMEM_EP_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/dlmem_ep/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LMEM_SWITCH_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/lmem_switch/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(MBAR_WAITERS_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/mbar_waiters/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(DXA_COMPL_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/dxa_compl/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(DXA_BULK_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/dxa_bulk/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CPA_UNIT_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/cpa_unit/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BG_UNIT_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/bg_unit/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(DXA_TMAP_CORE_TEST_OBJ): $(VORTEX_HOME)/tests/unittest/dxa_tmap_core/main.cpp $(CONFIG_FILE)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Main executable
$(DESTDIR)/$(PROJECT): $(OBJS) $(MAIN_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-dxa-ooo: $(DXA_OOO_TEST)
	$(DXA_OOO_TEST)

$(DXA_OOO_TEST): $(OBJS) $(DXA_OOO_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-rvc-decompress: $(RVC_TEST)
	$(RVC_TEST)

$(RVC_TEST): $(OBJS) $(RVC_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-dlmem-noc: $(DLMEM_NOC_TEST)
	$(DLMEM_NOC_TEST) $(DLMEM_NOC_OPTS)

$(DLMEM_NOC_TEST): $(DLMEM_NOC_OBJS) $(DLMEM_NOC_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-cta-gang: $(CTA_GANG_TEST)
	$(CTA_GANG_TEST) $(CTA_GANG_OPTS)

$(CTA_GANG_TEST): $(OBJS) $(CTA_GANG_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-cluster-dispatch: $(CLUSTER_DISPATCH_TEST)
	$(CLUSTER_DISPATCH_TEST) $(CLUSTER_DISPATCH_OPTS)

$(CLUSTER_DISPATCH_TEST): $(OBJS) $(CLUSTER_DISPATCH_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-dlmem-xlate: $(DLMEM_XLATE_TEST)
	$(DLMEM_XLATE_TEST) $(DLMEM_XLATE_OPTS)

$(DLMEM_XLATE_TEST): $(DLMEM_XLATE_OBJS) $(DLMEM_XLATE_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-dlmem-ep: $(DLMEM_EP_TEST)
	$(DLMEM_EP_TEST) $(DLMEM_EP_OPTS)

$(DLMEM_EP_TEST): $(DLMEM_EP_OBJS) $(DLMEM_EP_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-lmem-switch: $(LMEM_SWITCH_TEST)
	$(LMEM_SWITCH_TEST) $(LMEM_SWITCH_OPTS)

$(LMEM_SWITCH_TEST): $(OBJS) $(LMEM_SWITCH_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-mbar-waiters: $(MBAR_WAITERS_TEST)
	$(MBAR_WAITERS_TEST) $(MBAR_WAITERS_OPTS)

$(MBAR_WAITERS_TEST): $(OBJS) $(MBAR_WAITERS_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-dxa-compl: $(DXA_COMPL_TEST)
	$(DXA_COMPL_TEST) $(DXA_COMPL_OPTS)

$(DXA_COMPL_TEST): $(OBJS) $(DXA_COMPL_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-dxa-bulk: $(DXA_BULK_TEST)
	$(DXA_BULK_TEST) $(DXA_BULK_OPTS)

$(DXA_BULK_TEST): $(OBJS) $(DXA_BULK_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-cpa-unit: $(CPA_UNIT_TEST)
	$(CPA_UNIT_TEST) $(CPA_UNIT_OPTS)

$(CPA_UNIT_TEST): $(OBJS) $(CPA_UNIT_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-bg-unit: $(BG_UNIT_TEST)
	$(BG_UNIT_TEST) $(BG_UNIT_OPTS)

$(BG_UNIT_TEST): $(OBJS) $(BG_UNIT_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

test-dxa-tmap-core: $(DXA_TMAP_CORE_TEST)
	$(DXA_TMAP_CORE_TEST) $(DXA_TMAP_CORE_OPTS)

$(DXA_TMAP_CORE_TEST): $(OBJS) $(DXA_TMAP_CORE_TEST_OBJ)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) $(LDFLAGS) -o $@

# Shared library
$(DESTDIR)/lib$(PROJECT).so: $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) -shared $(LDFLAGS) -o $@

# Vortex SST simulator component shared library
libvortex: $(DESTDIR)/$(VORTEX_LIB)

$(DESTDIR)/$(VORTEX_LIB): $(OBJS) $(VORTEX_SST_OBJS)
	$(CXX) $(CXXFLAGS) $(SST_CFLAGS) \
	-I./sim/simx \
	$(OBJS) $(VORTEX_SST_SRCS) \
	-shared -o $@ \
	$(LDFLAGS) $(SST_LFLAGS)

# Vortex gem5 device shared library — the gem5 SimObject dlopens this
# and calls the C ABI declared in sim/simx/gem5/vortex_gpgpu.h.
libvortex-gem5: $(DESTDIR)/$(VORTEX_GEM5_LIB)

$(DESTDIR)/$(VORTEX_GEM5_LIB): $(OBJS) $(VORTEX_GEM5_OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out $(VXDRAM_LIB),$^) -shared $(LDFLAGS) -Wl,-soname,$(VORTEX_GEM5_LIB) -o $@

# updates the timestamp when flags changed.
# `-MF $@` names the stamp itself, and callers spell DESTDIR differently
# (`.../sw/runtime/simx/..` vs `.../sw/runtime`); keeping it would make the
# stamp differ between callers and rebuild the simulator on every switch.
$(CONFIG_FILE): force
	@mkdir -p $(@D)
	@printf '%s\n' "$(filter-out -MF $@,$(CXXFLAGS))" > $@.tmp
	@if ! cmp -s $@.tmp $@; then \
	  mv $@.tmp $@; \
	else \
	  rm $@.tmp; \
	fi

# include the auto-generated header deps; silences warnings if missing
-include $(DEPS)

clean-lib:
	rm -f $(DESTDIR)/lib$(PROJECT).so

clean-libvortex:
	rm -f $(DESTDIR)/libvortex.so

clean-libvortex-gem5:
	rm -f $(DESTDIR)/$(VORTEX_GEM5_LIB)

clean-exe:
	rm -f $(DESTDIR)/$(PROJECT) $(DXA_OOO_TEST) $(DLMEM_NOC_TEST) $(CTA_GANG_TEST) $(DLMEM_XLATE_TEST) $(DLMEM_EP_TEST) $(LMEM_SWITCH_TEST) $(MBAR_WAITERS_TEST)

clean-obj:
	rm -rf $(OBJ_DIR)

clean: clean-lib clean-libvortex clean-libvortex-gem5 clean-exe clean-obj clean-vxdram
