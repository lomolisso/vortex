ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

CLOCK_FREQ	?= 800
DELAY_UNC 	?= 0.02
DELAY_IO  	?= 0.05
SAIF_FILE 	?=
SAIF_INST 	?=
LIB_TYPE 	?= DEFAULT

# Synthesis optimization level (standardized across hw/syn):
#   0 -- compile -map_effort low    (fastest, lowest QoR)
#   1 -- compile -map_effort medium
#   2 -- compile_ultra              (no retiming)
#   3 -- compile_ultra -retime      (default, highest QoR)
# project.tcl reads this through the OPT_LEVEL env var.
OPT_LEVEL ?= 3

SRC_DIR := $(VORTEX_HOME)/hw/syn/synopsys
LIB_DIR := $(VORTEX_HOME)/hw/syn/libs

ASAP7_ROOT      := /mnt/nas0/eda.libs/asap7
ASAP7_LIB_ROOT  := $(ASAP7_ROOT)/asap7sc7p5t_28/LIB/NLDM
ASAP7_SRAM_LIB  := $(ASAP7_ROOT)/ASAP7_SRAM_0p0/generated/LIB/srambank_128x4x32_6t122.lib
ASAP7_SRAM_DB   := $(ASAP7_ROOT)/ASAP7_SRAM_0p0/generated/LIB/srambank_128x4x32_6t122.db
ASAP7_NAME      := "ASAP7 (7nm)"
# physical libs for layout/images (fc_shell): 4x-scaled LEF + .tf are 4000 DBU/um
ASAP7_TF        := $(ASAP7_ROOT)/asap7_snps/icc/asap07_icc.tf
ASAP7_LEFS      := $(wildcard $(ASAP7_ROOT)/asap7sc7p5t_28/LEF/scaled/asap7sc7p5t_28_*_4x_220121a.lef)
ASAP7_TLU       := $(ASAP7_ROOT)/asap7_snps/starrc/asap07.tluplus
ASAP7_DBS       := $(wildcard $(ASAP7_ROOT)/asap7sc7p5t_28/LIB/NLDM/*_TT_nldm.db)
ASAP7_PSRAM_DBS := $(wildcard $(ASAP7_ROOT)/ASAP7_SRAM_0p0/generated/LIB/*.db)
ASAP7_SCALE     := 4000

SAED14_ROOT     := /mnt/nas0/eda.libs/saed14/EDK_03_2025
SAED14_LIB_ROOT := $(SAED14_ROOT)/SAED14nm_EDK_STD_SLVT/liberty/nldm
SAED14_SRAM_LIB := $(SAED14_ROOT)/SAED14nm_EDK_SRAM/liberty/nldm/saed14sram_tt0p8v25c.lib
SAED14_SRAM_DB  := $(SAED14_ROOT)/SAED14nm_EDK_SRAM/liberty/nldm/saed14sram_tt0p8v25c.db
SAED14_NAME     := "SAED14 (14nm SLVT)"

DEFAULT_ROOT     :=
DEFAULT_LIB_ROOT :=
DEFAULT_SRAM_LIB :=
DEFAULT_SRAM_DB  :=
DEFAULT_NAME     := "NanGate 15nm OCL"

LIB_ROOT := $($(LIB_TYPE)_LIB_ROOT)
SRAM_LIB := $($(LIB_TYPE)_SRAM_LIB)
SRAM_DB  := $($(LIB_TYPE)_SRAM_DB)
LIB_NAME := $($(LIB_TYPE)_NAME)

ifeq ($(LIB_NAME),)
    $(error Invalid LIB_TYPE=$(LIB_TYPE).)
endif

# physical PDK selection for the layout/images flow (empty for libs not yet wired)
PDK_TF       := $($(LIB_TYPE)_TF)
PDK_LEFS     := $($(LIB_TYPE)_LEFS)
PDK_TLU      := $($(LIB_TYPE)_TLU)
PDK_DBS      := $($(LIB_TYPE)_DBS)
PDK_SRAM_DBS := $($(LIB_TYPE)_PSRAM_DBS)
PDK_SCALE    := $(or $($(LIB_TYPE)_SCALE),10000)
IMG_UTIL     ?= 0.60

$(info [Make] Using library $(LIB_NAME))

DEFAULT_LIB := $(LIB_DIR)/NanGate_15nm_OCL.db
SYN_LIB_ENV := $(if $(LIB_TGT),LIB_TGT=$(LIB_TGT),$(if $(LIB_ROOT),LIB_ROOT=$(LIB_ROOT),LIB_TGT=$(DEFAULT_LIB)))

# Library cell behind VX_clockgate. A library without one, or another one in LIB_TGT, stops a design with a clock gate:
# the reference stays unresolved (LINK-5).
ASAP7_ICG   := asap7
DEFAULT_ICG := nangate15
ICG_MAP ?= $(if $($(LIB_TYPE)_ICG),$(LIB_DIR)/icg/$($(LIB_TYPE)_ICG).v)

TOP_LEVEL_ENTITY ?= Vortex
PREFIX ?= build

SCRIPT_DIR := $(VORTEX_HOME)/hw/scripts
RTL_DIR := $(VORTEX_HOME)/hw/rtl

WALL_IGNORE := "*/stream_omega_net.sv,*/fpnew_pkg.sv"

CP = cp -rf
RMDIR = rm -rf
ECHO = @echo

BUILD_DIR := $(PREFIX)_$(TOP_LEVEL_ENTITY)
BIN_DIR := $(BUILD_DIR)/bin

# control RTL debug tracing states
DBG_TRACE_FLAGS += -DDBG_TRACE_PIPELINE
DBG_TRACE_FLAGS += -DDBG_TRACE_MEM
DBG_TRACE_FLAGS += -DDBG_TRACE_CACHE
DBG_TRACE_FLAGS += -DDBG_TRACE_AFU
DBG_TRACE_FLAGS += -DDBG_TRACE_GBAR
DBG_TRACE_FLAGS += -DDBG_TRACE_TCU

# Control logic analyzer monitors
DBG_SCOPE_FLAGS += -DDBG_SCOPE_AFU
DBG_SCOPE_FLAGS += -DDBG_SCOPE_ISSUE
DBG_SCOPE_FLAGS += -DDBG_SCOPE_FETCH
DBG_SCOPE_FLAGS += -DDBG_SCOPE_LSU

ifdef NUM_CORES
# cluster configuration
CONFIGS_1c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=1
CONFIGS_2c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=2
CONFIGS_4c  := -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=4  -DVX_CFG_L2_ENABLE
CONFIGS_8c	:= -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=8  -DVX_CFG_L2_ENABLE
CONFIGS_16c	:= -DVX_CFG_NUM_CLUSTERS=1 -DVX_CFG_NUM_CORES=16 -DVX_CFG_L2_ENABLE
CONFIGS_32c := -DVX_CFG_NUM_CLUSTERS=2 -DVX_CFG_NUM_CORES=16 -DVX_CFG_L2_ENABLE
CONFIGS_64c := -DVX_CFG_NUM_CLUSTERS=4 -DVX_CFG_NUM_CORES=16 -DVX_CFG_L2_ENABLE
CONFIGS += $(CONFIGS_$(NUM_CORES)c)
endif

CONFIGS += -DSYNTHESIS -DASIC -DSYNOPSYS

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')

# include paths
RTL_INCLUDE = -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/core -I$(RTL_DIR)/hash -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/cache
ifneq (,$(filter -DVX_CFG_EXT_F_ENABLE, $(XCONFIGS)))
	RTL_INCLUDE += -I$(RTL_DIR)/fpu
endif

RTL_INCLUDE += -I$(LIB_DIR)/no_mem

# What the memories become; there is no default.
#   provisional, asap7   macros of the table, SRAM_DB = their .db files; a shape without a macro stops the build
#   flops                flip-flops (`synthesis-nosram`)
#   estimate             black boxes with an estimated area (`synthesis-estsram`)
# Arrays outside VX_ram can become flip-flops with every backend; the closing lines name and count them.
RAM_BACKEND ?=
RAM_BACKENDS := provisional asap7 flops estimate
RAM_TABLES  ?= $(VORTEX_HOME)/hw/syn/sram/macros.tsv
RAM_TABLE_PY := $(VORTEX_HOME)/hw/syn/sram/ram_table.py
RAM_TABLE   := python3 $(RAM_TABLE_PY)
REG_ARRAYS  := python3 $(VORTEX_HOME)/hw/syn/sram/reg_arrays.py

comma := ,

# Per-extension RTL sources (TCU/DXA/V/RTU/TEX/RASTER/OM) —
# single source of truth, appended based on the resolved XCONFIGS.
include $(VORTEX_HOME)/hw/syn/extensions.mk

# Debugging
ifdef DEBUG
	CFLAGS += $(DBG_TRACE_FLAGS)
else
	CFLAGS += -DNDEBUG
endif

# Enable scope analyzer
ifdef SCOPE
	CFLAGS += -DSCOPE $(DBG_SCOPE_FLAGS)
	SCOPE_JSON += $(BUILD_DIR)/scope.json
endif

# Enable perf counters
ifdef PERF
	CFLAGS += -DPERF_ENABLE
endif

CFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
# raw CONFIGS carries only an enum *value* (e.g. VX_CFG_TCU_TYPE=TFR); append the
# resolved type selectors so an enum override selects its RTL implementation.
CFLAGS += $(CONFIGS) $(filter -DVX_CFG_TCU_TYPE_% -DVX_CFG_FPU_TYPE_%,$(XCONFIGS))
CFLAGS += $(RTL_INCLUDE)

.PHONY: clean gen-sources check-macros synthesis-nosram synthesis-estsram synthesis images power-grid gds-render

all: synthesis

.PHONY: all gen-sources check-macros synthesis synthesis-nosram synthesis-estsram FORCE
.DELETE_ON_ERROR:

NETLIST := $(BUILD_DIR)/out/$(TOP_LEVEL_ENTITY).mapped.v
REGISTERS := $(BUILD_DIR)/reports/registers.txt
AREA := $(BUILD_DIR)/reports/area.rpt
RAM_FLOPS := $(BUILD_DIR)/reports/ram_flops.txt

# The backend and the contents of everything the memories are made from; its time changes only with them.
RAM_STAMP := $(BUILD_DIR)/ram_backend.txt
$(RAM_STAMP): FORCE
	$(if $(filter $(RAM_BACKENDS),$(RAM_BACKEND)),,$(error RAM_BACKEND="$(RAM_BACKEND)": say what the memories become, one of: $(RAM_BACKENDS)))
	@mkdir -p $(@D)
	@{ echo $(RAM_BACKEND); cat $(RAM_TABLES) $(RAM_TABLE_PY) $(LIB_DIR)/no_mem/*.v $(ICG_MAP); } > $@.new
	@if cmp -s $@.new $@; then rm $@.new; else mv $@.new $@; fi

gen-sources: $(BUILD_DIR)/sources.txt
$(BUILD_DIR)/sources.txt: $(RAM_STAMP)
	$(RMDIR) $@ $(BUILD_DIR)/src $(BUILD_DIR)/WORK
	$(SCRIPT_DIR)/gen_sources.sh -P -K $(CFLAGS) -C$(BUILD_DIR)/src -O$@.new
	$(RAM_TABLE) gen --backend $(RAM_BACKEND) --out $(BUILD_DIR)/src $(RAM_TABLES)
	$(if $(ICG_MAP),cp $(ICG_MAP) $(BUILD_DIR)/src/VX_clockgate_asic.v)
	mv $@.new $@

# Compares the mapped netlist's macros with the table.
# RAM_HAVE: how often the design holds each memory, e.g. "sm_array=1 l2_data=1".
CHECK_MACROS = $(RAM_TABLE) check --backend $(RAM_BACKEND) --netlist $(NETLIST) --top $(TOP_LEVEL_ENTITY) --flops $(RAM_FLOPS) $(addprefix --have ,$(RAM_HAVE)) $(RAM_TABLES)
check-macros:
	$(CHECK_MACROS)

# A script that DC stops (sh_continue_on_error, set_message_info -stop_on) leaves DC at its prompt, where the end of the
# input would exit with 0. The prompt reads "exit 1" instead; a script that gets to its end has left DC before.
synthesis: $(BUILD_DIR)/sources.txt
	rm -f $(BUILD_DIR)/out/$(TOP_LEVEL_ENTITY).mapped.* $(REGISTERS) $(AREA) $(RAM_FLOPS)
	cd $(BUILD_DIR) && echo "exit 1" | \
	TOP=$(TOP_LEVEL_ENTITY) \
	CLOCK_FREQ=$(CLOCK_FREQ) \
	DELAY_UNC=$(DELAY_UNC) \
	DELAY_IO=$(DELAY_IO) \
	SRC_FILE=sources.txt \
	SDC_FILE=$(SRC_DIR)/project.sdc \
	RAM_BACKEND=$(RAM_BACKEND) \
	MEM_LIBS="$(if $(filter provisional asap7,$(RAM_BACKEND)),$(SRAM_DB))" \
	BB_MODULES="$(if $(filter estimate,$(RAM_BACKEND)),VX_dp_ram_asic$(comma)VX_sp_ram_asic$(comma)VX_ram_array)" \
	SAIF_FILE="$(SAIF_FILE)" \
	SAIF_INST="$(SAIF_INST)" \
	OPT_LEVEL=$(OPT_LEVEL) \
	$(SYN_LIB_ENV) \
	TOOL_DIR=$(SCRIPT_DIR) \
	WALL_IGNORE=$(WALL_IGNORE) \
	dc_shell -f $(SRC_DIR)/project.tcl
	@test -s $(NETLIST) || { echo "ERROR: DC wrote no $(NETLIST)" >&2; exit 1; }
	$(REG_ARRAYS) names $(REGISTERS) --area $(AREA) --head RAM_BACKEND=$(RAM_BACKEND) > $(RAM_FLOPS)
	$(if $(filter provisional asap7,$(RAM_BACKEND)),$(if $(RAM_HAVE),$(CHECK_MACROS),@echo "WARNING: macros not compared with the table: RAM_HAVE is empty"))
	$(if $(filter provisional asap7,$(RAM_BACKEND)),$(if $(RAM_HAVE),,@cat $(RAM_FLOPS)),@cat $(RAM_FLOPS))

synthesis-nosram: override RAM_BACKEND := flops
synthesis-nosram: synthesis

synthesis-estsram: override RAM_BACKEND := estimate
synthesis-estsram: synthesis

# Layout images (placement, hierarchy, cell-density + power-density heat maps).
# Requires a completed synthesis (out/$(TOP).mapped.v). Uses fc_shell under Xvfb since
# icc2_shell is not installed. SAIF_FILE is optional -> power falls back to vectorless.
images:
	cd $(BUILD_DIR); \
	TOP=$(TOP_LEVEL_ENTITY) \
	NETLIST=out/$(TOP_LEVEL_ENTITY).mapped.v \
	SDC=out/$(TOP_LEVEL_ENTITY).post_compile.sdc \
	OUT_DIR=images \
	SAIF_FILE="$(SAIF_FILE)" \
	SAIF_INST="$(SAIF_INST)" \
	PDK_TF="$(PDK_TF)" \
	PDK_LEFS="$(PDK_LEFS)" \
	PDK_TLU="$(PDK_TLU)" \
	PDK_DBS="$(PDK_DBS)" \
	PDK_SRAM_DBS="$(PDK_SRAM_DBS)" \
	PDK_SCALE="$(PDK_SCALE)" \
	UTIL="$(IMG_UTIL)" \
	GDS="$(GDS)" \
	GDS_PLACE_OPT="$(GDS_PLACE_OPT)" \
	xvfb-run -a fc_shell -f $(SRC_DIR)/run_icc2.tcl > images.log 2>&1

# Spatial grid power-density map (paper/EDA-tool style): dump per-cell power from the
# placed block (images/<TOP>.dlib, so run 'make images' first), then grid + render.
# SAIF_FILE drives activity (else vectorless). Tune grid with POWER_GRID_N.
POWER_GRID_N ?= 64
power-grid:
	cd $(BUILD_DIR); \
	TOP=$(TOP_LEVEL_ENTITY) \
	OUT_DIR=images \
	SAIF_FILE="$(SAIF_FILE)" \
	SAIF_INST="$(SAIF_INST)" \
	PDK_DBS="$(PDK_DBS)" \
	CSV=images/cellpower.csv \
	xvfb-run -a fc_shell -f $(SRC_DIR)/dump_power.tcl > power_grid.log 2>&1
	cd $(BUILD_DIR); \
	python3 $(SRC_DIR)/powergrid.py images/cellpower.csv images/power_grid.png $(POWER_GRID_N) "$(TOP_LEVEL_ENTITY)" >> power_grid.log 2>&1

# Render a streamed GDS to layout images (full-chip overview + zoom) and a complete,
# self-contained GDS (ASAP7 cell polygons merged in). Needs the GDS from 'make images GDS=1'.
GDS_ZOOM_UM ?= 30
gds-render:
	cd $(BUILD_DIR); \
	python3 $(SRC_DIR)/gds_render.py images/$(TOP_LEVEL_ENTITY).gds gdsimg $(GDS_ZOOM_UM) > gds_render.log 2>&1

clean:
	$(RMDIR) $(BUILD_DIR)
