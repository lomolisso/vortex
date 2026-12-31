ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := issue_model

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# The shape comes with SHAPE. RTL_SHAPE may differ in the thread count, which costs
# the RTL bench compile time and, with full-width units, no cycle.
BASE := -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_TCU_ENABLE
SHAPE ?= -DVX_CFG_NUM_WARPS=32 -DVX_CFG_NUM_THREADS=32
RTL_SHAPE ?= $(SHAPE)
CONFIGS += $(BASE) $(RTL_SHAPE)

CXXFLAGS := -I$(SRC_DIR) -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/vm -I$(RTL_DIR)/core -I$(RTL_DIR)/dlmem -I$(SRC_DIR)

TOP := VX_issue_model_top

include ../common.mk

# The SimX half: the simulator of the same shape with its core's issue stage under the bench.
SIMX_SRC := $(VORTEX_HOME)/sim/simx
SIMX_CONFIGS := $(BASE) $(SHAPE)
# One directory per shape, so that no object of another shape is linked.
SIMX_OUT := $(CURDIR)/simx-$(shell echo '$(strip $(SIMX_CONFIGS))' | cksum | cut -d' ' -f1)
SIMX_FLAGS := -std=c++17 -Wall -Wextra -Wfatal-errors -O2 -DNDEBUG -I$(SRC_DIR) -I$(SIMX_SRC)
SIMX_FLAGS += $(addprefix -I$(SIMX_SRC)/,dxa tex om raster rtu kmu mem dtm amo tcu)
SIMX_FLAGS += -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(THIRD_PARTY_DIR)
SIMX_FLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include -I$(THIRD_PARTY_DIR)/ramulator/ext/spdlog/include
SIMX_FLAGS += -I$(THIRD_PARTY_DIR)/ramulator/ext/yaml-cpp/include -I$(THIRD_PARTY_DIR)/ramulator/src
SIMX_FLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(SIMX_CONFIGS)
SIMX_LIBS = $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
SIMX_LIBS += -Wl,--whole-archive $$(find $(SIMX_OUT) -name libvxdram.a | head -1) -Wl,--no-whole-archive
SIMX_LIBS += -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator -L$(THIRD_PARTY_DIR)/ramulator -lramulator

.PHONY: simx compare

simx:
	mkdir -p $(SIMX_OUT)
	$(MAKE) -C $(ROOT_DIR)/sim/simx DESTDIR=$(SIMX_OUT) CONFIGS="$(SIMX_CONFIGS)" $(SIMX_OUT)/simx
	$(CXX) $(SIMX_FLAGS) -c $(SRC_DIR)/simx_main.cpp -o $(SIMX_OUT)/bench.o
	$(CXX) $$(find $(SIMX_OUT)/obj -name '*.o' ! -name main.o ! -name core.o ! -path '*/obj/tests/*') $(SIMX_OUT)/bench.o $(SIMX_LIBS) -o $(SIMX_OUT)/issue_model

# Both halves even when the first one fails.
compare: all simx
	rc=0; $(DESTDIR)/$(PROJECT) $(OPTS) || rc=1; $(SIMX_OUT)/issue_model $(OPTS) || rc=1; exit $$rc
