ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := hub

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi
SIMX_DIR := $(VORTEX_HOME)/sim/simx

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# 8 slices.
SHAPE ?= -DVX_CFG_MPS_PER_L2_BLOCK=1 -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_SLICES_PER_LTC=2
CONFIGS ?=
override CONFIGS += $(SHAPE) -DVX_CFG_L2_ENABLE -DVX_CFG_L2_NUM_BANKS=1 -DVX_CFG_L2_MEM_PORTS=1 -DVX_CFG_EXT_A_ENABLE -DVX_CFG_NOC_XBAR_ENABLE

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw
CXXFLAGS += -I$(SIMX_DIR) -I$(SIMX_DIR)/mem -I$(SIM_COMMON_DIR) -I$(THIRD_PARTY_DIR) -I$(THIRD_PARTY_DIR)/softfloat/source/include
LDFLAGS += -pthread

SRCS += $(SRC_DIR)/main.cpp $(SIMX_DIR)/hub.cpp $(SW_COMMON_DIR)/util.cpp

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/noc/VX_noc_pkg.sv $(RTL_DIR)/noc/VX_part_pkg.sv $(RTL_DIR)/l2/VX_l2_pkg.sv $(RTL_DIR)/noc/VX_hub_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/cache -I$(RTL_DIR)/noc -I$(RTL_DIR)/l2 -I$(SRC_DIR)

TOP := VX_hub_top

include ../common.mk
