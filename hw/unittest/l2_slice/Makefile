ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := l2_slice

RTL_DIR  := $(VORTEX_HOME)/hw/rtl
DPI_DIR  := $(VORTEX_HOME)/hw/dpi
SIMX_DIR := $(VORTEX_HOME)/sim/simx

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

# Two partitions of 16 SMs and 16 slices.
SHAPE ?= -DVX_CFG_NUM_PARTITIONS=2 -DVX_CFG_GPCS_PER_PARTITION=2 -DVX_CFG_MPS_PER_L2_BLOCK=2
CONFIGS ?=
override CONFIGS += $(SHAPE) -DVX_CFG_NUM_THREADS=32 -DVX_CFG_CPCS_PER_GPC=2 -DVX_CFG_TPCS_PER_CPC=2 \
	-DVX_CFG_SMS_PER_TPC=2 -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_SLICES_PER_LTC=4
override CONFIGS += -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_FPAMO_ENABLE

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -I$(SIMX_DIR) -I$(SIM_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

SRCS += $(SRC_DIR)/main.cpp $(SIMX_DIR)/mem/l2_slice.cpp

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/noc/VX_noc_pkg.sv $(RTL_DIR)/l2/VX_l2_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/interfaces -I$(RTL_DIR)/mem -I$(RTL_DIR)/cache -I$(RTL_DIR)/noc -I$(RTL_DIR)/hash -I$(RTL_DIR)/l2 -I$(SRC_DIR)

PERF := 1

TOP := VX_l2_slice_top

include ../common.mk
