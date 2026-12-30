ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := fma_x86

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -O2 -mavx -mfma

# The unit a core builds, with its lane sequencing: F32 and F64 side by side.
PARAMS := -GNUM_LANES=2 -GTAG_WIDTH=8 -GOUT_BUF=3
CONFIGS += -DVX_CFG_FPU_TYPE_STD -DSIMULATION
# The adders and multipliers that synthesis builds (VX_platform.vh).
VL_FLAGS += -DSTRUCTURAL_ARITH

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/fpu -I$(SRC_DIR)
VL_FLAGS += -I$(ROOT_DIR)/hw

TOP := VX_fpu_std

include ../common.mk
