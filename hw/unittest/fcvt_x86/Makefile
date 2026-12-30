ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The widest float and the depth that a core of this width builds (VX_fpu_std.sv).
FLEN    ?= $(XLEN)
LATENCY ?= $(if $(filter 64,$(XLEN)),6,5)

PROJECT := fcvt_x86

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -DLATENCY=$(LATENCY) -DFLEN=$(FLEN) -O2 -mavx -mf16c

PARAMS := -GLATENCY=$(LATENCY) -GOUT_REG=1 -GFLEN=$(FLEN)

CONFIGS += -DSIMULATION

SRCS := $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/fpu -I$(SRC_DIR)
VL_FLAGS += -I$(ROOT_DIR)/hw

TOP := VX_fcvt_unit

include ../common.mk
