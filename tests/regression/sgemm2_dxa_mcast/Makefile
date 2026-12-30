ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# A copy for several blocks crosses SMs: the default device has one per block.
CONFIGS := $(or $(CONFIGS),-DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_DXA_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_DXA_ENABLE)

PROJECT := sgemm2_dxa_mcast

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp
VX_HDRS := $(SRC_DIR)/common.h $(VORTEX_HOME)/sw/kernel/include/vx_dxa.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_mbar.h $(VORTEX_HOME)/sw/kernel/include/vx_dlmem.h

OPTS ?= -n16 -t4 -s 4

KERNEL_LIB := vortex2

include ../common.mk
