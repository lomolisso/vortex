ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# A copy for several blocks crosses SMs: the default device has one per block.
CONFIGS := $(or $(CONFIGS),-DVX_CFG_NUM_CORES=4 -DVX_CFG_L2_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_DXA_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_DXA_ENABLE)

PROJECT := dxa_copy_mcast

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp
HDRS := $(SRC_DIR)/common.h $(SW_COMMON_DIR)/mbar_ref.h

VX_SRCS := $(SRC_DIR)/kernel.cpp
VX_HDRS := $(SRC_DIR)/common.h $(VORTEX_HOME)/sw/kernel/include/vx_dxa.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_mbar.h $(VORTEX_HOME)/sw/kernel/include/vx_dlmem.h

OPTS ?= -M 0xF -s 4 -g 2

KERNEL_LIB := vortex2

include ../common.mk
