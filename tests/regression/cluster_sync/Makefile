ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# Global atomics run in the shared cache, so the default device has one.
CONFIGS := $(or $(CONFIGS),-DVX_CFG_L2_ENABLE)

# The cluster barrier exists only on a DLMEM device.

PROJECT := cluster_sync

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp
HDRS := $(SRC_DIR)/common.h

VX_SRCS := $(SRC_DIR)/kernel.cpp
VX_HDRS := $(SRC_DIR)/common.h $(VORTEX_HOME)/sw/kernel/include/vx_dlmem.h

# vortex2 = the KMU kernel runtime, providing _start and __vx_cta_entry.
KERNEL_LIB := vortex2

include ../common.mk
