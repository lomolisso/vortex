ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# Needs the H100 SM path, clusters, the copy engine and atomics.

PROJECT := traffic

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_HDRS := $(SRC_DIR)/common.h $(VORTEX_HOME)/sw/kernel/include/vx_dlmem.h
HDRS    := $(SRC_DIR)/common.h

OPTS ?=

KERNEL_LIB := vortex2

include ../common.mk
