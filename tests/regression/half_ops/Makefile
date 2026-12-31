ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := half_ops

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp
VX_HDRS := $(SRC_DIR)/common.h $(SW_COMMON_DIR)/vx_cuda_fp.h $(VORTEX_HOME)/sw/kernel/include/vx_intrinsics.h

KERNEL_LIB := vortex2

# The reference rounds with the host's own conversion instruction.
CXXFLAGS += -mavx -mf16c

include ../common.mk
