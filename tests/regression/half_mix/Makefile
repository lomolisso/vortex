ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := half_mix

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

KERNEL_LIB := vortex2

# The reference is the host's own conversion instructions.
CXXFLAGS += -I$(VORTEX_HOME)/hw/unittest/common -mavx -mf16c

include ../common.mk
