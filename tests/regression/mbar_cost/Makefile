ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := mbar_cost

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

VX_HDRS := $(SRC_DIR)/common.h $(VORTEX_HOME)/sw/common/smem_bank_ref.h $(VORTEX_HOME)/sw/common/sm_sram_sub.h
HDRS    := $(SRC_DIR)/common.h $(VORTEX_HOME)/sw/common/smem_bank_ref.h $(VORTEX_HOME)/sw/common/sm_sram_sub.h

OPTS ?=

KERNEL_LIB := vortex2

include ../common.mk
