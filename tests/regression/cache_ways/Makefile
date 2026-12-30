ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := cache_ways

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?=

KERNEL_LIB := vortex2

# The program measures the shared last-level cache, so the default device has one.
CONFIGS := $(or $(CONFIGS),-DVX_CFG_L2_ENABLE)

include ../common.mk
