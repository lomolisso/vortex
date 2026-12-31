ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := relaunch_dirty

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?=

KERNEL_LIB := vortex2

# The host reads back what a write-back last-level cache still held at the end of a launch.
CONFIGS := $(or $(CONFIGS),-DVX_CFG_L2_ENABLE)

include ../common.mk
