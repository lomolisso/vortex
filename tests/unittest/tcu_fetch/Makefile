ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := tcu_fetch

SRC_DIR := $(VORTEX_HOME)/tests/unittest/$(PROJECT)

include $(VORTEX_HOME)/hw/unittest/tcu_fetch/simx.mk

CXXFLAGS := -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(SIMX_INC)

SRCS := $(SRC_DIR)/main.cpp

include ../common.mk
