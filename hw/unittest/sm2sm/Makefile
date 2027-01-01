ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := sm2sm

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

SRCS += $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/noc/VX_noc_pkg.sv $(RTL_DIR)/noc/VX_sm2sm_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/noc -I$(RTL_DIR)/hash -I$(SRC_DIR)

TOP := VX_sm2sm_top

include ../common.mk
DESTDIR ?= .

# Rates of the golden network alone, one line per case of rates.txt.
.PHONY: rates
rates: $(SRC_DIR)/rates.cpp $(SW_COMMON_DIR)/sm2sm_ref.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I$(SW_COMMON_DIR) $< -o rates
	xargs -P $(THREADS) -d '\n' -I{} sh -c './rates {}' < $(SRC_DIR)/rates.txt
