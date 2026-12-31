ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := noc_link

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

SRCS += $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/hash -I$(RTL_DIR)/noc -I$(SRC_DIR)

TOP := VX_noc_link_top

include ../common.mk
DESTDIR ?= .

# Links that must not elaborate, each with the reason it has to give.
REFUSE_1 := hold no packet
REFUSE_2 := must take whole core cycles
REFUSE_3 := not a power of two

.PHONY: refuse-1 refuse-2 refuse-3
refuse-1 refuse-2 refuse-3: refuse-%:
	! $(VERILATOR_PATH)/bin/verilator --lint-only $(filter-out --exe --cc,$(VL_FLAGS)) -GREFUSE=$* > refuse-$*.log 2>&1
	grep "$(REFUSE_$*)" refuse-$*.log

run: refuse-1 refuse-2 refuse-3
