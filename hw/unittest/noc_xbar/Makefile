ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := noc_xbar

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi

SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw

SRCS += $(SRC_DIR)/main.cpp

DBG_TRACE_FLAGS :=

RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/noc/VX_noc_sw_pkg.sv

RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/noc -I$(SRC_DIR)

TOP := VX_noc_xbar_top

SHAPE := xbar_shape.vh
RTL_INCLUDE += -I$(CURDIR)

include ../common.mk
DESTDIR ?= .

# One list of shape macros for both languages.
$(SHAPE): $(SRC_DIR)/xbar_shape.h
	sed -E 's/\bXB_/`XB_/g; s/^#(ifndef|define) `/`\1 /; s/^#endif/`endif/; /^#pragma/d' $< > $@

$(DESTDIR)/$(PROJECT): $(SHAPE) $(SRC_DIR)/xbar_cases.h $(SW_COMMON_DIR)/xbar_ref.h $(SW_COMMON_DIR)/link_ref.h

# Replaces the rule of common.mk. With 64 SMs and the whole payload Verilator needs
# up to 57 GB, and with --build it keeps them while the C++ compiler runs. Output
# groups would join the split files into -j big ones, half an hour each at 64 SMs.
$(DESTDIR)/$(PROJECT): $(SRCS) $(RTL_SRCS)
	$(VL_BUILD_ENV) $(VERILATOR_PATH)/bin/verilator --output-groups 0 $(VL_FLAGS) $(SRCS) -CFLAGS '$(CXXFLAGS)' -LDFLAGS '$(LDFLAGS)' -MMD -o ../$@
	$(VL_BUILD_ENV) $(MAKE) -C obj_dir -f V$(TOP).mk -j $(THREADS) OPT_FAST=-O1 OPT_SLOW=-O0 OPT_GLOBAL=-O2

clean: clean-shape
clean-shape:
	rm -f $(SHAPE)
.PHONY: clean-shape
