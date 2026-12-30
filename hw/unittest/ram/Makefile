ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The memory wrapper VX_ram and the deep queue on it, on three backends:
#   sim          behavioural model
#   provisional  macros of the table, views of hw/syn/sram/sramgen.py
#   asap7        macros of the table, generated ones from ASAP7_VIEWS, else stand-ins with their pins
# `make run` does all three, the refusals and a dry run of the synthesis scripts; BACKEND=<one> does one.
BACKENDS := sim provisional asap7
ASAP7_VIEWS ?=

PROJECT := ram

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)
RAM_TABLE := python3 $(VORTEX_HOME)/hw/syn/sram/ram_table.py

ifdef BACKEND

DESTDIR := $(BACKEND)
CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
SRCS += $(SRC_DIR)/main.cpp
DBG_TRACE_FLAGS :=
RTL_PKGS :=
RTL_INCLUDE := -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(SRC_DIR)
VL_DIR := obj_$(BACKEND)
VL_FLAGS :=

ifneq ($(BACKEND),sim)
MACROS := $(CURDIR)/$(BACKEND)/macros
MADE := $(shell mkdir -p $(MACROS) && $(if $(filter asap7,$(BACKEND)),$(if $(ASAP7_VIEWS),cp $(ASAP7_VIEWS)/*.v $(MACROS) &&)) \
	$(RAM_TABLE) gen --backend $(BACKEND) --out $(MACROS) --views $(MACROS) $(SRC_DIR)/shapes.tsv >&2 && echo ok)
ifneq ($(MADE),ok)
$(error no macros for backend $(BACKEND))
endif
RTL_INCLUDE += -I$(MACROS)
# the generators' models are not ours to lint
VL_FLAGS += -DASIC $(SRC_DIR)/macros.vlt
endif

TOP := ram_bench

include ../common.mk

else

all run:
	set -e; for b in $(BACKENDS); do mkdir -p $$b; $(MAKE) BACKEND=$$b $@; done
	VERILATOR=$(VERILATOR_PATH)/bin/verilator RTL_DIR=$(RTL_DIR) $(SRC_DIR)/refusals.sh $(CURDIR)/refusals
	VERILATOR=$(VERILATOR_PATH)/bin/verilator RTL_DIR=$(RTL_DIR) $(SRC_DIR)/queue_walk.sh $(CURDIR)/queue_walk
	VERILATOR=$(VERILATOR_PATH)/bin/verilator RTL_DIR=$(RTL_DIR) $(SRC_DIR)/stats.sh $(CURDIR)/stats
	$(SRC_DIR)/synth_scripts.sh $(ROOT_DIR)/hw/syn $(VORTEX_HOME) $(CURDIR)/synth_scripts $(TOOLDIR)/sta/bin/sta $(TOOLDIR)/yosys/bin/yosys $(TOOLDIR)/sv2v/bin/sv2v

clean:
	rm -rf $(BACKENDS) $(addprefix obj_,$(BACKENDS)) refusals queue_walk stats synth_scripts

endif
