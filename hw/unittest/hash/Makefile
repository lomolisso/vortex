ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# One pair of home and slice functions per build, each in its own folder: run-all takes all
# pairs, and run-bad proves that a function which gives two lines one place is refused.
HOME_KIND ?= 1
SLICE_KIND ?= 1
BAD ?=
HOME_KINDS := 0 1 2
SLICE_KINDS := 0 1 2

NAME := h$(HOME_KIND)s$(SLICE_KIND)$(if $(BAD),bad)
PROJECT := hash_$(NAME)
VL_DIR := obj_$(NAME)

RTL_DIR := $(VORTEX_HOME)/hw/rtl

SRC_DIR := $(VORTEX_HOME)/hw/unittest/hash
GOLDEN_DIR := $(VORTEX_HOME)/hw/hash_golden

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')
config_value = $(patsubst -D$(1)=%,%,$(filter -D$(1)=%,$(XCONFIGS)))

CXXFLAGS := -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw $(XCONFIGS)
CXXFLAGS += -DHASH_HOME=$(HOME_KIND) -DHASH_SLICE=$(SLICE_KIND)

SRCS := $(SRC_DIR)/main.cpp

RTL_INCLUDE := $(if $(BAD),-I$(SRC_DIR)/bad) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/hash -I$(SRC_DIR)

PARAMS := -GHOME_KIND=$(HOME_KIND) -GSLICE_KIND=$(SLICE_KIND)

TOP := VX_hash_top

OPTS := vectors.txt

include ../common.mk

run: vectors.txt

vectors.txt: $(wildcard $(GOLDEN_DIR)/*.py) $(VORTEX_HOME)/VX_config.toml
	python3 -B $(GOLDEN_DIR)/address_hash.py --seed $(call config_value,VX_CFG_HASH_SEED) --granule $(call config_value,VX_CFG_HASH_GRANULE) > $@.new
	mv $@.new $@

# The bench must refuse the function for the shared place, not fail for another reason.
run-bad: vectors.txt
	$(MAKE) all BAD=1 HOME_KIND=0 SLICE_KIND=1
	./hash_h0s1bad vectors.txt > bad.log; test $$? -eq 2
	grep "^REFUSED: .* one place" bad.log

run-all: vectors.txt
	$(foreach h,$(HOME_KINDS),$(foreach s,$(SLICE_KINDS),$(MAKE) run HOME_KIND=$(h) SLICE_KIND=$(s) &&)) $(MAKE) run-bad

clean: clean-all
clean-all:
	rm -rf obj_h* hash_h* vectors.txt vectors.txt.new bad.log

.PHONY: run-bad run-all clean-all
