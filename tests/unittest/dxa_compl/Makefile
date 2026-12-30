ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := dxa_compl

SIMX_DIR := $(ROOT_DIR)/sim/simx
DESTDIR  := $(SIMX_DIR)/dxa_compl

# The unit with mbarriers at the default shape and with 8 warps. Each builds in
# its own directory, so they do not rebuild each other.
CASES := base warps8
COMPL_CONFIGS := -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_A_ENABLE
base_CONFIGS   := $(COMPL_CONFIGS)
warps8_CONFIGS := $(COMPL_CONFIGS) -DVX_CFG_NUM_WARPS=8

case_args = CONFIGS="$(CONFIGS) $($(1)_CONFIGS)" DESTDIR=$(DESTDIR)/$(1)

.PHONY: all run clean

all:
	$(foreach c,$(CASES),$(MAKE) -C $(SIMX_DIR) $(DESTDIR)/$(c)/dxa_compl_test $(call case_args,$(c)) &&) true

run:
	$(foreach c,$(CASES),$(MAKE) -C $(SIMX_DIR) test-dxa-compl $(call case_args,$(c)) DXA_COMPL_OPTS="$(OPTS)" &&) true

clean:
	rm -rf $(DESTDIR)
