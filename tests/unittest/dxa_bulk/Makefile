ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := dxa_bulk

SIMX_DIR := $(ROOT_DIR)/sim/simx
DESTDIR  := $(SIMX_DIR)/dxa_bulk

# The engine with mbarriers at the default shape and with 8 warps. Each builds
# in its own directory, so they do not rebuild each other.
CASES := base warps8
BULK_CONFIGS := -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_A_ENABLE
base_CONFIGS   := $(BULK_CONFIGS)
warps8_CONFIGS := $(BULK_CONFIGS) -DVX_CFG_NUM_WARPS=8

case_args = CONFIGS="$(CONFIGS) $($(1)_CONFIGS)" DESTDIR=$(DESTDIR)/$(1)

.PHONY: all run clean

all:
	$(foreach c,$(CASES),$(MAKE) -C $(SIMX_DIR) $(DESTDIR)/$(c)/dxa_bulk_test $(call case_args,$(c)) &&) true

run:
	$(foreach c,$(CASES),$(MAKE) -C $(SIMX_DIR) test-dxa-bulk $(call case_args,$(c)) DXA_BULK_OPTS="$(OPTS)" &&) true

clean:
	rm -rf $(DESTDIR)
