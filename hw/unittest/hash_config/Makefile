ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The place of a line and its inverse for one configuration, through its checks and with its own
# address width: run-all takes several, one folder each. A configuration that the checks accept
# must work.
NAME ?= default
PROJECT := hash_config_$(NAME)
VL_DIR := obj_$(NAME)

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/hash_config

XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')
ifeq ($(XCONFIGS),)
$(error the configuration is refused: $(CONFIGS) XLEN=$(XLEN))
endif

CXXFLAGS := -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw $(XCONFIGS)
SRCS := $(SRC_DIR)/main.cpp
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/hash -I$(SRC_DIR)
PARAMS := $(XCONFIGS)
TOP := VX_hash_config_top

include ../common.mk

# The p cases are the memory trees of the studied shapes (4, 16, 32 and 128 SMs), the last one with
# the largest granule it takes.
# name:partitions:MPs:LTCs per MP:slices per LTC:home:slice:seed:granule
CASES := a:2:1:2:2:1:1:499:4096 b:2:1:2:2:2:2:499:4096 c:2:1:2:4:1:2:77:128 d:2:1:2:2:2:1:499:4096 \
         e:8:4:2:2:1:1:7:65536 f:4:2:2:2:1:0:3:2097152 g:4:4:2:4:0:1:12:4096 h:8:1:2:2:1:0:499:1073741824 \
         p4:2:1:1:2:1:1:499:4096 p16:1:2:4:2:2:2:499:4096 p32:2:2:4:2:2:2:499:4096 p128:2:8:4:2:2:2:499:4096 \
         p128g:2:8:4:2:1:1:499:1073741824

define case_run
set -e; $(foreach c,$(CASES),set -- $(subst :, ,$(c)); $(MAKE) run NAME=$$1 \
  CONFIGS="-DVX_CFG_NUM_PARTITIONS=$$2 -DVX_CFG_MPS_PER_L2_BLOCK=$$3 -DVX_CFG_LTCS_PER_MP=$$4 -DVX_CFG_SLICES_PER_LTC=$$5 -DVX_CFG_HASH_HOME=$$6 -DVX_CFG_HASH_SLICE=$$7 -DVX_CFG_HASH_SEED=$$8 -DVX_CFG_HASH_GRANULE=$$9";)
endef

run-all: run-refused
	$(case_run)

# Block sizes that must be refused, by the check of the setting and not for another reason: from
# 2 GB on the size leaves the 32-bit integers that SimX and synthesis keep it in.
REFUSED := 64 6000 2147483648 4294967296
run-refused:
	set -e; for g in $(REFUSED); do \
	  if python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml \
	    --cflags="-DVX_CFG_HASH_GRANULE=$$g -DVX_CFG_XLEN=$(XLEN)" > refused.log 2>&1; then \
	    echo "FAILED: a block of $$g bytes is accepted"; exit 1; fi; \
	  grep "VX_CFG_HASH_GRANULE must be" refused.log; done

.PHONY: run-all run-refused
