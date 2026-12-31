ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# Several SMs share one last-level cache, so the default device has an L2.
CONFIGS := $(or $(CONFIGS),-DVX_CFG_L2_ENABLE)
# The global barrier only exists when a cluster holds more than one core
# (VX_bar_unit's USE_GBAR = VX_CFG_NUM_CORES > 1), so default to 2 cores
# unless the caller pinned a core count already.
# The level counts set the cores too, and do not go together with VX_CFG_NUM_CORES.
SHAPE_SET := $(filter -DVX_CFG_NUM_CORES=% -DVX_CFG_GPCS_PER_PARTITION=% -DVX_CFG_NUM_PARTITIONS=% -DVX_CFG_CPCS_PER_GPC=% -DVX_CFG_TPCS_PER_CPC=% -DVX_CFG_SMS_PER_TPC=%,$(CONFIGS))
CONFIGS := $(CONFIGS) $(if $(SHAPE_SET),,-DVX_CFG_NUM_CORES=2)

PROJECT := gbar_phase

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

SRCS := $(SRC_DIR)/main.cpp

VX_SRCS := $(SRC_DIR)/kernel.cpp

OPTS ?=

KERNEL_LIB := vortex2

include ../common.mk
