ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk


PROJECT := fpu_rand

RTL_DIR := $(VORTEX_HOME)/hw/rtl
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR)
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include



LANES ?= 1
FPU ?= STD
PARAMS := -GNUM_LANES=$(LANES) -GTAG_WIDTH=6 -GOUT_BUF=3
override CONFIGS += -DVX_CFG_FPU_TYPE_$(FPU)
CXXFLAGS += -DLANES=$(LANES)

override CONFIGS += -DSIMULATION


SRCS += $(SW_COMMON_DIR)/softfloat_ext.cpp
SRCS += $(SW_COMMON_DIR)/rvfloats.cpp
SRCS += $(SRC_DIR)/main.cpp

RTL_PKGS += $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/fpu/VX_fpu_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(RTL_DIR) -I$(RTL_DIR)/libs
RTL_INCLUDE += -I$(RTL_DIR)/fpu -I$(SRC_DIR)

# Generated headers (VX_config.vh, VX_types.vh) live in the build tree; add them
# as an include-search path only, not a source-discovery root, so the recursive
# RTL find never descends into hw/syn build artifacts.
VL_FLAGS += -I$(ROOT_DIR)/hw

TOP := VX_fpu_$(shell echo $(FPU) | tr A-Z a-z)

include ../common.mk

# one rule for both units: the model class name follows the top module
CXXFLAGS += -DVTOP=V$(TOP)
