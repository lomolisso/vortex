ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# Black-box check of the partition's switches (VX_cpc_noc, VX_mp_noc) and lanes,
# with a scoreboard of its own: nothing here includes xbar_ref.h. The compute
# levels are all there, so the numbering of SMs is checked too.
PROJECT := noc_xbar_chk

RTL_DIR := $(VORTEX_HOME)/hw/rtl
DPI_DIR := $(VORTEX_HOME)/hw/dpi
SRC_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)

GPCS   ?= 1
CPCS   ?= 4
TPCS   ?= 2
SMS    ?= 2
MPS    ?= 2
SLICES ?= 8
LANES  ?= 4
BLOCKS ?= 2
CPC_DEPTH ?= 64
CPC_SRAM  ?= 0
MP_DEPTH  ?= 64
MP_SRAM   ?= 1
RPL_DEPTH ?= 16
EGR_DEPTH ?= 16
ST_SM  ?= 0
ST     ?= 3
ST_SL  ?= 0
SER    ?= 1
DIV    ?= 1
MUL    ?= 1
# 0: a queue per lane at the CPC, and no share rule
SQ     ?= 1
SHAPE := $(foreach v,GPCS CPCS TPCS SMS MPS SLICES LANES BLOCKS CPC_DEPTH CPC_SRAM MP_DEPTH MP_SRAM RPL_DEPTH EGR_DEPTH ST_SM ST ST_SL SER DIV MUL SQ,-DCK_$(v)=$($(v)))

CXXFLAGS := -I$(SRC_DIR) -I$(VORTEX_HOME)/hw/unittest/common -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw $(SHAPE)
SRCS += $(SRC_DIR)/main.cpp
VL_FLAGS += $(SHAPE)

DBG_TRACE_FLAGS :=
RTL_PKGS := $(RTL_DIR)/VX_gpu_pkg.sv $(RTL_DIR)/noc/VX_noc_sw_pkg.sv
RTL_INCLUDE := -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(RTL_DIR) -I$(DPI_DIR) -I$(RTL_DIR)/libs -I$(RTL_DIR)/noc -I$(SRC_DIR)
TOP := VX_noc_xbar_chk_top

include ../common.mk
