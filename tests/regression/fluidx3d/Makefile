ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# The grid is a constant of the kernel, as in FluidX3D. 64^3 cells of fp32 are
# 19 MB. config.stamp records the flags, so a new grid rebuilds the app.

LBM_NX ?= 64
LBM_NY ?= 64
LBM_NZ ?= 64
LBM_FLAGS := -DLBM_NX=$(LBM_NX) -DLBM_NY=$(LBM_NY) -DLBM_NZ=$(LBM_NZ)

PROJECT := fluidx3d

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

KERNEL_HDRS := $(SRC_DIR)/common.h

SRCS := $(SRC_DIR)/main.cpp
HDRS := $(SRC_DIR)/common.h $(SW_COMMON_DIR)/vx_cuda_fp.h $(SW_COMMON_DIR)/dxa_tmap.h $(SW_COMMON_DIR)/dxa_meta.h \
        $(VORTEX_HOME)/sw/runtime/include/vx_cuda_runtime.h $(VORTEX_HOME)/sw/runtime/include/vortex2.h \
        $(VORTEX_HOME)/sw/runtime/include/vortex.h $(VORTEX_HOME)/sw/runtime/include/dxa.h

VX_SRCS := $(SRC_DIR)/kernel.cpp
VX_HDRS := $(KERNEL_HDRS) $(SW_COMMON_DIR)/vx_cuda_fp.h $(SW_COMMON_DIR)/dxa_tmap.h $(SW_COMMON_DIR)/dxa_meta.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_cuda.h $(VORTEX_HOME)/sw/kernel/include/vx_mbar.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_dxa.h $(VORTEX_HOME)/sw/kernel/include/vx_dlmem.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_cp_async.h $(VORTEX_HOME)/sw/kernel/include/vx_atomic.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_spawn2.h $(VORTEX_HOME)/sw/kernel/include/vx_intrinsics.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_print.h $(VORTEX_HOME)/sw/kernel/include/vx_barrier.h

# vx_cuda.h builds the DXA operands in x30/x31 (t5/t6): the wgather that
# broadcasts them also writes the parked lanes' destination register.
VX_CFLAGS += $(VX_CUDA_FIXED_FLAGS)

# Barriers, shuffles and votes are inline asm. Unless every call is convergent,
# the compiler may copy one into both arms of a divergent branch (seen: a
# cluster.sync between two `if (threadIdx.x < n)` blocks), and a split warp then
# arrives twice in one barrier phase. CUDA compiles device code this way.
VX_CFLAGS += -fconvergent-functions

# vortex2 = the KMU kernel runtime, providing _start and __vx_cta_entry.
KERNEL_LIB := vortex2

VX_CFLAGS += $(LBM_FLAGS)
CXXFLAGS += $(LBM_FLAGS)

include ../common.mk
