ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# FlashAttention-3 forward pass: RV64, 32 threads, clusters of 2, mbarriers, the DXA and the
# tensor unit with WGMMA in the H100 mode.
CONFIGS := $(if $(findstring -DVX_CFG_EXT_DLMEM_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_DLMEM_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_A_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_A_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_MBAR_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_MBAR_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_DXA_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_DXA_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_EXT_TCU_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_EXT_TCU_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_WGMMA_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_WGMMA_ENABLE)
CONFIGS := $(if $(findstring -DVX_CFG_TCU_H100_ENABLE,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DVX_CFG_TCU_H100_ENABLE)
# Both wgmma operands come from shared memory: keep common.mk's register-A default off.
CONFIGS := $(if $(findstring -DWGMMA_SS,$(CONFIGS)),$(CONFIGS),$(CONFIGS) -DWGMMA_SS)

PROJECT := fa3_fwd

SRC_DIR := $(VORTEX_HOME)/tests/regression/$(PROJECT)

APP_HDRS := $(SRC_DIR)/common.h

SRCS := $(SRC_DIR)/main.cpp
HDRS := $(APP_HDRS) $(SW_COMMON_DIR)/vx_cuda_fp.h $(SW_COMMON_DIR)/dxa_tmap.h $(SW_COMMON_DIR)/dxa_meta.h \
        $(VORTEX_HOME)/sw/runtime/include/vx_cuda_runtime.h $(VORTEX_HOME)/sw/runtime/include/vortex2.h \
        $(VORTEX_HOME)/sw/runtime/include/vortex.h $(VORTEX_HOME)/sw/runtime/include/dxa.h

VX_SRCS := $(SRC_DIR)/kernel.cpp
VX_HDRS := $(APP_HDRS) \
           $(SW_COMMON_DIR)/vx_cuda_fp.h $(SW_COMMON_DIR)/dxa_tmap.h $(SW_COMMON_DIR)/dxa_meta.h \
           $(SW_COMMON_DIR)/tensor_cfg.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_cuda.h $(VORTEX_HOME)/sw/kernel/include/vx_tensor.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_mbar.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_dxa.h $(VORTEX_HOME)/sw/kernel/include/vx_dlmem.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_cp_async.h $(VORTEX_HOME)/sw/kernel/include/vx_atomic.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_spawn2.h $(VORTEX_HOME)/sw/kernel/include/vx_intrinsics.h \
           $(VORTEX_HOME)/sw/kernel/include/vx_print.h $(VORTEX_HOME)/sw/kernel/include/vx_barrier.h


# vx_cuda.h builds the DXA operands in x30/x31 (t5/t6): the wgather that
# broadcasts them also writes the parked lanes' destination register.
VX_CFLAGS += $(VX_CUDA_FIXED_FLAGS)

# Barriers, shuffles and votes are inline asm. Unless every call is convergent,
# the compiler may copy one into both arms of a divergent branch, and a split
# warp then arrives twice in one barrier phase. CUDA compiles device code this way.
VX_CFLAGS += -fconvergent-functions

# vortex2 = the KMU kernel runtime, providing _start and __vx_cta_entry.
KERNEL_LIB := vortex2

include ../common.mk

# vxbin.py reads each __vx_kentry_* size as a decimal; readelf prints sizes of
# 100000 bytes or more in hex, and such an entry silently drops out of the
# binary. Fail the build instead.
kernel.vxbin: kentry_size.ok

kentry_size.ok: kernel.elf
	@readelf -s -W $< | awk '$$8 ~ /^__vx_kentry_/ { n++; \
	   if ($$3 !~ /^[0-9]+$$/ || $$3 + 0 >= 100000) { \
	     printf "kernel entry %s is %s bytes: vxbin.py drops entries of 100000 bytes or more\n", $$8, $$3; bad = 1 } \
	   else printf "kernel entry %s is %s bytes\n", $$8, $$3 } \
	   END { if (n == 0) { print "no __vx_kentry_ symbol in kernel.elf"; exit 1 } exit bad }'
	@touch $@

clean: clean-kentry
clean-kentry:
	rm -f kentry_size.ok
