# DUT catalog for the Yosys/OpenSTA synthesis flow.
#
# The Yosys flow needs no per-DUT Makefile: hw/syn/yosys/Makefile already
# includes hw/syn/extensions.mk, which derives each extension's RTL_PKGS and
# include paths from the resolved XCONFIGS. A DUT is therefore just three
# values -- top module, extra include, defines -- forwarded to that flow.
#
# Tops are the same hw/unittest/*/VX_*_top.sv wrappers the Xilinx gate
# synthesizes, so both gates measure the same modules and a divergence between
# them is meaningful rather than an artefact of two DUT lists.

DUTS := cache core tcu gfx tex raster om rtu dxa vm tensor dlmem cta_gang dlmem_xlate dlmem_ep sm_sram noc_cpc noc_mp sm_l2_port l2_slice part_port vortex

UNITTEST_DIR ?= $(VORTEX_HOME)/hw/unittest

cache_TOP := VX_cache_top
cache_INC := -I$(UNITTEST_DIR)/cache
cache_CFG := -DVX_CFG_EXT_A_ENABLE

core_TOP := VX_core_top
core_INC := -I$(UNITTEST_DIR)/core
core_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_C_ENABLE -DVX_CFG_EXT_A_ENABLE

tcu_TOP := VX_tcu_unit_top
tcu_INC := -I$(UNITTEST_DIR)/tcu_unit
# EXT_F_DISABLE mirrors the Xilinx catalog: this DUT is the tensor datapath, and
# leaving the scalar FPU in inflates it without exercising the TCU.
tcu_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_TCU_ENABLE \
           -DVX_CFG_EXT_F_DISABLE \
           -DVX_CFG_TCU_TYPE_TFR -DVX_CFG_TCU_FP16_ENABLE -DVX_CFG_TCU_FP8_ENABLE \
           -DVX_CFG_TCU_INT8_ENABLE -DVX_CFG_TCU_INT4_ENABLE -DVX_CFG_TCU_TF32_ENABLE

gfx_TOP := VX_gfx_top
gfx_INC := -I$(UNITTEST_DIR)/gfx
gfx_CFG := -DVX_CFG_EXT_TEX_ENABLE -DVX_CFG_EXT_RTU_ENABLE -DVX_CFG_EXT_RASTER_ENABLE \
           -DVX_CFG_EXT_OM_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_RASTER_EARLYZ_ENABLE \
           -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_NUM_CORES=2 \
           -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_DRAM_CHANNELS=1 \
           -DVX_CFG_L2_ENABLE -DVX_CFG_L2_SIZE=262144

tex_TOP := VX_tex_core_top
tex_INC := -I$(UNITTEST_DIR)/tex_core
tex_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_TEX_ENABLE

raster_TOP := VX_raster_core_top
raster_INC := -I$(UNITTEST_DIR)/raster_core
raster_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_RASTER_ENABLE

om_TOP := VX_om_core_top
om_INC := -I$(UNITTEST_DIR)/om_core
om_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_OM_ENABLE

rtu_TOP := VX_rtu_core_top
rtu_INC := -I$(UNITTEST_DIR)/rtu_core
rtu_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_RTU_ENABLE

dxa_TOP := VX_dxa_core_top
dxa_INC := -I$(UNITTEST_DIR)/dxa_core
dxa_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_DXA_ENABLE

vm_TOP := VX_vm_top
vm_INC := -I$(UNITTEST_DIR)/vm
# Mirrors hw/syn/xilinx/dut/catalog.mk's vm_CFG. L2_ENABLE is load-bearing, not
# decoration: VX_vm_top instantiates the L2 as
# `VX_cache_wrap #(.PASSTHRU(!`VX_CFG_L2_ENABLED))`, and VX_cache_wrap guards its
# whole cache body behind `if (PASSTHRU == 0)`. Without it the L2 the DUT exists
# to load the PTW and the L1 mem ports against degenerates to a bypass -- no
# tags, no data arrays -- and CACHE_SIZE is handed to a module that discards it.
vm_CFG := -DVX_CFG_VM_ENABLE -DVX_CFG_EXT_A_ENABLE -DVX_CFG_NUM_CORES=2 \
          -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 \
          -DVX_CFG_DRAM_CHANNELS=1 -DVX_CFG_L2_ENABLE \
          -DVX_CFG_L2_SIZE=262144 -DVX_CFG_DCACHE_LATENCY=3

tensor_TOP := VX_tensor_top
tensor_INC := -I$(UNITTEST_DIR)/tensor
tensor_CFG := -DVX_CFG_NUM_THREADS=16 -DVX_CFG_NUM_WARPS=16 -DVX_CFG_EXT_TCU_ENABLE \
              -DVX_CFG_EXT_DXA_ENABLE \
              -DVX_CFG_EXT_A_ENABLE -DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2 \
              -DVX_CFG_DRAM_CHANNELS=1 -DVX_CFG_L2_ENABLE -DVX_CFG_L2_SIZE=262144

# One cluster's DLMEM network: 4 socket switches of 2 cores plus the cluster
# crossbar, at the top's default 160-bit (request-sized) packet. DLMEM is RV64
# only, so synthesize it from an XLEN=64 build tree.
dlmem_TOP := VX_dlmem_noc_top
dlmem_INC := -I$(VORTEX_HOME)/hw/rtl/dlmem -I$(UNITTEST_DIR)/dlmem_noc
dlmem_CFG := -DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2

# One hardware cluster's gang admission unit: 4 sockets of 2 cores, 8 warps each.
cta_gang_TOP := VX_cta_gang_top
cta_gang_INC := -I$(VORTEX_HOME)/hw/rtl/dlmem -I$(UNITTEST_DIR)/cta_gang
cta_gang_CFG := -DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 -DVX_CFG_NUM_WARPS=8

# One core's peer table and aperture translation, at the largest window
# (8-block clusters over 256 KB local memories) and 16 CTA slots.
dlmem_xlate_TOP := VX_dlmem_xlate_top
dlmem_xlate_INC := -I$(VORTEX_HOME)/hw/rtl/dlmem -I$(UNITTEST_DIR)/dlmem_xlate
dlmem_xlate_CFG := -DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2 \
                   -DVX_CFG_NUM_WARPS=16 -DVX_CFG_LMEM_LOG_SIZE=18

# Every core's network endpoints (egress, ingress, store tracker) of one
# 8-core cluster, with the request and response networks between them.
dlmem_ep_TOP := VX_dlmem_ep_top
dlmem_ep_INC := -I$(VORTEX_HOME)/hw/rtl/dlmem -I$(UNITTEST_DIR)/dlmem_ep -I$(UNITTEST_DIR)/dlmem_noc
dlmem_ep_CFG := -DVX_CFG_EXT_A_ENABLE -DVX_CFG_NUM_CORES=8 -DVX_CFG_SOCKET_SIZE=2

# One SM's unified L1 / shared-memory array with the L1 tags, slots and MSHR.
sm_sram_TOP := VX_sm_sram_top
sm_sram_INC := -I$(UNITTEST_DIR)/sm_sram
sm_sram_CFG := -DVX_CFG_NUM_THREADS=32 -DVX_CFG_EXT_A_ENABLE

# The crossbars of one CPC and of one memory partition, of a GPU with 128 SMs and
# 128 slices in two partitions.
NOC_SYN_INC := -I$(UNITTEST_DIR)/noc_xbar_syn -I$(VORTEX_HOME)/hw/rtl/noc
NOC_SYN_CFG := -DVX_CFG_NUM_THREADS=32 -DVX_CFG_EXT_A_ENABLE \
               -DVX_CFG_NUM_PARTITIONS=2 -DVX_CFG_GPCS_PER_PARTITION=4 -DVX_CFG_CPCS_PER_GPC=4 \
               -DVX_CFG_TPCS_PER_CPC=2 -DVX_CFG_SMS_PER_TPC=2 -DVX_CFG_L2_BLOCKS_PER_PARTITION=2 -DVX_CFG_MPS_PER_L2_BLOCK=4 \
               -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_SLICES_PER_LTC=4
noc_cpc_TOP := VX_noc_cpc_top
noc_cpc_INC := $(NOC_SYN_INC)
noc_cpc_CFG := $(NOC_SYN_CFG)
noc_mp_TOP := VX_noc_mp_top
noc_mp_INC := $(NOC_SYN_INC)
noc_mp_CFG := $(NOC_SYN_CFG)

# One SM's port to the L2, of the same GPU: its L1, the copy engine and the caches
# that the SMs of a TPC share.
sm_l2_port_TOP := VX_sm_l2_port_top
sm_l2_port_INC := -I$(UNITTEST_DIR)/sm_l2_port -I$(VORTEX_HOME)/hw/rtl/noc -I$(VORTEX_HOME)/hw/rtl/l2
sm_l2_port_CFG = $(l2_slice_CFG) -DVX_CFG_NOC_ADAPTER_ENABLE

# One slice of the L2, of a GPU with two partitions of 16 SMs and 16 slices.
l2_slice_TOP := VX_l2_slice
l2_slice_INC := -I$(VORTEX_HOME)/hw/rtl/noc -I$(VORTEX_HOME)/hw/rtl/hash -I$(VORTEX_HOME)/hw/rtl/l2
l2_slice_CFG := -DVX_CFG_NUM_THREADS=32 \
                -DVX_CFG_NUM_PARTITIONS=2 -DVX_CFG_GPCS_PER_PARTITION=2 -DVX_CFG_CPCS_PER_GPC=2 \
                -DVX_CFG_TPCS_PER_CPC=2 -DVX_CFG_SMS_PER_TPC=2 -DVX_CFG_MPS_PER_L2_BLOCK=2 \
                -DVX_CFG_LTCS_PER_MP=2 -DVX_CFG_SLICES_PER_LTC=4 \
                -DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_FPAMO_ENABLE

# One slice's ends of the links between those partitions.
part_port_TOP := VX_part_port
part_port_INC := -I$(VORTEX_HOME)/hw/rtl/noc
part_port_CFG := $(l2_slice_CFG)

# The whole GPU. Hours-long; nightly only, never a PR gate.
vortex_TOP := Vortex
vortex_INC :=
vortex_CFG :=
