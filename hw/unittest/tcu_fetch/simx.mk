# The build SimX's fetch engine needs, for both benches: the shape of a tensor
# SM with two warpgroups, and the simulator's include paths.
CONFIGS += -DVX_CFG_NUM_WARPS=8 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_LMEM_LOG_SIZE=18 \
	-DVX_CFG_EXT_A_ENABLE -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_TCU_ENABLE \
	-DVX_CFG_TCU_FP8_ENABLE

SIMX_SRC := $(VORTEX_HOME)/sim/simx
SIMX_INC := -I$(VORTEX_HOME)/hw/unittest/tcu_fetch -I$(SIMX_SRC) -I$(SIMX_SRC)/dxa -I$(SIMX_SRC)/mem -I$(SIMX_SRC)/amo -I$(SIMX_SRC)/tcu \
	-I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(THIRD_PARTY_DIR) \
	-I$(THIRD_PARTY_DIR)/softfloat/source/include
