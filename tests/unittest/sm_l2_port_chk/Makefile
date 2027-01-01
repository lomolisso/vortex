ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := sm_l2_port_chk

# SimX's SM port to the L2 seen from outside: the checks and the cases of
# hw/unittest/sm_l2_port_chk/port_chk.h against sim/simx/mem/sm_l2_port.h.
SRC_DIR  := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
SIMX_SRC := $(VORTEX_HOME)/sim/simx

DEPS := $(SRC_DIR)/main.cpp $(VORTEX_HOME)/hw/unittest/$(PROJECT)/port_chk.h
DEPS += $(SIMX_SRC)/mem/sm_l2_port.h $(SIMX_SRC)/mem/sm_port.h $(SIMX_SRC)/mem/noc_adapter.h
DEPS += $(SW_COMMON_DIR)/sm_l2_port_ref.h $(SW_COMMON_DIR)/packet_ref.h

CXXFLAGS := -std=c++17 -Wall -Wextra -Wfatal-errors -Werror -O2 -DVX_DBG_DEBUG_LEVEL=0
CXXFLAGS += -I$(SIMX_SRC) -I$(SIMX_SRC)/mem -I$(SIM_COMMON_DIR) -I$(SW_COMMON_DIR) -I$(VORTEX_HOME)/hw/unittest/$(PROJECT)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(THIRD_PARTY_DIR)
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(CONFIGS)

.PHONY: all run clean

all: $(PROJECT)

$(PROJECT): $(DEPS)
	$(CXX) $(CXXFLAGS) $(SRC_DIR)/main.cpp -o $@

run: $(PROJECT)
	./$(PROJECT) $(OPTS)

clean:
	rm -rf $(PROJECT)
