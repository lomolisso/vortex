ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := sm2sm

# SimX twin of the network bench (hw/unittest/sm2sm): the same stimulus
# (sm2sm_cases.h) against sim/simx/mem/sm2sm.h, for the network CONFIGS describes.
SRC_DIR  := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
SIMX_SRC := $(VORTEX_HOME)/sim/simx

DEPS := $(SRC_DIR)/main.cpp $(VORTEX_HOME)/hw/unittest/$(PROJECT)/sm2sm_cases.h
DEPS += $(SIMX_SRC)/mem/sm2sm.h $(SIMX_SRC)/mem/noc_link.h
DEPS += $(addprefix $(SW_COMMON_DIR)/,sm2sm_ref.h vx_hash.h xbar_ref.h link_ref.h vx_hier.h)

CXXFLAGS := -std=c++17 -Wall -Wextra -Wfatal-errors -Werror -O2
CXXFLAGS += -I$(SIMX_SRC) -I$(SIM_COMMON_DIR) -I$(SW_COMMON_DIR) -I$(VORTEX_HOME)/hw/unittest/$(PROJECT)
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
