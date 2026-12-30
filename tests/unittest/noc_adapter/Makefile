ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := noc_adapter

# SimX twin of the fence case of the adapter bench (hw/unittest/noc_adapter)
# against sim/simx/mem/noc_adapter.h; the links are those of the configuration.
SRC_DIR  := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
SIMX_SRC := $(VORTEX_HOME)/sim/simx

DEPS := $(SRC_DIR)/main.cpp $(SIMX_SRC)/types.h $(SIMX_SRC)/mem/noc_adapter.h $(SIMX_SRC)/mem/noc_link.h
DEPS += $(SW_COMMON_DIR)/packet_ref.h $(SW_COMMON_DIR)/link_ref.h

CXXFLAGS := -std=c++17 -Wall -Wextra -Wfatal-errors -Werror -O2 -DNDEBUG
CXXFLAGS += -I$(SIMX_SRC) -I$(SIMX_SRC)/mem -I$(SIM_COMMON_DIR) -I$(SW_COMMON_DIR)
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
