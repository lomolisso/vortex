ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := noc_xbar

# SimX twin of the partition network bench (hw/unittest/noc_xbar): the same
# shapes and traffic (xbar_cases.h) against sim/simx/mem/noc_xbar.h.
SRC_DIR  := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
SIMX_SRC := $(VORTEX_HOME)/sim/simx

DEPS := $(SRC_DIR)/main.cpp $(VORTEX_HOME)/hw/unittest/$(PROJECT)/xbar_cases.h
DEPS += $(VORTEX_HOME)/hw/unittest/$(PROJECT)/xbar_shape.h $(SIMX_SRC)/mem/noc_link.h $(SW_COMMON_DIR)/xbar_ref.h
DEPS += $(SIMX_SRC)/mem/noc_xbar.h $(SW_COMMON_DIR)/link_ref.h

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
