ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := part_link

SRC_DIR   := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
BENCH_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)
SLICE_DIR := $(VORTEX_HOME)/hw/unittest/l2_slice
SIMX_SRC  := $(VORTEX_HOME)/sim/simx
SOFTFLOAT := $(THIRD_PARTY_DIR)/softfloat

SRCS := $(SRC_DIR)/main.cpp $(SIMX_SRC)/mem/l2_slice.cpp
DEPS := $(SRCS) $(SIMX_SRC)/mem/l2_slice.h $(SIMX_SRC)/mem/l2_decide.h $(SIMX_SRC)/mem/part_link.h
DEPS += $(BENCH_DIR)/part_bench.h $(BENCH_DIR)/part_cases.h $(BENCH_DIR)/part_blackbox.h $(SLICE_DIR)/l2_bench.h $(SLICE_DIR)/l2_cases.h
DEPS += $(addprefix $(SW_COMMON_DIR)/,l2_ports.h l2_ref.h l2_set.h link_ref.h packet_ref.h)

CXXFLAGS := -std=c++17 -Wall -Wextra -Wfatal-errors -Werror -O2
CXXFLAGS += -I$(SIMX_SRC) -I$(SIM_COMMON_DIR) -I$(SW_COMMON_DIR) -I$(BENCH_DIR) -I$(SLICE_DIR)
CXXFLAGS += -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SOFTFLOAT)/source/include
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(CONFIGS)
LDFLAGS  := $(SOFTFLOAT)/build/Linux-x86_64-GCC/softfloat.a

.PHONY: all run clean

all: $(PROJECT)

$(PROJECT): $(DEPS)
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

run: $(PROJECT)
	./$(PROJECT) $(OPTS)

clean:
	rm -rf $(PROJECT)
