ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := l2_slice

SRC_DIR   := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
BENCH_DIR := $(VORTEX_HOME)/hw/unittest/$(PROJECT)
SIMX_SRC  := $(VORTEX_HOME)/sim/simx
SOFTFLOAT := $(THIRD_PARTY_DIR)/softfloat

SRCS := $(SRC_DIR)/main.cpp $(SIMX_SRC)/mem/l2_slice.cpp
DEPS := $(SRCS) $(addprefix $(SIMX_SRC)/mem/,l2_slice.h l2_decide.h l2_reserve.h)
DEPS += $(BENCH_DIR)/l2_bench.h $(BENCH_DIR)/l2_cases.h $(BENCH_DIR)/l2_blackbox.h
DEPS += $(addprefix $(SW_COMMON_DIR)/,l2_ports.h l2_ref.h packet_ref.h vx_hash.h)

CXXFLAGS := -std=c++17 -Wall -Wextra -Wfatal-errors -Werror -O2
CXXFLAGS += -I$(SIMX_SRC) -I$(SIM_COMMON_DIR) -I$(SW_COMMON_DIR) -I$(BENCH_DIR)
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
