ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := dlmem_ep

# SimX twin of the endpoint bench (hw/unittest/dlmem_ep): the same stimulus and
# options against the models in sim/simx, for the shape and network CONFIGS
# describes. CONFIGS is not a make dependency, so clean before changing it.
SRC_DIR  := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
RTL_DIR  := $(VORTEX_HOME)/hw/unittest/$(PROJECT)
SIMX_SRC := $(VORTEX_HOME)/sim/simx

# The endpoints carry AMOs, mbarrier ops among them: always build with them on.
ifeq ($(filter -DVX_CFG_EXT_A_ENABLE,$(CONFIGS)),)
override CONFIGS += -DVX_CFG_EXT_A_ENABLE
endif
# A remote access needs a second core: without a shape, build one 2-core socket.
ifeq ($(filter -DVX_CFG_NUM_CORES=% -DVX_CFG_SOCKET_SIZE=% -DVX_CFG_SMS_PER_TPC=%,$(CONFIGS)),)
override CONFIGS += -DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=2
endif

SRCS := $(SRC_DIR)/main.cpp
SRCS += $(addprefix $(SIMX_SRC)/dlmem/,dlmem_egress.cpp dlmem_ingress.cpp dlmem_wtrack.cpp)

DEPS := $(SRCS) $(SRC_DIR)/dlmem_ep_bench.h $(wildcard $(RTL_DIR)/*.h)
DEPS += $(wildcard $(SIMX_SRC)/*.h $(SIMX_SRC)/dlmem/*.h $(SIMX_SRC)/mem/*.h $(SW_COMMON_DIR)/*.h)

CXXFLAGS := -std=c++17 -Wall -Wextra -Wfatal-errors -Werror -Wno-maybe-uninitialized -O2
CXXFLAGS += -I$(SRC_DIR) -I$(RTL_DIR)
CXXFLAGS += $(addprefix -I$(SIMX_SRC),/ /mem /dxa /kmu /tex /om /raster /rtu /amo)
CXXFLAGS += -I$(SIM_COMMON_DIR) -I$(SW_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(THIRD_PARTY_DIR)
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(CONFIGS)
LDFLAGS  := $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a

.PHONY: all run clean

all: $(PROJECT)

$(PROJECT): $(DEPS)
	$(CXX) $(CXXFLAGS) $(SRCS) $(LDFLAGS) -o $@

run: $(PROJECT)
	./$(PROJECT) $(OPTS)

clean:
	rm -rf $(PROJECT) *.csv *.log
