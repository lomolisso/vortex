ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

PROJECT := issue_order

# SimX twin of the issue bench (hw/unittest/issue_credit) for the order in which
# the operand collectors hand instructions to the units, with one collector per
# issue slice, with two and with four. A failure does not end the loop.
WARPS := 8 32 64

SIMX_DIR := $(ROOT_DIR)/sim/simx
SRC_DIR  := $(VORTEX_HOME)/tests/unittest/$(PROJECT)
OUT      := $(CURDIR)/simx

BASE_CONFIGS := $(CONFIGS) -DVX_CFG_ISSUE_WIDTH=4 -DVX_CFG_NUM_THREADS=32 -DVX_CFG_EXT_A_ENABLE
BASE_CONFIGS += -DVX_CFG_EXT_ZACAS_ENABLE -DVX_CFG_EXT_DXA_ENABLE -DVX_CFG_EXT_TCU_ENABLE

SIMX_SRC := $(VORTEX_HOME)/sim/simx
CXXFLAGS := -std=c++17 -Wall -Wextra -Wfatal-errors -Werror -O2 -DNDEBUG
CXXFLAGS += -I$(SIMX_SRC) -I$(SIMX_SRC)/dxa -I$(SIMX_SRC)/tex -I$(SIMX_SRC)/om -I$(SIMX_SRC)/raster -I$(SIMX_SRC)/rtu -I$(SIMX_SRC)/kmu -I$(SIMX_SRC)/mem -I$(SIMX_SRC)/dtm -I$(SIMX_SRC)/amo
CXXFLAGS += -I$(SW_COMMON_DIR) -I$(SIM_COMMON_DIR) -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(THIRD_PARTY_DIR)
CXXFLAGS += -I$(THIRD_PARTY_DIR)/softfloat/source/include -I$(THIRD_PARTY_DIR)/ramulator/ext/spdlog/include
CXXFLAGS += -I$(THIRD_PARTY_DIR)/ramulator/ext/yaml-cpp/include -I$(THIRD_PARTY_DIR)/ramulator/src
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN) $(BASE_CONFIGS)
LDFLAGS   = $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
# SimX's DRAM model is its own archive (libvxdram.a), built by the SimX make under $(OUT).
LDFLAGS  += -Wl,--whole-archive $$(find $(OUT)/$* -name libvxdram.a | head -1) -Wl,--no-whole-archive
LDFLAGS  += -Wl,-rpath,$(THIRD_PARTY_DIR)/ramulator -L$(THIRD_PARTY_DIR)/ramulator -lramulator

TESTS := $(foreach w,$(WARPS),$(OUT)/$(w)/$(PROJECT))

.PHONY: all run clean
.SECONDARY:

all: $(TESTS)

$(OUT)/%/$(PROJECT)_test.o: $(SRC_DIR)/main.cpp
	mkdir -p $(OUT)/$*
	$(CXX) $(CXXFLAGS) -DVX_CFG_NUM_WARPS=$* -c $(SRC_DIR)/main.cpp -o $@

$(OUT)/%/$(PROJECT): $(OUT)/%/$(PROJECT)_test.o
	$(MAKE) -C $(SIMX_DIR) DESTDIR=$(OUT)/$* CONFIGS="$(BASE_CONFIGS) -DVX_CFG_NUM_WARPS=$*" $(OUT)/$*/simx
	$(CXX) $(CXXFLAGS) $$(find $(OUT)/$*/obj -name '*.o' ! -name main.o ! -path '$(OUT)/$*/obj/tests/*') $< $(LDFLAGS) -o $@

run: all
	rc=0; for t in $(TESTS); do $$t $(OPTS) || rc=1; done; exit $$rc

clean:
	$(foreach w,$(WARPS),$(MAKE) -C $(SIMX_DIR) DESTDIR=$(OUT)/$(w) clean &&) true
