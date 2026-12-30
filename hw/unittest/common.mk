DESTDIR ?= .

# Float atomics: the float unit's HardFloat sources, and softfloat for amo_ref.h.
include $(VORTEX_HOME)/hw/syn/hardfloat.mk
ifneq (,$(FPAMO_ENABLED))
RTL_INCLUDE += $(HARDFLOAT_INCLUDE)
VL_FLAGS += $(HARDFLOAT_SRCS)
CXXFLAGS += -I$(SW_COMMON_DIR) -I$(THIRD_PARTY_DIR)/softfloat/source/include
LDFLAGS += $(THIRD_PARTY_DIR)/softfloat/build/Linux-x86_64-GCC/softfloat.a
endif

CONFIGS +=
PARAMS +=

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Wno-array-bounds
CXXFLAGS += -fPIC -Wno-maybe-uninitialized
CXXFLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
CXXFLAGS += $(CONFIGS)

LDFLAGS +=
RTL_PKGS +=
RTL_INCLUDE +=

DBG_FLAGS += -DVX_DBG_DEBUG_LEVEL=$(DEBUG) $(DBG_TRACE_FLAGS)

VL_FLAGS += --exe
VL_FLAGS += --language 1800-2012 --assert -Wall -Wpedantic
VL_FLAGS += -Wno-DECLFILENAME -Wno-REDEFMACRO -Wno-GENUNNAMED
VL_FLAGS += --x-initial unique --x-assign unique
VL_FLAGS += ../verilator.vlt
VL_FLAGS += -DSIMULATION
VL_FLAGS += -DVX_CFG_XLEN=$(XLEN) -DVX_CFG_XLEN_$(XLEN)
VL_FLAGS += $(CONFIGS)
VL_FLAGS += $(PARAMS)
VL_FLAGS += $(RTL_INCLUDE)
VL_FLAGS += $(RTL_PKGS)
VL_FLAGS += --cc $(TOP) --top-module $(TOP)

# Extract RTL directories from include directories
RTL_DIRS := $(patsubst -I%,%,$(filter -I%,$(RTL_INCLUDE)))

# Discover RTL source files from source directories
RTL_SRCS := $(shell find $(RTL_DIRS) -type f \( -name '*.v' -o -name '*.vh' -o -name '*.sv' \))

# Enable Verilator multithreaded simulation
THREADS ?= $(shell python3 -c 'import multiprocessing as mp; print(mp.cpu_count())')
VL_FLAGS += -j $(THREADS)
# Wide shapes give expressions nested so deep that one file takes 6 GB of g++.
VL_FLAGS += --comp-limit-parens 32
# A bench may write its C++ elsewhere.
VL_DIR ?= obj_dir
VL_FLAGS += --Mdir $(VL_DIR)
# Verilator's archive rule ends in an rm, which hides an ar that failed (full
# disk), and a shared library links without the missing objects: stop at the
# first failing command and leave no half-written file behind.
VL_STRICT = .SHELLFLAGS=-ec --eval=.DELETE_ON_ERROR:
# The C++ is compiled in a second step: under --build, Verilator keeps its whole
# memory (gigabytes for a large shape) until the last compiler is done. That make
# gets its own -j: a job server inherited from a parallel make may offer one job.
VL_MAKE = env -u MAKEFLAGS -u MFLAGS make $(VL_STRICT) -j $(THREADS) $(VL_OPT)
#VL_FLAGS += --threads $(THREADS)

# Generated code: -O1 for the per-cycle files, -O0 for the run-once ones, which
# are a third of the compile time. Verilator puts these before CXXFLAGS, so a
# -O there would override both.
VL_OPT = OPT_FAST=-O1 OPT_SLOW=-O0 OPT_GLOBAL=-O2

# Debugging
ifdef DEBUG
	VL_FLAGS += $(DBG_FLAGS)
	CXXFLAGS += -g -O0 $(DBG_FLAGS)
else
	VL_FLAGS += -DNDEBUG
	CXXFLAGS += -DNDEBUG
endif

# Enable perf counters
ifdef PERF
	VL_FLAGS += -DPERF_ENABLE
	CXXFLAGS += -DPERF_ENABLE
endif

# Enable VCD waveform
ifdef VCD
	VL_FLAGS += --trace --trace-structs
	CXXFLAGS += -DVCD_OUTPUT
endif

# Enable SAIF tracing
ifdef SAIF
	VL_FLAGS += --trace-saif --trace-structs
	CXXFLAGS += -DSAIF_OUTPUT
endif

all: $(DESTDIR)/$(PROJECT)

$(DESTDIR)/$(PROJECT): $(SRCS) $(RTL_SRCS)
	$(VERILATOR_PATH)/bin/verilator $(VL_FLAGS) $(SRCS) -CFLAGS '$(CXXFLAGS)' -LDFLAGS '$(LDFLAGS)' -MMD -o ../$@
	$(VL_MAKE) -C $(VL_DIR) -f V$(TOP).mk

run: $(DESTDIR)/$(PROJECT)
	$(DESTDIR)/$(PROJECT) $(OPTS)

waves: trace.vcd
	gtkwave -o trace.vcd

clean:
	rm -rf *.vcd $(VL_DIR) $(DESTDIR)/$(PROJECT)