include ../common.mk

# HOST_ARCH selects the cross-compiler for non-native host builds.
# Cross-arch outputs land in $(DESTDIR)/$(HOST_ARCH)/ alongside the
# native build in $(DESTDIR)/, so both share the same dlopen target name.
HOST_ARCH ?= x86_64

DESTDIR ?= $(abspath $(CURDIR)/..)

SRC_DIR := $(VORTEX_HOME)/sw/runtime/stub

CXXFLAGS += -std=c++17 -Wall -Wextra -Wfatal-errors -Werror
CXXFLAGS += -I$(INC_DIR) -I$(VORTEX_HOME)/sw/kernel/include -I$(ROOT_DIR)/sw -I$(ROOT_DIR)/hw -I$(SW_COMMON_DIR) -I$(RT_COMMON_DIR)
CXXFLAGS += -fPIC
CXXFLAGS += $(CONFIGS)

LDFLAGS += -shared -pthread -ldl -Wl,-soname,libvortex.so
# Look for libvortex-<NAME>.so siblings in the same directory libvortex.so
# itself lives in (so the dlopen at vx_device_open time finds them).
LDFLAGS += -Wl,-rpath,'$$ORIGIN'

ifeq ($(HOST_ARCH),x86_64)
    CXX := g++
    OUT_DIR := $(DESTDIR)
else ifeq ($(HOST_ARCH),aarch64)
    CXX := aarch64-linux-gnu-g++
    OUT_DIR := $(DESTDIR)/aarch64
else ifeq ($(HOST_ARCH),armhf)
    CXX := arm-linux-gnueabihf-g++
    OUT_DIR := $(DESTDIR)/armhf
else
    $(error HOST_ARCH must be one of: x86_64, aarch64, armhf (got $(HOST_ARCH)))
endif

# libvortex.so exports the runtime API and VMManager symbols shared by
# all backend drivers. Unresolved driver symbols are resolved at runtime
# when a backend is dlopen'd.
SRCS := \
	$(SRC_DIR)/vortex.cpp \
	$(RT_COMMON_DIR)/graphics.cpp \
	$(RT_COMMON_DIR)/result.cpp \
	$(RT_COMMON_DIR)/device.cpp \
	$(RT_COMMON_DIR)/buffer.cpp \
	$(RT_COMMON_DIR)/queue.cpp \
	$(RT_COMMON_DIR)/event.cpp \
	$(RT_COMMON_DIR)/module.cpp \
	$(RT_COMMON_DIR)/runtime_helpers.cpp \
	$(RT_COMMON_DIR)/perf.cpp \
	$(RT_COMMON_DIR)/legacy_runtime.cpp \
	$(RT_COMMON_DIR)/legacy_utils.cpp \
	$(RT_COMMON_DIR)/utils.cpp \
	$(RT_COMMON_DIR)/vm.cpp

# Debugging
ifdef DEBUG
	CXXFLAGS += -g -O0
else
	CXXFLAGS += -O2 -DNDEBUG
endif

PROJECT := libvortex.so

all: $(OUT_DIR)/$(PROJECT)

# The graphics oracle this library exports (Binning) inlines the shared setup
# math from sw/common, and the tests compare their device output against it. With
# sources as the only prerequisites, editing one of those headers rebuilds nothing
# here: the oracle keeps the setup math it was last compiled with while the tests
# pick up the new one, and the disagreement surfaces as a device-vs-reference
# numerical divergence rather than as a build error. Globbed rather than listing
# the headers actually included, since missing one restores exactly that silent
# staleness. Prerequisites only, so they are filtered out of the compiler inputs.
RT_HDRS := $(wildcard $(SW_COMMON_DIR)/*.h) \
           $(wildcard $(RT_COMMON_DIR)/*.h) \
           $(wildcard $(INC_DIR)/*.h)

# The runtime reads build switches too (VX_CFG_* through CONFIGS), so a change
# of CONFIGS alone must rebuild it, as the driver libraries already do.
CONFIG_FILE := $(OUT_DIR)/stub_rt_config.stamp

# Linked to a PID-suffixed file and renamed into place: tests built in parallel
# each re-make this library with their own CONFIGS, and a test linking against it
# while another rewrites it in place reads a truncated file.
$(OUT_DIR)/$(PROJECT): $(SRCS) $(RT_HDRS) $(CONFIG_FILE)
	@mkdir -p $(OUT_DIR)
	$(CXX) $(CXXFLAGS) $(filter-out $(RT_HDRS) $(CONFIG_FILE),$^) $(LDFLAGS) -o $@.tmp.$$$$ && mv -f $@.tmp.$$$$ $@

# Rewritten only when the flags changed; PID-suffixed tmp for concurrent makes.
$(CONFIG_FILE): force
	@mkdir -p $(@D)
	@TMP=$@.tmp.$$$$ ; \
	 printf '%s\n' "$(CXX) $(CXXFLAGS)" > $$TMP ; \
	 if ! cmp -s $$TMP $@ 2>/dev/null; then \
	   mv -f $$TMP $@ ; \
	 else \
	   rm -f $$TMP ; \
	 fi

clean:
	rm -f $(DESTDIR)/$(PROJECT) $(DESTDIR)/aarch64/$(PROJECT) $(DESTDIR)/armhf/$(PROJECT) $(OUT_DIR)/stub_rt_config.stamp

.PHONY: all clean force
