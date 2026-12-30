ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

SIM_DIR := $(VORTEX_HOME)/sim
HW_DIR := $(VORTEX_HOME)/hw

INC_DIR := $(VORTEX_HOME)/sw/runtime/include
RT_COMMON_DIR := $(VORTEX_HOME)/sw/runtime/common

# Resolve the toml + CONFIGS overrides into the canonical -D... list, the
# same way sim/simx/Makefile does. Project the resolved hardware config
# as -DVX_CFG_* flags (all backends), so runtime code need not
# #include <VX_config.h>.
XCONFIGS := $(shell python3 $(ROOT_DIR)/ci/gen_config.py --config=$(VORTEX_HOME)/VX_config.toml --cflags='$(CONFIGS) -DVX_CFG_XLEN=$(XLEN)')
CXXFLAGS += $(XCONFIGS)

# Prefix of the recipe that builds the driver's model: two builds into one
# DESTDIR would compile each other's half-written objects. ci/blackbox.sh holds
# the same lock over its build and run.
BUILD_LOCK = $(if $(filter $(realpath $(DESTDIR)),$(VX_BUILD_LOCK_HELD)),,flock $(DESTDIR)/.build.lock)
