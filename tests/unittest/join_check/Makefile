ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk

# Hand-made kernels for ci/join_check.py and the build step that calls it.
all:

run:
	python3 $(VORTEX_HOME)/tests/unittest/join_check/cases.py $(LLVM_PATH)/bin $(VORTEX_HOME)/ci/join_check.py \
		$(VORTEX_HOME)/sw/kernel/scripts/vxbin.py
	$(MAKE) --no-print-directory reuse

# A build folder used before with other compiler flags: the first build must be refused
# and leave its kernel.elf, the second must compile again and not take that one. Then a
# changed check must look at the kernel that is already there.
KERNEL = $(MAKE) -C reuse -f $(ROOT_DIR)/tests/regression/switch_join/Makefile \
	-I $(ROOT_DIR)/tests/regression/switch_join ROOT_DIR=$(ROOT_DIR) kernel.vxbin

reuse:
	rm -rf reuse; mkdir reuse
	! $(KERNEL) LLVM_KERNEL_CFLAGS= > reuse/log 2>&1
	grep "wrong code behind a vx_join" reuse/log
	test -f reuse/kernel.elf
	$(KERNEL) >> reuse/log 2>&1 || { tail -5 reuse/log; exit 1; }
	$(KERNEL) -W $(VORTEX_HOME)/ci/join_check.py | grep vxbin.py
	@echo "reused build folder: ok"

.PHONY: reuse

clean:
	rm -rf reuse
