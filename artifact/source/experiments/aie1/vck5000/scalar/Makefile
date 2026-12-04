SHELL := /bin/bash
ROOT := $(abspath .)
PLATFORM := xilinx_vck5000_gen4x8_qdma_2_202220_1
XSA := /opt/xilinx/platforms/$(PLATFORM)/hw/$(PLATFORM).xsa
EVALUATION_COUNT ?= 1048576
FUNCTIONS := log log2 log10 exp exp2 exp10
EXPERIMENTAL_FUNCTIONS := exp2_pow
ID_log := 0
ID_log2 := 1
ID_log10 := 2
ID_exp := 3
ID_exp2 := 4
ID_exp10 := 5
ID_exp2_pow := 6
MOVERS := $(abspath data_movers)
CONFIG := $(abspath xclbin_overlay.cfg)
.PHONY: all $(FUNCTIONS) $(EXPERIMENTAL_FUNCTIONS)
all: $(FUNCTIONS)
.DELETE_ON_ERROR:
define FUNCTION_RULES
$(1): variants/$(1)/hw/overlay_hw.xclbin
variants/$(1)/aie/libadf.a: src/graph.cpp src/kernel.cpp
	@mkdir -p variants/$(1)/aie logs
	@env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL aiecompiler --target=hw --platform=$(XSA) --include=$(ROOT) --include=$(ROOT)/src --Xpreproc="-DFUNCTION_ID=$(ID_$(1))" --Xpreproc="-DEVALUATION_COUNT=$(EVALUATION_COUNT)" --workdir=$(ROOT)/variants/$(1)/aie/Work --output-archive=$(ROOT)/variants/$(1)/aie/libadf.a --heapsize=2048 --stacksize=4096 --xlopt=2 -v $(ROOT)/src/graph.cpp > logs/$(1)_aie.log 2>&1
variants/$(1)/hw/overlay_hw.xsa: variants/$(1)/aie/libadf.a $(MOVERS)/input_to_aie_hw.xo $(MOVERS)/sink_from_aie_hw.xo $(CONFIG)
	@mkdir -p variants/$(1)/hw logs
	@cd variants/$(1)/hw && env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL v++ -l --kernel_frequency 400 --platform $(PLATFORM) -t hw -s -g --config $(CONFIG) -o overlay_hw.xsa $(MOVERS)/input_to_aie_hw.xo $(MOVERS)/sink_from_aie_hw.xo ../aie/libadf.a > $(ROOT)/logs/$(1)_link.log 2>&1
variants/$(1)/hw/overlay_hw.xclbin: variants/$(1)/hw/overlay_hw.xsa variants/$(1)/aie/libadf.a
	@cd variants/$(1)/hw && env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL v++ -p -t hw -f $(PLATFORM) overlay_hw.xsa ../aie/libadf.a -o overlay_hw.xclbin --package.boot_mode=ospi > $(ROOT)/logs/$(1)_package.log 2>&1
endef
$(foreach function,$(FUNCTIONS) $(EXPERIMENTAL_FUNCTIONS),$(eval $(call FUNCTION_RULES,$(function))))
