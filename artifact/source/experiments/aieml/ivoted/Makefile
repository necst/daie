ifndef MLIR_AIE_PATH
  MLIR_AIE_PATH := $(dir $(CURDIR))/mlir-aie
endif

srcdir := $(CURDIR)
include $(MLIR_AIE_PATH)/programming_examples/makefile-common

devicename ?= $(if $(filter 1,$(NPU2)),npu2,npu)
targetname = aie2
host_target = math3_test
inv_poly_impl ?= 0

in1_size  = 131072
in2_size  = 1280
out_size  = 131072
trace_size= 8192
verify ?= true

colshift ?= $(if $(filter 1,$(NPU2)),0,1)
aie_py_src = aie2_math3.py

kernel_src = $(srcdir)/math3_kernel.cc
ifeq ($(inv_poly_impl),0)
kernel_tag = daie
else
kernel_tag = daie_poly$(inv_poly_impl)
endif
kernel_lib = $(kernel_obj)

kernel_obj = build/math3_kernel_$(kernel_tag).o
xclbin = build/final_$(kernel_tag).xclbin
trace_xclbin = build/final_trace_$(kernel_tag).xclbin
insts_bin = build/insts_$(kernel_tag).bin
LLVM_AIE_ROOT ?= $(MLIR_AIE_PATH)/ironenv/lib/python3.12/site-packages/llvm-aie
LLVM_AIE_LIB := $(LLVM_AIE_ROOT)/lib
# Use the installed clang runtime directory instead of hardcoding a version.
LLVM_AIE_CLANG_LIB := $(lastword $(sort $(wildcard $(LLVM_AIE_LIB)/clang/*/lib)))
LLVM_AIE_AIE2_LIB := $(LLVM_AIE_LIB)/aie2-none-unknown-elf

all: $(xclbin) $(insts_bin)

toolchain_compat:
	@if [ ! -e "$(LLVM_AIE_LIB)/aie2-none-elf" ] && [ -d "$(LLVM_AIE_LIB)/aie2-none-unknown-elf" ]; then \
		ln -s aie2-none-unknown-elf "$(LLVM_AIE_LIB)/aie2-none-elf"; \
	fi
	@if [ ! -e "$(LLVM_AIE_CLANG_LIB)/aie2-unknown-none-elf" ] && [ -d "$(LLVM_AIE_CLANG_LIB)/aie2-none-unknown-elf" ]; then \
		ln -s aie2-none-unknown-elf "$(LLVM_AIE_CLANG_LIB)/aie2-unknown-none-elf"; \
	fi

$(kernel_obj): toolchain_compat $(kernel_src)
	@mkdir -p $(@D)
ifeq ($(devicename),npu)
	cd $(@D) && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2_FLAGS} -DDAIE_INV_POLY_IMPL=$(inv_poly_impl) -c $(kernel_src) -o $(@F)
else ifeq ($(devicename),npu2)
	cd $(@D) && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DDAIE_INV_POLY_IMPL=$(inv_poly_impl) -c $(kernel_src) -o $(@F)
else
	@echo "Device type not supported"
endif

build/aie.mlir: $(srcdir)/$(aie_py_src)
	@mkdir -p $(@D)
	@tmp="$@.tmp"; \
	MATH3_KERNEL_OBJ="$(notdir $(kernel_lib))" python3 $< -d $(devicename) -i1s $(in1_size) -i2s $(in2_size) -os $(out_size) > "$$tmp" && \
	test -s "$$tmp" && \
	mv "$$tmp" "$@"

build/aie_trace.mlir: $(srcdir)/$(aie_py_src)
	@mkdir -p $(@D)
	@tmp="$@.tmp"; \
	MATH3_KERNEL_OBJ="$(notdir $(kernel_lib))" python3 $< -d $(devicename) -i1s $(in1_size) -i2s $(in2_size) -os $(out_size) -t $(trace_size) > "$$tmp" && \
	test -s "$$tmp" && \
	mv "$$tmp" "$@"

$(xclbin): toolchain_compat build/aie.mlir $(kernel_lib)
	@mkdir -p $(@D)
	test -s build/aie.mlir
	cd $(@D) && LIBRARY_PATH="$(LLVM_AIE_AIE2_LIB):$$LIBRARY_PATH" aiecc.py --aie-generate-xclbin --no-compile-host --xclbin-name=$(@F) \
		--no-xchesscc --no-xbridge \
		--aie-generate-npu-insts --npu-insts-name=$(notdir $(insts_bin)) ../build/aie.mlir

$(trace_xclbin): toolchain_compat build/aie_trace.mlir $(kernel_lib)
	@mkdir -p $(@D)
	test -s build/aie_trace.mlir
	cd $(@D) && LIBRARY_PATH="$(LLVM_AIE_AIE2_LIB):$$LIBRARY_PATH" aiecc.py --aie-generate-xclbin --no-compile-host --xclbin-name=$(@F) \
		--no-xchesscc --no-xbridge \
		--aie-generate-npu-insts --npu-insts-name=$(notdir $(insts_bin)) ../build/aie_trace.mlir

$(insts_bin): $(xclbin)
	@test -s $@

$(host_target).exe: $(srcdir)/test_math3.c
	@rm -rf _build
	@mkdir -p _build
	cd _build && ${powershell} cmake $(srcdir) -DMLIR_AIE_PATH="$(MLIR_AIE_PATH)" -DTARGET_NAME=$(host_target) -DTEST_SRC=test_math3.c -DIN1_SIZE=$(in1_size) -DIN2_SIZE=$(in2_size) -DOUT_SIZE=$(out_size)
	cd _build && ${powershell} cmake --build . --config Release
ifeq ("$(powershell)","powershell.exe")
	@cp _build/$(host_target).exe $@
else
	@cp _build/$(host_target) $@
endif

run: $(host_target).exe $(xclbin) $(insts_bin)
	env MLIR_AIE_PATH="$(MLIR_AIE_PATH)" ${powershell} ./$< -x $(xclbin) -i $(insts_bin) -k MLIR_AIE --verify $(verify)

run_matrix: $(host_target).exe
	${powershell} python3 $(srcdir)/run_math3_matrix.py --test exhaustive --verify $(verify)

run_matrix_chained: $(host_target).exe
	${powershell} python3 $(srcdir)/run_math3_matrix.py --test chained --verify false

run_py: $(xclbin) $(insts_bin)
	${powershell} python3 $(srcdir)/test.py -x $(xclbin) -i $(insts_bin) -k MLIR_AIE \
	    -i1s $(in1_size) -i2s $(in2_size) -os $(out_size)

trace: $(host_target).exe $(trace_xclbin) $(insts_bin)
	${powershell} ./$< -x $(trace_xclbin) -i $(insts_bin) -k MLIR_AIE -t $(trace_size) --verify $(verify)
	$(MLIR_AIE_PATH)/programming_examples/utils/parse_trace.py --filename trace.txt --mlir build/aie_trace.mlir --colshift $(colshift) > trace_4b.json
	$(MLIR_AIE_PATH)/programming_examples/utils/get_trace_summary.py --filename trace_4b.json

trace_py: $(trace_xclbin) $(insts_bin)
	${powershell} python3 $(srcdir)/test.py -x $(trace_xclbin) -i $(insts_bin) -k MLIR_AIE \
	    -t $(trace_size) -i1s $(in1_size) -i2s $(in2_size) -os $(out_size)
	$(MLIR_AIE_PATH)/programming_examples/utils/parse_trace.py --filename trace.txt --mlir build/aie_trace.mlir --colshift $(colshift) > trace_4b.json
	$(MLIR_AIE_PATH)/programming_examples/utils/get_trace_summary.py --filename trace_4b.json

clean_trace:
	@rm -rf tmpTrace trace.txt parse*json trace*json

clean: clean_trace
	@rm -rf build _build $(targetname)*.exe $(host_target)*.exe
