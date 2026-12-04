#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PEANO_INSTALL_DIR:?Use the active ironenv shell}"
inc="$MLIR_AIE_INSTALL_DIR/include"
"$PEANO_INSTALL_DIR/bin/clang++" --version > toolchain.txt
if [[ ${BUILD_ONLY:-0} != 1 ]]; then /opt/xilinx/xrt/bin/xrt-smi examine >> toolchain.txt; fi
mkdir -p source_snapshot
cp ../inputs/* source_snapshot/
cp "$inc/aie_api/detail/aie2/elementary.hpp" source_snapshot/
"$PEANO_INSTALL_DIR/bin/clang++" -DELEMENTS="$ELEMENTS" -O2 -std=c++20 --target=aie2-none-unknown-elf -Wno-parentheses -Wno-attributes -Wno-macro-redefined -DNDEBUG -I "$inc" -c kernel.cc -o kernel.o > compile.log 2>&1
"$PEANO_INSTALL_DIR/bin/llvm-objdump" -d -C kernel.o > instructions.txt
python3 graph.py > aie.mlir
LIBRARY_PATH="$PEANO_INSTALL_DIR/lib/aie2-none-unknown-elf:${LIBRARY_PATH:-}" aiecc.py --aie-generate-xclbin --no-compile-host --xclbin-name=final.xclbin --no-xchesscc --no-xbridge --aie-generate-npu-insts --npu-insts-name=insts.bin aie.mlir > link.log 2>&1
g++ -DELEMENTS="$ELEMENTS" -O2 -std=c++17 -I /opt/xilinx/xrt/include host.cc -L /opt/xilinx/xrt/lib -Wl,-rpath,/opt/xilinx/xrt/lib -lxrt_coreutil -o host
"$PEANO_INSTALL_DIR/bin/llvm-objdump" -d -C core_0_2.elf > linked_instructions.txt
if [[ ${BUILD_ONLY:-0} != 1 ]]; then bash measure.sh; fi
sha256sum kernel.cc graph.py host.cc run_one.sh summarize.py source_snapshot/* core_0_2.elf final.xclbin insts.bin > manifest.sha256
