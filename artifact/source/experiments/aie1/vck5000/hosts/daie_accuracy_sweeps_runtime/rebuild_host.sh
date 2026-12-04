#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-g++}"

if [[ -z "${XILINX_XRT:-}" ]]; then
    echo "XILINX_XRT is not set. Source the target machine's XRT setup.sh first." >&2
    exit 1
fi

"${CXX}" \
    -std=c++17 \
    -O3 \
    -Wall \
    -Wextra \
    -Wno-deprecated-declarations \
    -I"${XILINX_XRT}/include" \
    -L"${XILINX_XRT}/lib" \
    -Wl,-rpath,"${XILINX_XRT}/lib" \
    -o "${ROOT_DIR}/host_accuracy.exe" \
    "${ROOT_DIR}/accuracy_hardware_host.cpp" \
    -lxrt_coreutil

echo "Rebuilt host_accuracy.exe."
