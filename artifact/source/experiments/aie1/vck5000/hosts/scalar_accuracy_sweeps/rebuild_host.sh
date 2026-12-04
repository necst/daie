#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XRT_BASE="${XILINX_XRT:-/opt/xilinx/xrt}"
[[ -f "${XRT_BASE}/include/xrt/xrt_device.h" ]] || {
    echo 'Source the board machine XRT setup script first (XILINX_XRT must identify its installation).' >&2
    exit 1
}
"${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Wno-deprecated-declarations \
    -I"${XRT_BASE}/include" "${ROOT_DIR}/accuracy_hardware_host.cpp" \
    -L"${XRT_BASE}/lib" -Wl,-rpath,"${XRT_BASE}/lib" -lxrt_coreutil \
    -o "${ROOT_DIR}/host_accuracy.exe"
