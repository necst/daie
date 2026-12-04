#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XILINX_XRT="${XILINX_XRT:-/opt/xrt/2023.2/opt/xilinx/xrt}"
CXX="${CXX:-g++}"
PROJECTS=(invtest invtest_2 logtest exptest)

if [[ ! -d "${XILINX_XRT}/include" || ! -d "${XILINX_XRT}/lib" ]]; then
    echo "Set XILINX_XRT to the target server XRT install, e.g. source /opt/xrt/2023.2/setup.sh" >&2
    exit 1
fi

"${CXX}" -std=c++17 -O3 -Wall -Wextra -Wno-deprecated-declarations \
    -I"${XILINX_XRT}/include" \
    "${ROOT_DIR}/accuracy_hardware_host.cpp" \
    -L"${XILINX_XRT}/lib" -lxrt_coreutil \
    -o "${ROOT_DIR}/host_overlay.exe"

for project in "${PROJECTS[@]}"; do
    cp "${ROOT_DIR}/host_overlay.exe" "${ROOT_DIR}/${project}/sw/host_overlay.exe"
done

echo "Rebuilt host_overlay.exe for ${XILINX_XRT}"
