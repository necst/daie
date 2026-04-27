#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/bin"
mkdir -p "${BUILD_DIR}"

COMMON_CFLAGS=(
    -O3
    -march=native
    -mavx512f
    -mfma
    -Wall
    -Wextra
)

SLEEF_CFLAGS=()
SLEEF_LDFLAGS=()
SLEEF_PREFIX=""
if [[ -n "${SLEEF_ROOT:-}" ]] && [[ -f "${SLEEF_ROOT}/include/sleef.h" ]]; then
    SLEEF_PREFIX="${SLEEF_ROOT}"
elif [[ -n "${SLEEF_ROOT:-}" ]] && [[ -f "${SLEEF_ROOT}/build/include/sleef.h" ]]; then
    SLEEF_PREFIX="${SLEEF_ROOT}/build"
elif [[ -f "${HOME}/sleef/include/sleef.h" ]]; then
    SLEEF_PREFIX="${HOME}/sleef"
elif [[ -f "${HOME}/sleef/build/include/sleef.h" ]]; then
    SLEEF_PREFIX="${HOME}/sleef/build"
elif [[ -n "${CONDA_PREFIX:-}" ]] && [[ -f "${CONDA_PREFIX}/include/sleef.h" ]]; then
    SLEEF_PREFIX="${CONDA_PREFIX}"
fi

if [[ -z "${SLEEF_PREFIX}" ]]; then
    echo "SLEEF not found. Set SLEEF_ROOT or install SLEEF in a supported prefix." >&2
    exit 1
fi

SLEEF_CFLAGS+=("-DDAIE_ENABLE_SLEEF" "-I${SLEEF_PREFIX}/include")
SLEEF_LDFLAGS+=("-L${SLEEF_PREFIX}/lib" "-lsleef")

OUT_BIN="${BUILD_DIR}/test_math3_avx512"

gcc "${COMMON_CFLAGS[@]}" \
    "${SCRIPT_DIR}/test_math3_avx512.c" \
    "${SCRIPT_DIR}/DAIE.c" \
    "${SLEEF_CFLAGS[@]}" \
    -o "${OUT_BIN}" \
    "${SLEEF_LDFLAGS[@]}" \
    -lm

echo "Built ${OUT_BIN}"
echo "SLEEF prefix: ${SLEEF_PREFIX}"
echo "Usage examples:"
echo "  ${OUT_BIN} inv"
echo "  ${OUT_BIN} exp2 0x00000000 0x10000000"
echo "  ${OUT_BIN} log2 0x3f000000 0x40000000 1000000"

if [[ $# -gt 0 ]]; then
    exec "${OUT_BIN}" "$@"
fi
